"""Train the last-block GRPO policy only after full validation selection of the new-SID SFT parent."""

import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup, set_seed

from lingxirec.io import digest, write_json
from lingxirec.models.grpo import CatalogTrie, LastBlockPolicy
from lingxirec.rqkmeans.beam import Evaluator, requests
from lingxirec.rqkmeans.dataset import mapping, prepare
from lingxirec.rqkmeans.quantize import CONFIG, RESULTS, RUN
from lingxirec.rqkmeans.sft import atomic_save, selection, write_history
from lingxirec.training.grpo import adapter_state, load_adapter, update_batch


def train(seed):
    cfg_all = json.loads(CONFIG.read_text())
    cfg = cfg_all["grpo"]
    device = torch.device("cuda:0")
    if torch.cuda.device_count() != 1:
        raise ValueError("Select exactly one GPU")
    parent = RUN / "sft" / f"seed_{seed}"
    manifest = json.loads((parent / "summary.json").read_text())
    catalog, design = mapping()
    if (
        manifest["smoke"]
        or manifest["validation_requests"] != 4532
        or manifest["mapping"] != design["downstream_mapping_sha256"]
        or digest(parent / "best/model.safetensors") != manifest["checkpoint_sha256"]
    ):
        raise ValueError("Full validation-selected SFT checkpoint required")
    folder, _ = prepare("train")
    prepare("valid")
    out = RUN / "grpo" / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    results = RESULTS / "grpo"
    results.mkdir(parents=True, exist_ok=True)
    recipe = {
        "stage": "grpo",
        "seed": seed,
        "config": cfg,
        "mapping": manifest["mapping"],
        "variant": manifest["variant"],
        "parent": manifest["checkpoint_sha256"],
        "parent_epoch": manifest["selected"]["epoch"],
        "reference": "frozen SFT, exact KL over legal children",
    }
    marker = out / "design.json"
    if marker.exists() and json.loads(marker.read_text()) != recipe:
        raise ValueError("Incompatible GRPO output directory")
    write_json(marker, recipe)
    if (out / "summary.json").exists():
        if (
            digest(out / "best/model.safetensors")
            != json.loads((out / "summary.json").read_text())["checkpoint_sha256"]
        ):
            raise ValueError("GRPO export differs from its recorded checkpoint")
        return
    set_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(parent / "best", local_files_only=True)
    native = AutoModelForCausalLM.from_pretrained(
        parent / "best", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    valid = Evaluator(folder, "valid", tok, catalog, device)
    trie = CatalogTrie(valid.codes.values(), device)
    policy = LastBlockPolicy(native, trie, cfg["lora_rank"], cfg["lora_alpha"])
    prompts, targets = requests(folder, "train")
    training = [(p, valid.codes[int(i)]) for p, i in zip(prompts, targets, strict=True)]
    size = cfg["prompts_per_batch"]
    batches = math.ceil(len(training) / size)
    steps = cfg["max_epochs"] * batches * cfg["updates_per_rollout"]
    opt = torch.optim.AdamW([policy.a, policy.b], lr=cfg["learning_rate"], weight_decay=0)
    sched = get_cosine_schedule_with_warmup(opt, math.ceil(steps * cfg["warmup_ratio"]), steps)
    progress = out / "progress.pt"
    history = []
    offset = 0
    totals = {}
    elapsed = 0.0
    if progress.exists():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        if state["parent"] != recipe["parent"]:
            raise ValueError("GRPO parent mismatch")
        load_adapter(policy, state["adapter"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        rng.set_state(state["rng"])
        history, offset, totals, elapsed = (
            state["history"],
            state["offset"],
            state["totals"],
            state["elapsed"],
        )
        if history and offset == 0 and not (out / f"epoch_{len(history)}.pt").exists():
            os.link(progress, out / f"epoch_{len(history)}.pt")

    def save(offset, totals, elapsed):
        atomic_save(
            progress,
            {
                "adapter": adapter_state(policy),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "rng": rng.get_state(),
                "parent": recipe["parent"],
                "history": history,
                "offset": offset,
                "totals": totals,
                "elapsed": elapsed,
            },
        )

    for epoch in range(len(history) + 1, cfg["max_epochs"] + 1):
        if history and selection([manifest["selected"], *history], cfg["min_delta"])[1] >= cfg["patience"]:
            break
        order = np.random.default_rng(seed + epoch - 1).permutation(len(training))
        start = time.monotonic()
        for i in range(offset, batches):
            batch = [training[j] for j in order[i * size : (i + 1) * size]]
            metrics = update_batch(policy, batch, cfg, opt, sched, rng, tok.pad_token_id)
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0) + value
            if (i + 1) % 50 == 0 or i == 0 or i + 1 == batches:
                elapsed += time.monotonic() - start
                save(i + 1, totals, elapsed)
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "batch": i + 1,
                            "of": batches,
                            "active": totals["informative_groups"],
                            "sample_hits": totals["matched_completions"],
                        }
                    ),
                    flush=True,
                )
                start = time.monotonic()
        start = time.monotonic()
        # Restore the frozen reference bit-for-bit after evaluating the merged policy.
        with torch.no_grad():
            policy.weight.copy_(policy.merged())
        try:
            scores = valid.evaluate(native, cfg_all["sft"], out / f"valid_epoch_{epoch}.npy")
        finally:
            with torch.no_grad():
                policy.weight.copy_(policy.master_weight)
        n = totals["prompts"]
        if n != len(training):
            raise ValueError("Incomplete GRPO pass")
        history.append(
            {
                "seed": seed,
                "epoch": epoch,
                "prompts": n,
                "completions": totals["completions"],
                "sample_hits": totals["matched_completions"],
                "groups_with_hit": totals["groups_with_hit"],
                "active_groups": totals["informative_groups"],
                "active_fraction": totals["informative_groups"] / n,
                "mean_reward": totals["reward_completion_sum"] / totals["completions"],
                "mean_kl": totals["kl_prompt_sum"] / n,
                "mean_policy_loss": (
                    totals["objective_prompt_sum"] - cfg["kl_beta"] * totals["kl_prompt_sum"]
                )
                / n,
                "mean_total_loss": totals["objective_prompt_sum"] / n,
                "mean_grad_norm": totals["grad_prompt_sum"] / n,
                "mean_clip_fraction": totals["clipped_prompt_sum"] / n,
                "training_seconds": elapsed,
                "validation_seconds": time.monotonic() - start,
                **scores,
            }
        )
        offset, totals, elapsed = 0, {}, 0.0
        save(0, totals, elapsed)
        archive = out / f"epoch_{epoch}.pt"
        if not archive.exists():
            os.link(progress, archive)
        write_history(results / f"seed_{seed}_history.csv", history)
        print(json.dumps({"validation": history[-1]}), flush=True)
    best, _ = selection(history, cfg["min_delta"])
    state = torch.load(out / f"epoch_{best['epoch']}.pt", map_location="cpu", weights_only=True)
    load_adapter(policy, state["adapter"])
    with torch.no_grad():
        policy.weight.copy_(policy.merged())
    dest = out / "best"
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            stage = Path(tmp) / "best"
            native.save_pretrained(stage, safe_serialization=True, max_shard_size="5GB")
            tok.save_pretrained(stage)
            stage.replace(dest)
    adopted = best["product_ndcg10"] >= manifest["selected"]["product_ndcg10"] + cfg["min_delta"]
    result = {
        **recipe,
        "history": history,
        "selected": best,
        "selected_stage": "grpo" if adopted else "sft",
        "sft_validation_ndcg10": manifest["selected"]["product_ndcg10"],
        "checkpoint_sha256": digest(dest / "model.safetensors"),
    }
    write_json(results / f"seed_{seed}.json", result)
    write_json(out / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with FileLock(str(RUN / f".grpo_{args.seed}.lock"), timeout=0):
        train(args.seed)
