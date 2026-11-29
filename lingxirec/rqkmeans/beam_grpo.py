"""Train one beam-proposed GRPO model from the verified seed-42 Qwen parent."""

import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup, set_seed

from lingxirec.io import digest, write_json
from lingxirec.models.grpo import CatalogTrie, LastBlockPolicy
from lingxirec.rqkmeans.beam import Evaluator, requests
from lingxirec.rqkmeans.beam_grpo_eval import ARM_CONFIG, OUT, PARENT, PUBLIC, baseline, native, read, record
from lingxirec.rqkmeans.beam_policy import deployed, update
from lingxirec.rqkmeans.dataset import mapping, prepare
from lingxirec.rqkmeans.quantize import CONFIG
from lingxirec.rqkmeans.rollout_audit import beam_vocabulary
from lingxirec.rqkmeans.sft import atomic_save, resume, selection, training_state, write_history
from lingxirec.training.grpo import adapter_state, load_adapter


def train(smoke=False):
    cfg = read(ARM_CONFIG)
    if cfg["seed"] != 42 or torch.cuda.device_count() != 1:
        raise ValueError("This experiment uses seed 42 and one visible CUDA device")
    parent = baseline()
    identity, parent_scores = parent["identity"], parent["scores"]
    design = {
        "seed": cfg["seed"],
        "parent": identity["parent"],
        "mapping": identity["mapping"],
        "config": cfg,
        "decoder_sha256": identity["decoder_sha256"],
        "training_sha256": digest(Path(__file__)),
        "policy_sha256": digest(Path(__file__).with_name("beam_policy.py")),
        "proposal_sha256": digest(Path(__file__).with_name("rollout_audit.py")),
        "parent_valid_ranks_sha256": parent["ranks_sha256"],
    }
    if not smoke:
        record(OUT / "design.json", design)
        if (OUT / "summary.json").exists():
            if digest(OUT / "best/model.safetensors") != read(OUT / "summary.json")["checkpoint_sha256"]:
                raise ValueError("Beam GRPO checkpoint no longer matches the training summary")
            return
    set_seed(cfg["seed"])
    folder, _ = prepare("train")
    catalog, _ = mapping()
    model = native(PARENT / "best")
    tok = AutoTokenizer.from_pretrained(PARENT / "best", local_files_only=True)
    valid = Evaluator(folder, "valid", tok, catalog, model.device)
    leaves = {code: i for i, code in enumerate(valid.trie.leaves)}
    if len(leaves) != len(catalog):
        raise ValueError("Each proposed SID must decode to exactly one product")
    codes = torch.tensor(valid.trie.leaves, device=model.device)
    lookup, root, suffix = beam_vocabulary(leaves, tok)
    vocabulary = lookup, leaves, codes, suffix, tok.eos_token_id
    prompts, items = requests(folder, "train")
    targets = np.array([leaves[valid.codes[int(item)]] for item in items])
    if len(prompts) != 36259 or any(tuple(p[-len(root) :]) != root for p in prompts):
        raise ValueError("Training request count or response boundary differs from the pinned data")
    policy = LastBlockPolicy(model, CatalogTrie(leaves, model.device), cfg["lora_rank"], cfg["lora_alpha"])
    params = {"a": policy.a, "b": policy.b}
    opt = torch.optim.AdamW(params.values(), lr=cfg["learning_rate"], weight_decay=0)
    batch = cfg["prompts_per_batch"]
    batches = math.ceil(len(prompts) / batch)
    budget = batches * cfg["max_epochs"]
    optim_steps = budget * cfg["updates_per_rollout"]
    sched = get_cosine_schedule_with_warmup(opt, math.ceil(cfg["warmup_ratio"] * optim_steps), optim_steps)
    if smoke:
        idx = np.random.default_rng(cfg["seed"]).permutation(len(prompts))[:batch]
        data = update(policy, [prompts[i] for i in idx], targets[idx], vocabulary, cfg, opt, sched)
        if (
            data["prompts"] != batch
            or not data["active_groups"]
            or not torch.isfinite(policy.b).all()
            or not policy.b.any()
        ):
            raise ValueError("Smoke batch did not produce a finite nonzero policy update")
        print(json.dumps({"smoke": data}, allow_nan=False), flush=True)
        return
    n_checks = cfg["validation_checks_per_epoch"]
    milestones = {
        epoch * batches + math.ceil(batches * quarter / n_checks)
        for epoch in range(cfg["max_epochs"])
        for quarter in range(1, n_checks + 1)
    }
    step, sums, history, elapsed = 0, {}, [], 0.0
    progress = OUT / "progress.pt"
    if progress.exists():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        if state["design"] != design:
            raise ValueError("Incompatible training checkpoint")
        resume(state["state"], params, opt, sched)
        step, sums, history, elapsed = (state[k] for k in ("step", "sums", "history", "elapsed"))

    def save():
        atomic_save(
            progress,
            {
                "design": design,
                "step": step,
                "sums": sums,
                "history": history,
                "elapsed": elapsed,
                "state": training_state(params, opt, sched),
            },
        )

    order_epoch = -1
    while True:
        if step in milestones and (not history or history[-1]["step"] < step):
            start = time.monotonic()
            output = OUT / f"valid_{step}.npy"
            with torch.no_grad(), deployed(policy, policy.merged()):
                scores = valid.evaluate(model, read(CONFIG)["sft"], output)
            n = sums["prompts"]
            checks = len(history) + 1
            row = {
                "check": checks,
                "step": step,
                "epoch_fraction": step / batches,
                "optimizer_updates": step * cfg["updates_per_rollout"],
                "training_requests": n,
                "proposals": sums["candidates"],
                "active_groups": sums["active_groups"],
                "active_fraction": sums["active_groups"] / n,
                "expected_reward": sums["expected_reward_sum"] / n,
                "kl": sums["kl_sum"] / n,
                "preference_loss": sums["preference_sum"] / n,
                "clipped_probability_mass": sums["clip_mass_sum"] / n,
                "mean_grad_norm": sums["grad_sum"] / n,
                "learning_rate": opt.param_groups[0]["lr"],
                "training_seconds": elapsed,
                "validation_seconds": time.monotonic() - start,
                "ranks_sha256": digest(output),
                **scores,
            }
            if scores["requests"] != 4532 or sums["candidates"] != n * cfg["group_size"]:
                raise ValueError("Incomplete validation window or rollout groups")
            atomic_save(OUT / f"adapter_{step}.pt", adapter_state(policy))
            history.append(row)
            sums, elapsed = {}, 0.0
            save()
            write_history(PUBLIC / "validation_history.csv", history)
            print(json.dumps({"validation": row}), flush=True)
        if (
            step == budget
            or selection([parent_scores, *history], cfg["min_delta"])[1] >= cfg["patience_checks"]
        ):
            break
        epoch, offset = divmod(step, batches)
        if epoch != order_epoch:
            order = np.random.default_rng(cfg["seed"] + epoch).permutation(len(prompts))
            order_epoch = epoch
        idx = order[offset * batch : (offset + 1) * batch]
        start = time.monotonic()
        result = update(policy, [prompts[i] for i in idx], targets[idx], vocabulary, cfg, opt, sched)
        for key, value in result.items():
            sums[key] = sums.get(key, 0) + value
        elapsed += time.monotonic() - start
        step += 1
        if step % 25 == 0 or step in milestones or step == 1:
            save()
            print(
                json.dumps(
                    {
                        "step": step,
                        "budget": budget,
                        "active_fraction": sums["active_groups"] / sums["prompts"],
                        "interval_training_seconds": elapsed,
                    }
                ),
                flush=True,
            )

    best, _ = selection(history, cfg["min_delta"])
    load_adapter(
        policy, torch.load(OUT / f"adapter_{best['step']}.pt", map_location="cpu", weights_only=True)
    )
    dest = OUT / "best"
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=OUT) as tmp, torch.no_grad(), deployed(policy, policy.merged()):
            stage = Path(tmp) / "best"
            model.save_pretrained(stage, safe_serialization=True, max_shard_size="5GB")
            tok.save_pretrained(stage)
            stage.replace(dest)
    adopted = best["product_ndcg10"] >= parent_scores["product_ndcg10"] + cfg["min_delta"]
    summary = {
        **design,
        "history": history,
        "selected": best,
        "selected_stage": "beam_grpo" if adopted else "sft",
        "parent_validation": parent_scores,
        "checkpoint_sha256": digest(dest / "model.safetensors"),
        "stop_reason": "budget" if step == budget else "validation_patience",
    }
    write_history(PUBLIC / "validation_history.csv", history)
    write_json(PUBLIC / "seed_42.json", summary)
    write_json(OUT / "summary.json", summary)
    print("Chosen by validation", summary["selected_stage"], "best RL step", best["step"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / ".training.lock"), timeout=0):
        train(args.smoke)
