"""Run one pass of sampled, catalog-constrained GRPO from a verified LingxiRec SFT checkpoint."""

import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup, set_seed

from lingxirec.checkpoints import model_identity
from lingxirec.data.catalog import load_catalog, read_split, split_path
from lingxirec.data.prepare import FILES, NAME
from lingxirec.io import digest, write_json
from lingxirec.models.grpo import (
    CatalogTrie,
    LastBlockPolicy,
    group_rewards,
    log_distribution,
    policy_loss,
    sample_group,
    validation_features,
    validation_nll,
)
from lingxirec.paths import DATA, ROOT
from vendor.minionerec.data import EvalSidDataset


def load_examples(split, catalog, encoded, tokenizer):
    rows = read_split(split, catalog)
    dataset = EvalSidDataset(
        str(split_path(split)), tokenizer, test=True, category="industrial and scientific items"
    )
    if len(dataset) != len(rows):
        raise ValueError("The prompt and label counts differ")
    return [(dataset[i]["input_ids"], encoded[row["item_sid"]]) for i, row in enumerate(rows)]


def adapter_state(policy):
    return [p.detach().cpu().clone() for p in (policy.a, policy.b)]


@torch.no_grad()
def load_adapter(policy, weights):
    policy.a.copy_(weights[0])
    policy.b.copy_(weights[1])


def update_batch(policy, batch, cfg, optimizer, scheduler, rng, pad):
    group = cfg["group_size"]
    micro = cfg["rollout_micro_batch"]
    with torch.no_grad():
        weight = policy.merged()
        samples = [
            sample_group(policy, [p for p, _ in batch[i : i + micro]], group, rng, weight, pad)
            for i in range(0, len(batch), micro)
        ]
        residual, activation, states, actions, old, leaves = [torch.cat(parts) for parts in zip(*samples)]
        del samples
        if (leaves < 0).any():
            raise ValueError("Generated a SID outside the catalog")
        targets = torch.tensor([policy.trie.leaf[s] for _, s in batch], device=leaves.device)
        correct, rewards, advantages = group_rewards(leaves, targets, old, cfg["advantage_epsilon"])
        edges = policy.trie.transitions[states]
        reference = log_distribution(policy.logits(residual, activation, policy.weight), edges)
    drift = clipped = norm = objective = 0.0
    for _ in range(cfg["updates_per_rollout"]):
        optimizer.zero_grad(set_to_none=True)
        logps = log_distribution(policy.logits(residual, activation, policy.merged()), edges)
        loss, kl, fraction = policy_loss(
            logps,
            reference,
            edges,
            actions,
            old,
            advantages.unsqueeze(-1),
            cfg["clip_epsilon"],
            cfg["kl_beta"],
        )
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            [policy.a, policy.b], cfg["max_grad_norm"], error_if_nonfinite=True
        )
        optimizer.step()
        scheduler.step()
        objective += float(loss.detach())
        drift += float(kl)
        clipped += float(fraction)
        norm += float(grad)
    n = len(batch)
    updates = cfg["updates_per_rollout"]
    ordered = leaves.sort(1).values
    return {
        "prompts": n,
        "completions": n * group,
        "matched_completions": int(correct.sum()),
        "informative_groups": int((rewards.amax(1) > rewards.amin(1)).sum()),
        "groups_with_hit": int(correct.any(1).sum()),
        "distinct_completions_within_groups": int((ordered[:, 1:] != ordered[:, :-1]).sum()) + n,
        "kl_prompt_sum": drift * n / updates,
        "objective_prompt_sum": objective * n / updates,
        "reward_completion_sum": float(rewards.sum()),
        "clipped_prompt_sum": clipped * n / updates,
        "grad_prompt_sum": norm * n / updates,
    }


def run(args):
    cfg = json.loads(args.config.read_text())
    seed = cfg["seed"]
    parent = json.loads((args.parent / "lingxi_training.json").read_text())
    identity = model_identity(args.parent)
    if not identity["model_revision"].startswith("lingxirec-sft-") or (parent["smoke"] and not args.smoke):
        raise ValueError("Formal GRPO requires a trained, non-smoke LingxiRec SFT parent")
    files = [split_path(s) for s in ("train", "valid")] + [DATA / "index" / f"{NAME}.index.json"]
    sources = {p.relative_to(DATA).as_posix(): digest(p) for p in files}
    if any(FILES[k] != v for k, v in sources.items()):
        raise ValueError("Industrial training, validation or catalog checksum differs")
    design = {
        "training_stage": "grpo",
        "base_id": parent["base_id"],
        "base_revision": parent["base_revision"],
        "parent_sft_sha256": parent["checkpoint_sha256"],
        "parent_sft_step": parent["selected_step"],
        "smoke": args.smoke,
        "data_sha256": sources,
        "config": cfg,
    }
    out = args.out
    design_path = out / "design.json"
    if design_path.exists() and json.loads(design_path.read_text()) != design:
        raise ValueError("Output already belongs to a different run")
    if (out / "best").exists():
        model_identity(out / "best")
        write_json(out / "summary.json", json.loads((out / "best/lingxi_training.json").read_text()))
        return
    progress = out / "progress.pt"
    if progress.exists() and not args.resume:
        raise ValueError("Pass --resume to continue the saved rollout boundary")
    write_json(design_path, design)
    set_seed(seed)
    started = time.monotonic()
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(args.parent, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.parent, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device)
    catalog = load_catalog()
    encoded = {s: tuple(tokenizer.encode(s, add_special_tokens=False)) for s in set(catalog.values())}
    trie = CatalogTrie(encoded.values(), device)
    policy = LastBlockPolicy(model, trie, cfg["lora_rank"], cfg["lora_alpha"])
    training = load_examples("train", catalog, encoded, tokenizer)
    valid = load_examples("valid", catalog, encoded, tokenizer)
    batch_size = cfg["prompts_per_batch"]
    order = np.random.default_rng(seed).permutation(len(training)).tolist()
    if args.smoke:
        order = order[: 4 * batch_size]
        valid = valid[:64]
    batches = math.ceil(len(order) / batch_size)
    total_steps = batches * cfg["updates_per_rollout"]
    checks = {
        math.ceil(batches * i / cfg["validation_checks"]) for i in range(1, cfg["validation_checks"] + 1)
    }
    val_cache = validation_features(policy, valid, cfg["rollout_micro_batch"], tokenizer.pad_token_id)
    optimizer = torch.optim.AdamW([policy.a, policy.b], lr=cfg["learning_rate"], weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, math.ceil(total_steps * cfg["warmup_ratio"]), total_steps
    )
    initial_nll = validation_nll(policy, val_cache, policy.weight)
    completed, elapsed = 0, 0.0
    totals, validation, best_state = {}, [], None
    if progress.exists():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        load_adapter(policy, saved["adapter"])
        best_state = saved["best"]
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        rng.set_state(saved["rng"])
        completed, elapsed = saved["batches"], saved["elapsed_s"]
        totals, validation = saved["totals"], saved["validation"]
    print(
        json.dumps(
            {
                "training_prompts": len(order),
                "total_batches": batches,
                "optimizer_steps": total_steps,
                "initial_validation_sid_nll": initial_nll,
                "resuming_after_batch": completed,
            }
        ),
        flush=True,
    )
    for index in range(completed, batches):
        batch = [training[i] for i in order[index * batch_size : (index + 1) * batch_size]]
        metrics = update_batch(policy, batch, cfg, optimizer, scheduler, rng, tokenizer.pad_token_id)
        for k, v in metrics.items():
            totals[k] = totals.get(k, 0) + v
        done = index + 1
        if done in checks:
            with torch.no_grad():
                nll = validation_nll(policy, val_cache, policy.merged())
            if not math.isfinite(nll):
                raise ValueError("Nonfinite validation loss")
            if not validation or nll < min(r["nll"] for r in validation):
                best_state = adapter_state(policy)
            validation.append({"batch": done, "step": done * cfg["updates_per_rollout"], "nll": nll})
            print(json.dumps({"validation": validation[-1]}), flush=True)
        if done % 10 == 0 or done == 1 or done in checks:
            print(
                json.dumps(
                    {
                        "batch": done,
                        "prompts": totals["prompts"],
                        "informative": totals["informative_groups"],
                        "kl": totals["kl_prompt_sum"] / totals["prompts"],
                        "elapsed_s": round(elapsed + time.monotonic() - started),
                    }
                ),
                flush=True,
            )
        if done % 25 == 0 or done in checks:
            temporary = progress.with_suffix(".new")
            torch.save(
                {
                    "batches": done,
                    "elapsed_s": elapsed + time.monotonic() - started,
                    "adapter": adapter_state(policy),
                    "best": best_state,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "rng": rng.get_state(),
                    "totals": totals,
                    "validation": validation,
                },
                temporary,
            )
            temporary.replace(progress)
    load_adapter(policy, best_state)
    selected = min(validation, key=lambda row: row["nll"])
    with torch.no_grad():
        merged = policy.merged()
        delta = merged.float() - policy.weight.float()
        changed = int(delta.count_nonzero())
        if not changed or not totals["informative_groups"]:
            raise ValueError("No reward-bearing update changed the deployed checkpoint")
        policy.weight.copy_(merged)
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        folder = Path(scratch) / "best"
        model.config.use_cache = True
        model.save_pretrained(folder, safe_serialization=True, max_shard_size="5GB")
        tokenizer.save_pretrained(folder)
        summary = {
            **design,
            "training_prompts": len(order),
            "validation_prompts": len(valid),
            "updates_completed": total_steps,
            "selected_step": selected["step"],
            "initial_validation_sid_nll": initial_nll,
            "validation": validation,
            "best_validation_sid_nll": selected["nll"],
            "trainable_parameters": policy.a.numel() + policy.b.numel(),
            "probe": {
                "name": "last_layer.mlp.down_proj.weight",
                "changed": changed,
                "elements": delta.numel(),
                "l2_delta": float(delta.norm()),
            },
            "rollout": {k: v for k, v in totals.items() if not k.endswith("_sum")},
            "mean_policy_kl": totals["kl_prompt_sum"] / len(order),
            "mean_clipped_fraction": totals["clipped_prompt_sum"] / len(order),
            "mean_gradient_norm": totals["grad_prompt_sum"] / len(order),
            "elapsed_s": elapsed + time.monotonic() - started,
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "max_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "checkpoint_sha256": digest(folder / "model.safetensors"),
        }
        write_json(folder / "lingxi_training.json", summary)
        folder.rename(out / "best")
    write_json(out / "summary.json", summary)
    print("Selected GRPO update", selected["step"], "checksum", summary["checkpoint_sha256"], flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=ROOT / "runs/industrial-sft/best")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/industrial_grpo.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    args.out = args.out or ROOT / "runs" / ("industrial-grpo-smoke" if args.smoke else "industrial-grpo")
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.out / ".train.lock"), timeout=0):
        run(args)


if __name__ == "__main__":
    main()
