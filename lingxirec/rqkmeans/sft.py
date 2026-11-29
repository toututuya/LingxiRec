"""Train fresh tied SID rows and Qwen LoRA with complete product-ranking validation each epoch."""

import argparse
import csv
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup, set_seed

from lingxirec.data.packing import BASE, BASE_SHA256, PackedExamples
from lingxirec.io import digest, write_json
from lingxirec.models.sid_adapter import TiedSidAdapter
from lingxirec.rqkmeans.beam import Evaluator
from lingxirec.rqkmeans.dataset import mapping, prepare, tokenizer_for
from lingxirec.rqkmeans.quantize import CONFIG, RESULTS, RUN
from lingxirec.training.sid_sft import restore, snapshot


def atomic_save(path, data):
    temp = path.with_suffix(".new")
    torch.save(data, temp)
    temp.replace(path)


def training_state(params, opt, sched):
    return {
        "params": snapshot(params),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def resume(state, params, opt, sched):
    restore(params, state["params"])
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])


def selection(history, delta):
    """Rank by exact NDCG/HR/NLL; stop after patience epochs without cumulative meaningful NDCG gain."""
    best = max(history, key=lambda r: (r["product_ndcg10"], r["product_hr10"], -r["sid_nll"]))
    anchor = -math.inf
    stale = 0
    for row in history:
        if row["product_ndcg10"] >= anchor + delta:
            anchor = row["product_ndcg10"]
            stale = 0
        else:
            stale += 1
    return best, stale


def write_history(path, history):
    with tempfile.NamedTemporaryFile(
        mode="w", newline="", dir=path.parent, delete=False, encoding="utf8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    Path(stream.name).replace(path)


def build_adapter(tok, catalog, cfg, device):
    native = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    )
    native.resize_token_embeddings(len(tok), mean_resizing=False)
    native.tie_weights()
    ids = sorted({i for code in catalog.values() for i in tok.convert_tokens_to_ids(code)})
    table = native.get_input_embeddings().weight
    with torch.no_grad():
        init = torch.empty((len(ids), table.shape[1]), dtype=torch.float32).normal_(
            std=native.config.initializer_range
        )
        table.index_copy_(0, torch.tensor(ids), init.to(table.dtype))
    native.config.use_cache = False
    native = native.to(device)
    net = TiedSidAdapter(native, ids, cfg)
    net.adapter.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return net


def native_copy(tok, catalog, cfg, seed, parameters, device):
    # Copy into an independently initialized base so BF16 merge/unmerge never alters training weights.
    with torch.random.fork_rng(devices=[device.index or 0]):
        set_seed(seed)
        clone = build_adapter(tok, catalog, cfg, device)
        restore({n: p for n, p in clone.named_parameters() if p.requires_grad}, parameters)
        model = clone.export().eval()
        model.gradient_checkpointing_disable()
    return model


def batch_rows(data, indices, pad, device):
    rows = [data[i] for i in indices]
    width = max(len(row["input_ids"]) for row in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for i, row in enumerate(rows):
        n = len(row["input_ids"])
        ids[i, :n] = torch.tensor(row["input_ids"])
        mask[i, :n] = 1
        labels[i, :n] = torch.tensor(row["labels"])
    return dict(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device))


def train(seed, smoke):
    cfg = json.loads(CONFIG.read_text())["sft"]
    if torch.cuda.device_count() != 1:
        raise ValueError("Select exactly one GPU")
    if digest(BASE / "model.safetensors") != BASE_SHA256:
        raise ValueError("Unexpected general-purpose Qwen checkpoint")
    folder, metadata = prepare("train")
    _, valmeta = prepare("valid")
    catalog, design = mapping()
    tok = tokenizer_for(catalog)
    data = PackedExamples(folder / "train.npz")
    indices = np.arange(len(data))
    epochs = cfg["max_epochs"]
    if smoke:
        indices = np.r_[np.arange(112), np.arange(metadata["requests"], metadata["requests"] + 16)]
        epochs = 1
    device = torch.device("cuda:0")
    out = RUN / ("smoke" if smoke else "sft") / f"seed_{seed}"
    results = out if smoke else RESULTS / "sft"
    out.mkdir(exist_ok=True, parents=True)
    results.mkdir(exist_ok=True, parents=True)
    recipe = {
        "stage": "sft",
        "seed": seed,
        "smoke": smoke,
        "config": cfg,
        "variant": design["downstream_variant"],
        "mapping": design["downstream_mapping_sha256"],
        "base_sha256": BASE_SHA256,
        "train": metadata,
        "valid": valmeta,
        "supervised_examples": len(indices),
        "compute": torch.cuda.get_device_name(device),
    }
    lock = out / "design.json"
    if lock.exists() and json.loads(lock.read_text()) != recipe:
        raise ValueError("Incompatible SFT work directory")
    write_json(lock, recipe)
    complete = out / "summary.json"
    if complete.exists():
        if digest(out / "best/model.safetensors") != json.loads(complete.read_text())["checkpoint_sha256"]:
            raise ValueError("Completed SFT export differs from manifest")
        return
    set_seed(seed)
    net = build_adapter(tok, catalog, cfg, device)
    params = {n: p for n, p in net.named_parameters() if p.requires_grad}
    if any(p.dtype != torch.float32 for p in params.values()):
        raise ValueError("Optimizer master parameters must be FP32")
    effective = cfg["effective_batch"]
    micro = cfg["micro_batch"]
    batches = math.ceil(len(indices) / effective)
    steps = batches * epochs
    opt = torch.optim.AdamW(
        [
            {"params": [v for n, v in params.items() if n != "sid_rows"], "lr": cfg["lora_lr"]},
            {"params": [net.sid_rows], "lr": cfg["sid_lr"]},
        ],
        weight_decay=cfg["weight_decay"],
        fused=True,
    )
    sched = get_cosine_schedule_with_warmup(opt, int(steps * cfg["warmup_fraction"]), steps)
    evaluator = Evaluator(folder, "valid", tok, catalog, device, limit=16 if smoke else None)
    progress = out / "progress.pt"
    history = []
    offset = 0
    totals = {"ce": 0.0, "tokens": 0, "gradient": 0.0, "seconds": 0.0}
    if progress.exists():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        if state["mapping"] != recipe["mapping"]:
            raise ValueError("Checkpoint/catalog mismatch")
        resume(state, params, opt, sched)
        history, offset, totals = state["history"], state["offset"], state["totals"]
        if history and offset == 0 and not (out / f"epoch_{len(history)}.pt").exists():
            os.link(progress, out / f"epoch_{len(history)}.pt")
        del state

    def save(offset, totals):
        atomic_save(
            progress,
            dict(
                training_state(params, opt, sched),
                mapping=recipe["mapping"],
                history=history,
                offset=offset,
                totals=totals,
            ),
        )

    print(
        json.dumps(
            {
                "stage": "start",
                "seed": seed,
                "epochs": epochs,
                "batches_per_epoch": batches,
                "resumed_epochs": len(history),
                "next_batch": offset,
                "variant": recipe["variant"],
            }
        ),
        flush=True,
    )
    lengths = np.diff(data.offsets)
    for epoch in range(len(history) + 1, epochs + 1):
        if history and selection(history, cfg["min_delta"])[1] >= cfg["patience"]:
            break
        order = np.random.default_rng(seed + epoch - 1).permutation(indices)
        net.train()
        last = time.monotonic()
        for i in range(offset, batches):
            group = order[i * effective : (i + 1) * effective]
            group = group[np.argsort(lengths[group], kind="stable")]
            count = int(np.sum(lengths[group] - data.prefixes[group]))
            opt.zero_grad(set_to_none=True)
            running = torch.zeros((), device=device)
            for j in range(0, len(group), micro):
                batch = batch_rows(data, group[j : j + micro], tok.pad_token_id, device)
                logits, targets = net.answer_logits(**batch)
                value = F.cross_entropy(logits, targets, reduction="sum")
                (value / count).backward()
                running += value.detach()
                del logits, targets, value
            grad = torch.nn.utils.clip_grad_norm_(
                list(params.values()), cfg["max_grad_norm"], error_if_nonfinite=True
            )
            opt.step()
            sched.step()
            totals["ce"] += float(running)
            totals["tokens"] += count
            totals["gradient"] += float(grad)
            if (i + 1) % 25 == 0 or i == 0 or i + 1 == batches:
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "batch": i + 1,
                            "of": batches,
                            "loss": round(float(running) / count, 4),
                            "seconds": round(totals["seconds"] + time.monotonic() - last),
                        }
                    ),
                    flush=True,
                )
            if (i + 1) % 50 == 0 or i + 1 == batches:
                totals["seconds"] += time.monotonic() - last
                save(i + 1, totals)
                last = time.monotonic()
        evaluation_start = time.monotonic()
        native = native_copy(tok, catalog, cfg, seed, snapshot(params), device)
        metrics = evaluator.evaluate(native, cfg, out / f"valid_epoch_{epoch}.npy")
        del native
        torch.cuda.empty_cache()
        history.append(
            {
                "seed": seed,
                "epoch": epoch,
                "step": epoch * batches,
                "train_loss": totals["ce"] / totals["tokens"],
                "mean_grad_norm": totals["gradient"] / batches,
                "lora_lr": sched.get_last_lr()[0],
                "sid_lr": sched.get_last_lr()[1],
                "training_seconds": totals["seconds"],
                "validation_seconds": time.monotonic() - evaluation_start,
                **metrics,
            }
        )
        totals = {"ce": 0.0, "tokens": 0, "gradient": 0.0, "seconds": 0.0}
        offset = 0
        save(0, totals)
        archive = out / f"epoch_{epoch}.pt"
        if not archive.exists():
            os.link(progress, archive)
        write_history(out / "training_history.csv", history)
        write_history(results / f"seed_{seed}_history.csv", history)
        print(json.dumps({"validation": history[-1]}), flush=True)
    best, stale = selection(history, cfg["min_delta"])
    archive = out / f"epoch_{best['epoch']}.pt"
    if not archive.exists() and best["epoch"] == len(history):
        os.link(progress, archive)
    trained = torch.load(archive, map_location="cpu", weights_only=True)
    restore(params, trained["params"])
    del trained
    model = net.export().eval()
    model.gradient_checkpointing_disable()
    dest = out / "best"
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            stage = Path(tmp) / "best"
            model.save_pretrained(stage, safe_serialization=True, max_shard_size="5GB")
            tok.save_pretrained(stage)
            stage.replace(dest)
    summary = {
        "stage": "sft",
        "seed": seed,
        "smoke": smoke,
        "variant": recipe["variant"],
        "mapping": recipe["mapping"],
        "base_sha256": BASE_SHA256,
        "train_examples": len(indices),
        "validation_requests": len(evaluator.targets),
        "trainable_parameters": sum(p.numel() for p in params.values()),
        "selection": "product NDCG@10, HR@10, -SID NLL",
        "stop": "patience" if stale >= cfg["patience"] else "epoch_cap",
        "history": history,
        "selected": best,
        "checkpoint_sha256": digest(dest / "model.safetensors"),
    }
    write_json(results / f"seed_{seed}.json", summary)
    write_json(complete, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RUN / f".sft_{args.seed}_{args.smoke}.lock"), timeout=0):
        train(args.seed, args.smoke)
