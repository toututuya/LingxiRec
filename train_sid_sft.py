"""Continue the independent Industrial SFT using serving prompts and trainable tied SID rows."""

import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from data import EvalSidDataset
from filelock import FileLock
from industrial import DATA, ROOT, digest, load_catalog, model_identity, read_split, split_path
from peft import LoraConfig, get_peft_model
from prepare_data import FILES
from torch import nn
from torch.nn import functional as F
from train_industrial import write_json
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup, set_seed

PROJECTIONS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class TiedSidAdapter(nn.Module):
    def __init__(self, model, ids, cfg):
        super().__init__()
        if model.get_input_embeddings().weight.data_ptr() != model.get_output_embeddings().weight.data_ptr():
            raise ValueError("Expected Qwen tied input and output embeddings")
        self.adapter = get_peft_model(
            model,
            LoraConfig(
                r=cfg["rank"],
                lora_alpha=cfg["alpha"],
                lora_dropout=cfg["dropout"],
                target_modules=PROJECTIONS,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
        table = model.get_input_embeddings().weight
        self.register_buffer("ids", torch.tensor(ids, dtype=torch.long, device=table.device))
        lookup = torch.full((table.shape[0],), -1, dtype=torch.long, device=table.device)
        lookup[self.ids] = torch.arange(len(ids), device=table.device)
        self.register_buffer("lookup", lookup)
        self.sid_rows = nn.Parameter(table.detach().index_select(0, self.ids).float().clone())

    def answer_logits(self, input_ids, attention_mask, labels):
        model = self.adapter.get_base_model()
        embedded = model.get_input_embeddings()(input_ids)
        index = self.lookup[input_ids]
        catalog = F.embedding(index.clamp_min(0), self.sid_rows).to(embedded.dtype)
        inputs = torch.where((index >= 0).unsqueeze(-1), catalog, embedded)
        hidden = model.model(
            inputs_embeds=inputs, attention_mask=attention_mask, use_cache=False
        ).last_hidden_state
        targets = labels[:, 1:]
        active = targets.ne(-100)
        h = hidden[:, :-1][active]
        logits = model.lm_head(h)
        return logits.index_copy(1, self.ids, F.linear(h, self.sid_rows.to(h.dtype))).float(), targets[active]

    def loss_sums(self, batch):
        logits, targets = self.answer_logits(**batch)
        losses = F.cross_entropy(logits, targets, reduction="none")
        sid = self.lookup[targets] >= 0
        return torch.stack((losses.masked_select(sid).sum(), losses.masked_select(~sid).sum()))

    @torch.no_grad()
    def export(self):
        native = self.adapter.merge_and_unload(safe_merge=True)
        table = native.get_input_embeddings().weight
        table.index_copy_(0, self.ids, self.sid_rows.to(table.dtype))
        native.tie_weights()
        native.config.use_cache = True
        return native


def examples(split, catalog, tokenizer):
    rows = read_split(split, catalog)
    targets = {s: tokenizer.encode(s, add_special_tokens=False) for s in set(catalog.values())}
    suffix = tokenizer.encode("\n", add_special_tokens=False) + [tokenizer.eos_token_id]
    ds = EvalSidDataset(
        str(split_path(split)), tokenizer, max_len=512, test=False, category="industrial and scientific items"
    )
    if len(ds) != len(rows) or len(suffix) != 2:
        raise ValueError("Unexpected request count or response suffix")
    result = []
    for index, row in enumerate(rows):
        ex = ds[index]
        gold = targets[row["item_sid"]] + suffix
        if (
            len(gold) != 5
            or ex["labels"] != [-100] * (len(ex["input_ids"]) - 5) + gold
            or ex["input_ids"][-5:] != gold
        ):
            raise ValueError(f"Unaligned SID supervision in {split} row {index}")
        result.append(torch.tensor(ex["input_ids"], dtype=torch.long))
    return result


def collate(rows, pad, device):
    width = 8 * math.ceil(max(row.numel() for row in rows) / 8)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for i, row in enumerate(rows):
        n = row.numel()
        ids[i, :n], mask[i, :n], labels[i, n - 5 : n] = row, 1, row[-5:]
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device), "labels": labels.to(device)}


@torch.no_grad()
def validate(net, rows, micro, pad, device):
    net.eval()
    sums = torch.zeros(2, dtype=torch.float64, device=device)
    ordered = sorted(rows, key=len)
    for start in range(0, len(rows), micro):
        sums += net.loss_sums(collate(ordered[start : start + micro], pad, device))
    sid, suffix = sums.tolist()
    return {"sid_nll": sid / (3 * len(rows)), "answer_nll": (sid + suffix) / (5 * len(rows))}


def snapshot(params):
    return {name: p.detach().cpu().clone() for name, p in params.items()}


@torch.no_grad()
def restore(params, state):
    if params.keys() != state.keys():
        raise ValueError("Adapter parameters differ from checkpoint")
    for name, p in params.items():
        p.copy_(state[name])


def train(args):
    cfg = json.loads(args.config.read_text())
    parent = json.loads((args.parent / "lingxi_training.json").read_text())
    identity = model_identity(args.parent)
    if identity["model_revision"] != "lingxirec-sft-" + cfg["parent_sft_sha256"] or parent["smoke"]:
        raise ValueError("Expected the verified independent full SFT checkpoint")
    out = args.out
    micro = args.micro_batch or cfg["micro_batch"]
    effective = cfg["effective_batch"]
    if micro < 1 or effective % micro or torch.cuda.device_count() != 1:
        raise ValueError("Select one GPU and a microbatch dividing the effective batch")
    source_paths = [
        split_path("train"),
        split_path("valid"),
        DATA / "index/Industrial_and_Scientific.index.json",
    ]
    hashes = {p.relative_to(DATA).as_posix(): digest(p) for p in source_paths}
    if any(h != FILES[k] for k, h in hashes.items()):
        raise ValueError("Training inputs differ from the fixed source")
    design = {
        "training_stage": "sid_sft",
        "parent_sft_sha256": cfg["parent_sft_sha256"],
        "base_id": parent["base_id"],
        "base_revision": parent["base_revision"],
        "data_sha256": hashes,
        "config": cfg,
        "micro_batch": micro,
        "smoke": args.smoke,
    }
    design_file = out / "design.json"
    if design_file.exists() and json.loads(design_file.read_text()) != design:
        raise ValueError("Output belongs to another training design")
    if (out / "best").exists():
        model_identity(out / "best")
        write_json(out / "summary.json", json.loads((out / "best/lingxi_training.json").read_text()))
        return
    progress = out / "progress.pt"
    if progress.exists() and not args.resume:
        raise ValueError("Pass --resume to resume completed epochs")
    write_json(design_file, design)
    start = time.monotonic()
    set_seed(cfg["seed"])
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.parent, local_files_only=True)
    catalog = load_catalog()
    keys = sorted(
        {
            token
            for seq in tokenizer(sorted(set(catalog.values())), add_special_tokens=False)["input_ids"]
            for token in seq
        }
    )
    native = AutoModelForCausalLM.from_pretrained(
        args.parent, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    net = TiedSidAdapter(native, keys, cfg)
    params = {n: p for n, p in net.named_parameters() if p.requires_grad}
    if any(p.dtype != torch.float32 for p in params.values()):
        raise ValueError("All trainable optimizer weights must have FP32 master copies")
    training = examples("train", catalog, tokenizer)
    validation = examples("valid", catalog, tokenizer)
    epochs = cfg["epochs"]
    if args.smoke:
        training = sorted(training, key=len, reverse=True)[:effective] + training[:effective]
        validation = validation[:64]
        epochs = 1
    batch_count = math.ceil(len(training) / effective)
    steps = batch_count * epochs
    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in params.items() if n != "sid_rows"], "lr": cfg["lora_lr"]},
            {"params": [net.sid_rows], "lr": cfg["sid_lr"]},
        ],
        weight_decay=cfg["weight_decay"],
        fused=True,
    )
    sched = get_cosine_schedule_with_warmup(opt, int(steps * cfg["warmup_fraction"]), steps)
    initial = validate(net, validation, micro, tokenizer.pad_token_id, device)
    orig = net.sid_rows.detach().float().cpu().clone()
    done, elapsed, records, best = 0, 0.0, [], None
    if progress.exists():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        restore(params, state["params"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["scheduler"])
        torch.random.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        done, elapsed, records, best = state["epoch"], state["elapsed_s"], state["records"], state["best"]
    print(
        json.dumps(
            {
                "initial": initial,
                "train": len(training),
                "valid": len(validation),
                "steps": steps,
                "trainable": sum(p.numel() for p in params.values()),
                "resumed_after_epoch": done,
            }
        ),
        flush=True,
    )
    for epoch in range(done, epochs):
        net.train()
        order = np.random.default_rng(cfg["seed"] + epoch).permutation(len(training))
        sid_total = suffix_total = 0.0
        for i in range(batch_count):
            rows = sorted([training[j] for j in order[i * effective : (i + 1) * effective]], key=len)
            opt.zero_grad(set_to_none=True)
            sums = torch.zeros(2, device=device)
            for j in range(0, len(rows), micro):
                parts = net.loss_sums(collate(rows[j : j + micro], tokenizer.pad_token_id, device))
                loss = (parts[0] + cfg["suffix_weight"] * parts[1]) / (
                    len(rows) * (3 + 2 * cfg["suffix_weight"])
                )
                loss.backward()
                sums += parts.detach()
            torch.nn.utils.clip_grad_norm_(
                list(params.values()), cfg["max_grad_norm"], error_if_nonfinite=True
            )
            opt.step()
            sched.step()
            sc, ec = sums.tolist()
            sid_total += sc
            suffix_total += ec
            if (i + 1) % 25 == 0 or i == 0:
                print(
                    json.dumps(
                        {
                            "epoch": epoch + 1,
                            "step": epoch * batch_count + i + 1,
                            "of": steps,
                            "train_sid_nll": round(sc / (3 * len(rows)), 4),
                            "elapsed_s": round(elapsed + time.monotonic() - start),
                        }
                    ),
                    flush=True,
                )
        metrics = validate(net, validation, micro, tokenizer.pad_token_id, device)
        if not math.isfinite(metrics["sid_nll"]):
            raise ValueError("Nonfinite validation")
        if not records or metrics["sid_nll"] < min(r["sid_nll"] for r in records):
            best = snapshot(params)
        records.append(
            {
                "epoch": epoch + 1,
                "step": (epoch + 1) * batch_count,
                **metrics,
                "train_sid_nll": sid_total / (3 * len(training)),
                "train_answer_nll": (sid_total + suffix_total) / (5 * len(training)),
            }
        )
        print(json.dumps({"validation": records[-1]}), flush=True)
        temp = progress.with_suffix(".new")
        torch.save(
            {
                "params": snapshot(params),
                "best": best,
                "opt": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "cpu_rng": torch.random.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
                "epoch": epoch + 1,
                "elapsed_s": elapsed + time.monotonic() - start,
                "records": records,
            },
            temp,
        )
        temp.replace(progress)
    restore(params, best)
    selected = min(records, key=lambda x: x["sid_nll"])
    native = net.export().eval()
    trained_rows = native.get_input_embeddings().weight.detach().index_select(0, net.ids).float().cpu()
    delta = trained_rows - orig
    if not torch.isfinite(delta).all() or not delta.count_nonzero():
        raise RuntimeError("No finite update to exported SID embeddings")
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        folder = Path(scratch) / "best"
        native.save_pretrained(folder, safe_serialization=True, max_shard_size="5GB")
        tokenizer.save_pretrained(folder)
        summary = {
            **design,
            "training_examples": len(training),
            "validation_examples": len(validation),
            "updates_completed": steps,
            "selected_step": selected["step"],
            "selected_epoch": selected["epoch"],
            "initial_validation": initial,
            "validation": records,
            "trainable_parameters": sum(p.numel() for p in params.values()),
            "sid_parameters": net.sid_rows.numel(),
            "sid_token_count": len(keys),
            "sid_embedding_delta_l2": float(delta.norm()),
            "changed_sid_elements": int(delta.count_nonzero()),
            "gpu": torch.cuda.get_device_name(),
            "max_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "training_elapsed_s": elapsed + time.monotonic() - start,
            "checkpoint_sha256": digest(folder / "model.safetensors"),
        }
        write_json(folder / "lingxi_training.json", summary)
        folder.rename(out / "best")
    write_json(out / "summary.json", summary)
    print("Exported epoch", selected["epoch"], "SID NLL", selected["sid_nll"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=ROOT / "runs/industrial-sft/best")
    parser.add_argument("--config", type=Path, default=ROOT / "config/industrial_sid_sft.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.out = args.out or ROOT / "runs" / (
        "industrial-sid-sft-smoke" if args.smoke else "industrial-sid-sft"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.out / ".train.lock"), timeout=0):
        train(args)
