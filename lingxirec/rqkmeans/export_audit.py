"""Compare the unmerged BF16 adapter with the actual deployed native checkpoint on fixed validation rows."""

import argparse
import json

import numpy as np
import torch
from transformers import AutoModelForCausalLM, set_seed

from lingxirec.data.packing import PackedExamples
from lingxirec.io import digest, write_json
from lingxirec.rqkmeans.dataset import mapping, prepare, tokenizer_for
from lingxirec.rqkmeans.quantize import CONFIG, RESULTS, RUN
from lingxirec.rqkmeans.sft import batch_rows, build_adapter
from lingxirec.training.sid_sft import restore


@torch.no_grad()
def audit(seed, device, smoke=False):
    out = RUN / ("smoke" if smoke else "sft") / f"seed_{seed}"
    summary = json.loads((out / "summary.json").read_text())
    catalog, design = mapping()
    if (
        summary["mapping"] != design["downstream_mapping_sha256"]
        or digest(out / "best/model.safetensors") != summary["checkpoint_sha256"]
    ):
        raise ValueError("Incompatible export or catalog")
    folder, _ = prepare("valid")
    data = PackedExamples(folder / "valid.npz")
    tok = tokenizer_for(catalog)
    sample = np.linspace(0, len(data) - 1, 8, dtype=int)
    batch = batch_rows(data, sample, tok.pad_token_id, device)
    set_seed(seed)
    adapter = build_adapter(tok, catalog, json.loads(CONFIG.read_text())["sft"], device)
    epoch = summary["selected"]["epoch"]
    state = torch.load(out / f"epoch_{epoch}.pt", map_location="cpu", weights_only=True)
    restore({n: p for n, p in adapter.named_parameters() if p.requires_grad}, state["params"])
    del state
    adapter.eval()
    logits, targets = adapter.answer_logits(**batch)
    rows = adapter.sid_rows.to(torch.bfloat16).clone()
    ids = adapter.ids.clone()
    del adapter
    model = (
        AutoModelForCausalLM.from_pretrained(
            out / "best", dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    table = model.get_input_embeddings().weight
    if table.data_ptr() != model.lm_head.weight.data_ptr() or not torch.equal(
        table.index_select(0, ids), rows
    ):
        raise ValueError("Learned SID embeddings differ in the served checkpoint")
    hidden = model.model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
    ).last_hidden_state
    native = model.lm_head(hidden[:, :-1][batch["labels"][:, 1:] != -100]).float()
    diff = (native - logits).abs()
    if not torch.isfinite(diff).all():
        raise ValueError("Non-finite logits in export audit")
    nll = torch.nn.functional.cross_entropy
    result = {
        "seed": seed,
        "smoke": smoke,
        "epoch": epoch,
        "device": str(device),
        "precision": "BF16 forward, FP32 comparisons",
        "requests": len(sample),
        "answer_positions": len(targets),
        "vocabulary": native.shape[1],
        "logit_mean_abs": diff.mean().item(),
        "logit_rms": diff.square().mean().sqrt().item(),
        "logit_max_abs": diff.max().item(),
        "top1_agreement": (native.argmax(-1) == logits.argmax(-1)).float().mean().item(),
        "unmerged_answer_nll": nll(logits, targets).item(),
        "served_answer_nll": nll(native, targets).item(),
        "identical_tied_sid_rows": True,
        "checkpoint_sha256": summary["checkpoint_sha256"],
    }
    path = (out if smoke else RESULTS / "sft") / f"export_audit_seed_{seed}.json"
    write_json(path, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    audit(args.seed, torch.device(args.device), args.smoke)
