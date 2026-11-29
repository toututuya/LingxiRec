"""Paired native validation and frozen test evaluation for the single-seed beam GRPO run."""

import argparse
import json

import numpy as np
import torch
from filelock import FileLock
from transformers import AutoModelForCausalLM, AutoTokenizer

from lingxirec.data.catalog import load_catalog, read_split, split_path
from lingxirec.evaluation.comparison import paired_statistics
from lingxirec.io import digest, write_json
from lingxirec.paths import ROOT
from lingxirec.rqkmeans.beam import Evaluator
from lingxirec.rqkmeans.dataset import mapping, prepare
from lingxirec.rqkmeans.quantize import CONFIG, RESULTS, RUN

ARM_CONFIG = ROOT / "configs/rqkmeans_beam_grpo.json"
OUT = RUN / "beam_grpo/seed_42"
PUBLIC = RESULTS / "beam_grpo"
PARENT = RUN / "sft/seed_42"
DECODE = ROOT / "lingxirec/rqkmeans/beam.py"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def native(checkpoint):
    return (
        AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        )
        .eval()
        .to("cuda")
    )


def record(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f"Existing {path.name} belongs to a different experiment")
    write_json(path, value)


def baseline():
    OUT.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    parent = read(PARENT / "summary.json")
    catalog, design = mapping()
    checkpoint = PARENT / "best"
    identity = {
        "parent": digest(checkpoint / "model.safetensors"),
        "mapping": design["downstream_mapping_sha256"],
        "decoder_sha256": digest(DECODE),
        "validation_sha256": digest(split_path("valid")),
        "decode": read(CONFIG)["sft"],
    }
    if (
        parent["smoke"]
        or parent["checkpoint_sha256"] != identity["parent"]
        or parent["mapping"] != identity["mapping"]
    ):
        raise ValueError("Expected the formal SFT parent and its matching mapping")
    output, ranks = OUT / "parent_validation.json", OUT / "parent_valid_ranks.npy"
    if output.exists():
        result = read(output)
        if result["identity"] != identity or digest(ranks) != result["ranks_sha256"]:
            raise ValueError("Parent validation cache changed")
    else:
        folder, _ = prepare("valid")
        tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        valid = Evaluator(folder, "valid", tok, catalog, "cuda")
        scores = valid.evaluate(native(checkpoint), identity["decode"], ranks)
        if scores["requests"] != 4532:
            raise ValueError("Incomplete parent validation")
        result = {
            "identity": identity,
            "scores": scores,
            "ranks_sha256": digest(ranks),
            "pre_export_sft_scores": parent["selected"],
        }
        write_json(output, result)
    write_json(PUBLIC / "parent_validation.json", result)
    print(
        "Native SFT validation",
        result["scores"]["product_hits10"],
        result["scores"]["product_ndcg10"],
        flush=True,
    )
    return result


def positions(ranks, gold):
    found = ranks == np.asarray(gold)[:, None]
    if ranks.shape != (len(gold), 50) or (found.sum(axis=1) > 1).any():
        raise ValueError("Expected 50 different product slots per request")
    return np.where(found.any(axis=1), found.argmax(axis=1) + 1, 0)


def paired(split, evaluator, baseline_ranks, trial_ranks, baseline_scores, trial_scores):
    lookup = {sid: i for i, sid in enumerate(evaluator.trie.leaves)}
    if len(lookup) != len(evaluator.codes):
        raise ValueError("This evaluation requires the one-to-one collision-suffix codebook")
    gold = [lookup[evaluator.codes[int(i)]] for i in evaluator.targets]
    before = positions(np.load(baseline_ranks, allow_pickle=False), gold)
    after = positions(np.load(trial_ranks, allow_pickle=False), gold)
    rows = read_split(split, load_catalog())
    if [int(row["item_id"]) for row in rows] != evaluator.targets.tolist():
        raise ValueError("Row order differs in paired comparison")
    users = [row["user_id"] for row in rows]
    cfg = read(ARM_CONFIG)
    result = paired_statistics(before, after, users, cfg["paired_bootstrap_replicates"], cfg["seed"])
    for key, score in (("hr_at_10", "product_hr10"), ("ndcg_at_10", "product_ndcg10")):
        if not np.isclose(result[key]["delta"], trial_scores[score] - baseline_scores[score], atol=1e-12):
            raise ValueError("Paired positions and reported metrics disagree")
    return {
        "requests": len(rows),
        "users": len(set(users)),
        "replicates": cfg["paired_bootstrap_replicates"],
        **result,
    }


def final():
    sft = baseline()
    trial = read(OUT / "summary.json")
    old_lock = read(RUN / "frozen.json")
    ident = sft["identity"]
    best = trial["selected"]
    if (
        trial["parent"] != ident["parent"]
        or trial["mapping"] != ident["mapping"]
        or trial["config"] != read(ARM_CONFIG)
        or best["requests"] != 4532
        or digest(OUT / "best/model.safetensors") != trial["checkpoint_sha256"]
        or old_lock["models"]["sft"]["model_sha256"] != ident["parent"]
        or old_lock["mapping"] != ident["mapping"]
    ):
        raise ValueError("Frozen comparison manifest does not match the parents")
    adopted = best["product_ndcg10"] >= sft["scores"]["product_ndcg10"] + trial["config"]["min_delta"]
    lock = {
        "seed": 42,
        "mapping": ident["mapping"],
        "parent_sha256": ident["parent"],
        "beam_grpo_sha256": trial["checkpoint_sha256"],
        "selected_step": best["step"],
        "stage": "beam_grpo" if adopted else "sft",
        "selection_metric": "full validation product_ndcg10",
        "min_delta": trial["config"]["min_delta"],
        "decoder_sha256": digest(DECODE),
        "config_sha256": digest(ARM_CONFIG),
        "decode_beams": ident["decode"]["beams"],
    }
    if lock["stage"] != trial["selected_stage"] or lock["decoder_sha256"] != ident["decoder_sha256"]:
        raise ValueError("Validation selection or decoder changed")
    record(OUT / "frozen.json", lock)
    record(PUBLIC / "frozen.json", lock)
    catalog, _ = mapping()
    tok = AutoTokenizer.from_pretrained(OUT / "best", local_files_only=True)
    parent_tok = AutoTokenizer.from_pretrained(PARENT / "best", local_files_only=True)
    if tok.get_vocab() != parent_tok.get_vocab() or tok.eos_token_id != parent_tok.eos_token_id:
        raise ValueError("Both models must use identical token IDs")
    valid_folder, _ = prepare("valid")
    valid = Evaluator(valid_folder, "valid", tok, catalog, "cuda")
    valid_path = OUT / f"valid_{best['step']}.npy"
    if digest(valid_path) != best["ranks_sha256"]:
        raise ValueError("Selected validation ranks changed")
    val_pair = paired("valid", valid, OUT / "parent_valid_ranks.npy", valid_path, sft["scores"], best)
    folder, _ = prepare("test")
    test = Evaluator(folder, "test", tok, catalog, "cuda")
    before = read(RUN / "test_sft_42.json")
    prev = RUN / "test_sft_42_ranks.npy"
    if before["frozen"] != old_lock or digest(prev) != before["ranks_sha256"] or len(test.targets) != 4533:
        raise ValueError("Prior SFT predictions or test protocol changed")
    trial_cache = OUT / "beam_test.json"
    ranks = OUT / "beam_test_ranks.npy"
    if trial_cache.exists():
        cached = read(trial_cache)
        if cached["frozen"] != lock or cached["ranks_sha256"] != digest(ranks):
            raise ValueError("New test prediction cache changed")
        scores = cached["scores"]
    else:
        scores = test.evaluate(native(OUT / "best"), ident["decode"], ranks)
        write_json(trial_cache, {"scores": scores, "frozen": lock, "ranks_sha256": digest(ranks)})
    result = {
        "frozen": lock,
        "test_sha256": digest(split_path("test")),
        "validation_pair": val_pair,
        "sft_test": before["scores"],
        "beam_grpo_test": scores,
        "test_pair": paired("test", test, prev, ranks, before["scores"], scores),
    }
    write_json(PUBLIC / "paired_evaluation.json", result)
    print("Test", scores["product_hits10"], scores["product_ndcg10"], "selected", lock["stage"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["baseline", "final"])
    stage = p.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / ".evaluation.lock"), timeout=0):
        (baseline if stage == "baseline" else final)()
