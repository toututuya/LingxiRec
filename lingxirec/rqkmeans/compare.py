"""Validation-only codebook ablations and the frozen, single-pass 4,533-request test comparison."""

import argparse
import json
from collections import Counter, defaultdict

import torch
from filelock import FileLock
from transformers import AutoModelForCausalLM, AutoTokenizer

from lingxirec.data.catalog import load_catalog, read_split, split_path, train_counts
from lingxirec.evaluation.ranking import tally
from lingxirec.io import digest, write_json
from lingxirec.paths import ROOT
from lingxirec.rqkmeans.beam import Evaluator
from lingxirec.rqkmeans.dataset import mapping, prepare
from lingxirec.rqkmeans.metrics import assess, assess_sid_ranks
from lingxirec.rqkmeans.quantize import ART, CONFIG, RESULTS, RUN
from lingxirec.rqkmeans.sft import write_history


def ranker(catalog, frequency, transitions):
    popular = sorted(catalog, key=lambda i: (-frequency[i], i))[:50]
    cache = {}

    def next_rank(previous):
        if previous not in cache:
            following = transitions.get(previous, {})
            items = sorted(following, key=lambda i: (-following[i], -frequency[i], i))
            items.extend(i for i in popular if i not in following)
            cache[previous] = items[:50]
        return cache[previous]

    return popular, next_rank


def ablation():
    old = load_catalog()
    train = read_split("train", old)
    valid = read_split("valid", old)
    frequency, _ = train_counts(train)
    targets = [int(r["item_id"]) for r in valid]
    designs = []
    for k in (64, 128, 256):
        codes = json.loads((ART / f"codebooks/k{k}/item_to_sid.json").read_text())
        for depth in (2, 3):
            designs.append((f"rq_{k}_depth{depth}", {int(i): tuple(v[:depth]) for i, v in codes.items()}))
    for name in ("four_level", "collision_suffix"):
        codes = json.loads((ART / f"ablations/{name}/item_to_sid.json").read_text())
        designs.append((name, {int(i): tuple(v) for i, v in codes.items()}))
    designs.append(("author", old))
    results = []
    for name, codes in designs:
        sid_freq = Counter()
        transitions = defaultdict(Counter)
        for row in train:
            sid = codes[int(row["item_id"])]
            sid_freq[sid] += 1
            prev = row["previous_item"]
            if prev is not None:
                transitions[codes[prev]][sid] += 1
        _, rank = ranker(set(codes.values()), sid_freq, transitions)
        predicted = [rank(codes.get(r["previous_item"])) for r in valid]
        results.append(
            {
                "model": "train_sid_transition",
                "variant": name,
                **assess_sid_ranks(targets, predicted, codes, frequency),
            }
        )
    write_history(RESULTS / "validation_ablation.csv", results)


def freeze(seed):
    cfg = json.loads(CONFIG.read_text())
    _, design = mapping()
    selected = {}
    for name in ("sft", "grpo"):
        directory = RUN / name / f"seed_{seed}"
        data = json.loads((directory / "summary.json").read_text())
        if (
            data.get("smoke")
            or data["mapping"] != design["downstream_mapping_sha256"]
            or data["selected"]["requests"] != 4532
        ):
            raise ValueError("Expected full new-code validation before final testing")
        sha = digest(directory / "best/model.safetensors")
        if data["checkpoint_sha256"] != sha:
            raise ValueError("Selected model checksum mismatch")
        selected[name] = {
            "model_sha256": sha,
            "validation_epoch": data["selected"]["epoch"],
            "validation_ndcg10": data["selected"]["product_ndcg10"],
        }
    if data["parent"] != selected["sft"]["model_sha256"]:
        raise ValueError("The GRPO reference and selected SFT do not match")
    frozen = {
        "seed": seed,
        "variant": design["downstream_variant"],
        "mapping": design["downstream_mapping_sha256"],
        "model_selection": data["selected_stage"],
        "models": selected,
        "decode": cfg["sft"]["beams"],
        "config_sha256": digest(CONFIG),
        "representative": "highest training target count, then smallest numeric product ID",
    }
    path = RUN / "frozen.json"
    if path.exists() and json.loads(path.read_text()) != frozen:
        raise ValueError("A different official test design was already frozen")
    write_json(path, frozen)
    return frozen


def final(seed):
    locked = freeze(seed)
    folder, _ = prepare("test")
    catalog = load_catalog()
    train = read_split("train", catalog)
    test = read_split("test", catalog)
    counts, transitions = train_counts(train)
    targets = [int(r["item_id"]) for r in test]
    popular, next_rank = ranker(catalog, counts, transitions)
    rows = []

    def add(name, scheme, data):
        if data["requests"] != 4533:
            raise ValueError("Official denominator differs")
        rows.append(
            {
                "model": name,
                "semantic_ids": scheme,
                **{k: v for k, v in data.items() if k not in ("sid_nll", "semantic_prefix3_nll")},
            }
        )

    for name, rankings in [
        ("Train popularity", [popular] * len(test)),
        ("Product transition", [next_rank(r["previous_item"]) for r in test]),
    ]:
        scores = assess(targets, rankings, [[catalog[i] for i in row] for row in rankings], catalog)
        add(name, "author (product slots projected)", scores)
    for name, directory in [
        ("MiniOneRec public", "industrial-test"),
        ("LingxiRec previous SFT", "industrial-sid-sft-test"),
    ]:
        archived = json.loads((ROOT / "results" / f"{directory}.json").read_text())
        pred_file = ROOT / "runs" / directory / "predictions.json"
        if (
            digest(pred_file) != archived["predictions_sha256"]
            or digest(split_path("test")) != archived["split_sha256"]["test"]
        ):
            raise ValueError("Archived baseline predictions or split differ")
        preds = json.loads(pred_file.read_text())
        verified = tally(test, preds, catalog, counts, transitions, 50)
        scores = assess_sid_ranks(
            targets, [[s.strip().strip('"') for s in r["predict"]] for r in preds], catalog, counts
        )
        for k in (1, 5, 10, 20, 50):
            for label, level in (("product", "actual_item"), ("sid", "author_sid")):
                if (
                    scores[f"{label}_hits{k}"] != verified[level][str(k)]["hits"]
                    or verified[level][str(k)] != archived[level][str(k)]
                ):
                    raise ValueError("Archived baseline metrics mismatch")
        add(name, "author", scores)
    codebook, _ = mapping()
    cfg = json.loads(CONFIG.read_text())["sft"]
    for name in ("sft", "grpo"):
        directory = RUN / name / f"seed_{seed}" / "best"
        metrics_path = RUN / f"test_{name}_{seed}.json"
        if metrics_path.exists():
            cached = json.loads(metrics_path.read_text())
            if cached["frozen"] != locked:
                raise ValueError("Test cache belongs to a different freeze")
            scores = cached["scores"]
        else:
            tok = AutoTokenizer.from_pretrained(directory, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                directory, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
            ).to("cuda")
            evaluator = Evaluator(folder, "test", tok, codebook, "cuda")
            if evaluator.targets.tolist() != targets:
                raise ValueError("Test order differs between codebooks")
            scores = evaluator.evaluate(model, cfg, RUN / f"test_{name}_ranks.npy")
            write_json(metrics_path, {"frozen": locked, "scores": scores})
            del evaluator, model
            torch.cuda.empty_cache()
        add(f"RQ + {name.upper()}", locked["variant"], scores)
    write_history(RESULTS / "final_comparison.csv", rows)
    write_json(RESULTS / "frozen_design.json", locked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("ablation", "final"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with FileLock(str(RUN / f".{args.command}.lock"), timeout=0):
        if args.command == "ablation":
            ablation()
        else:
            final(args.seed)
