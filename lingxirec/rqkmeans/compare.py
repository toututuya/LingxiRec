"""Validation-only codebook ablations and the frozen, single-pass 4,533-request test comparison."""

import argparse
import json
from collections import Counter, defaultdict

import numpy as np
import torch
from filelock import FileLock
from transformers import AutoModelForCausalLM, AutoTokenizer

from lingxirec.checkpoints import MODEL, WEIGHTS, model_identity
from lingxirec.data.catalog import load_catalog, read_split, split_path, train_counts
from lingxirec.data.prepare import NAME
from lingxirec.evaluation.ranking import tally
from lingxirec.io import digest, write_json
from lingxirec.paths import DATA, ROOT
from lingxirec.rqkmeans.beam import Evaluator
from lingxirec.rqkmeans.dataset import mapping, prepare
from lingxirec.rqkmeans.metrics import assess, assess_sid_ranks
from lingxirec.rqkmeans.quantize import ART, CONFIG, RESULTS, RUN
from lingxirec.rqkmeans.sft import write_history
from vendor.minionerec.data import EvalSidDataset

LEGACY = {
    "author": ("MiniOneRec public", "industrial-test", MODEL),
    "previous_sft": (
        "LingxiRec previous SFT",
        "industrial-sid-sft-test",
        ROOT / "runs/industrial-sid-sft/best",
    ),
}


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
    for key, (_, archive, directory) in LEGACY.items():
        identity = model_identity(directory)["model_revision"]
        expected = json.loads((ROOT / "results" / f"{archive}.json").read_text())["model_revision"]
        if identity != expected:
            raise ValueError("Legacy checkpoint differs from the pinned baseline")
        selected[key] = {
            "model_revision": identity,
            "model_sha256": WEIGHTS if key == "author" else identity.split("-")[-1],
        }
    frozen = {
        "seed": seed,
        "variant": design["downstream_variant"],
        "mapping": design["downstream_mapping_sha256"],
        "model_selection": data["selected_stage"],
        "models": selected,
        "decode": cfg["sft"]["beams"],
        "decoder": "shared full-vocabulary constrained beam, BF16 SDPA, length penalty zero, newline/EOS scored",
        "config_sha256": digest(CONFIG),
        "representative": "highest training target count, then smallest numeric product ID",
    }
    path = RUN / "frozen.json"
    if path.exists() and json.loads(path.read_text()) != frozen:
        raise ValueError("A different official test design was already frozen")
    write_json(path, frozen)
    return frozen


def common_decode(key, directory, folder, codebook, targets, locked):
    seed = locked["seed"]
    summary = RUN / f"test_{key}_{seed}.json"
    output = RUN / f"test_{key}_{seed}_ranks.npy"
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    request_data = None
    if key in LEGACY:
        original = EvalSidDataset(
            str(split_path("test")),
            tokenizer,
            test=True,
            max_len=512,
            category="industrial and scientific items",
        )
        request_data = (
            [original[i]["input_ids"] for i in range(len(original))],
            original.data["item_id"].to_numpy(dtype=np.int64),
        )
    evaluator = Evaluator(folder, "test", tokenizer, codebook, "cuda", request_data=request_data)
    if evaluator.targets.tolist() != targets:
        raise ValueError("Test requests differ between catalog representations")
    if summary.exists():
        cached = json.loads(summary.read_text())
        if cached["frozen"] != locked or digest(output) != cached["ranks_sha256"]:
            raise ValueError("Cached predictions differ from the frozen design")
        scores = cached["scores"]
    else:
        print("Decoding", key, "on", len(targets), "requests", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda")
        scores = evaluator.evaluate(model, json.loads(CONFIG.read_text())["sft"], output)
        write_json(summary, {"frozen": locked, "scores": scores, "ranks_sha256": digest(output)})
        del model
        torch.cuda.empty_cache()
    leaves = ["".join(tokenizer.convert_ids_to_tokens(list(s))) for s in evaluator.trie.leaves]
    return scores, output, leaves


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
    old_tokens = {
        int(i): v for i, v in json.loads((DATA / "index" / f"{NAME}.index.json").read_text()).items()
    }
    if {i: "".join(tokens) for i, tokens in old_tokens.items()} != catalog:
        raise ValueError("The old model and evaluation catalog differ")
    parity = []
    for key, (name, directory, checkpoint) in LEGACY.items():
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
        common, ranks_path, leaves = common_decode(key, checkpoint, folder, old_tokens, targets, locked)
        ranks = np.load(ranks_path, allow_pickle=False)
        overlap = exact10 = exact50 = 0
        for legacy, indices in zip(preds, ranks, strict=True):
            reference = [s.strip().strip('"') for s in legacy["predict"]]
            current = [leaves[int(i)] for i in indices]
            overlap += len(set(reference[:10]) & set(current[:10]))
            exact10 += reference[:10] == current[:10]
            exact50 += reference == current
        parity.append(
            {
                "model": name,
                "requests": len(targets),
                "legacy_product_hits10": scores["product_hits10"],
                "common_product_hits10": common["product_hits10"],
                "legacy_product_ndcg10": scores["product_ndcg10"],
                "common_product_ndcg10": common["product_ndcg10"],
                "mean_top10_overlap": overlap / (10 * len(targets)),
                "identical_ordered_top10": exact10,
                "identical_ordered_top50": exact50,
            }
        )
        add(name, "author", common)
    write_history(RESULTS / "decoder_comparison.csv", parity)
    codebook, _ = mapping()
    for name in ("sft", "grpo"):
        scores, _, _ = common_decode(
            name, RUN / name / f"seed_{seed}" / "best", folder, codebook, targets, locked
        )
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
