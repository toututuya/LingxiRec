"""Compare fixed Industrial test predictions with a paired bootstrap over users."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from lingxirec.checkpoints import MODEL, model_identity
from lingxirec.data.catalog import info_path, load_catalog, read_split, split_path, train_counts
from lingxirec.evaluation.ranking import tally
from lingxirec.io import digest
from lingxirec.paths import ROOT

RUNS = ROOT / "runs"
MODELS = {"published": "industrial-test", "sft": "industrial-sft-test", "grpo": "industrial-grpo-test"}
REPLICATES = 2000
SEED = 42


def paired_statistics(previous, current, users, replicates=REPLICATES, seed=SEED):
    previous, current = np.asarray(previous), np.asarray(current)
    hit_before = (previous > 0) & (previous <= 10)
    hit_after = (current > 0) & (current <= 10)
    gain = hit_after.astype(float) - hit_before
    discount = hit_after / np.log2(1 + np.maximum(1, current)) - hit_before / np.log2(
        1 + np.maximum(1, previous)
    )
    _, cluster = np.unique(users, return_inverse=True)
    counts = np.bincount(cluster)
    sums = np.column_stack([np.bincount(cluster, weights=delta) for delta in (gain, discount)])
    rng = np.random.default_rng(seed)
    sampled = []
    for start in range(0, replicates, 100):
        picks = rng.integers(len(counts), size=(min(100, replicates - start), len(counts)))
        sampled.append(sums[picks].sum(1) / counts[picks].sum(1)[:, None])
    bounds = np.quantile(np.concatenate(sampled), [0.025, 0.975], axis=0)
    result = {
        "gained_hits": int((hit_after & ~hit_before).sum()),
        "lost_hits": int((hit_before & ~hit_after).sum()),
        "shared_hits": int((hit_after & hit_before).sum()),
    }
    for i, (key, delta) in enumerate((("hr_at_10", gain), ("ndcg_at_10", discount))):
        result[key] = {"delta": float(delta.mean()), "user_cluster_ci95": bounds[:, i].tolist()}
    return result


def audit_checkpoints(models, catalog):
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer

    sft, grpo = (RUNS / f"industrial-{name}" / "best" for name in ("sft", "grpo"))
    sids = sorted(set(catalog.values()))
    reference_tokens = None
    for label, folder in (("published", MODEL), ("sft", sft), ("grpo", grpo)):
        if model_identity(folder)["model_revision"] != models[label]["model_revision"]:
            raise ValueError(f"Checkpoint and scored predictions differ for {label}")
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        tokens = tokenizer(sids, add_special_tokens=False)["input_ids"]
        if any(len(row) != 3 for row in tokens) or (
            reference_tokens is not None and tokens != reference_tokens
        ):
            raise ValueError(f"Catalog token IDs differ for {label}")
        reference_tokens = tokens
    marker = json.loads((grpo / "lingxi_training.json").read_text())
    if models["sft"]["model_revision"] != "lingxirec-sft-" + marker["parent_sft_sha256"]:
        raise ValueError("GRPO parent differs from the scored SFT checkpoint")
    different = {}
    with (
        safe_open(sft / "model.safetensors", framework="pt", device="cpu") as a,
        safe_open(grpo / "model.safetensors", framework="pt", device="cpu") as b,
    ):
        keys = sorted(a.keys())
        if keys != sorted(b.keys()):
            raise ValueError("Checkpoint parameter names differ")
        for key in keys:
            left, right = a.get_tensor(key), b.get_tensor(key)
            if left.shape != right.shape or left.dtype != right.dtype:
                raise ValueError(f"Shape or dtype differs for {key}")
            if not torch.equal(left, right):
                different[key] = int((left != right).sum())
    last = json.loads((grpo / "config.json").read_text())["num_hidden_layers"] - 1
    if different != {f"model.layers.{last}.mlp.down_proj.weight": marker["probe"]["changed"]}:
        raise ValueError("Weight changes differ from the trained final projection")
    return {
        "stored_parameter_tensors": len(keys),
        "identical_parameter_tensors": len(keys) - len(different),
        "changed_elements_by_tensor": different,
        "catalog_sids_with_identical_tokens": len(sids),
        "distinct_catalog_token_ids": len({t for row in reference_tokens for t in row}),
    }


def compare(verify_checkpoints=False):
    catalog = load_catalog()
    rows = read_split("test", catalog)
    frequency, transitions = train_counts(read_split("train", catalog))
    users = [r["user_id"] for r in rows]
    positions, models = {}, {}
    hashes = {key: digest(split_path(key)) for key in ("train", "valid", "test")}
    for label, name in MODELS.items():
        folder = RUNS / name
        summary = json.loads((folder / "metrics.json").read_text())
        path = folder / "predictions.json"
        if (
            summary["split_sha256"] != hashes
            or summary["predictions_sha256"] != digest(path)
            or summary["catalog_sha256"] != digest(info_path())
            or summary["beams"] != 50
            or summary["split"] != "test"
        ):
            raise ValueError(f"Experiment identity mismatch for {label}")
        actual = tally(
            rows, json.loads(path.read_text()), catalog, frequency, transitions, 50, include_positions=True
        )
        positions[label] = actual.pop("positions")
        if any(summary[key] != value for key, value in actual.items()):
            raise ValueError(f"Saved and regenerated aggregates disagree for {label}")
        models[label] = {key: summary[key] for key in ("model_revision", "predictions_sha256")}
    comparisons = {}
    for prior, following in (("published", "sft"), ("sft", "grpo"), ("published", "grpo")):
        comparisons[f"{following}_minus_{prior}"] = {
            key: paired_statistics(positions[prior][key], positions[following][key], users)
            for key in ("author_sid", "actual_item")
        }
    result = {
        "split": "test",
        "split_sha256": hashes["test"],
        "requests": len(rows),
        "users": len(set(users)),
        "bootstrap_replicates": REPLICATES,
        "bootstrap_seed": SEED,
        "models": models,
        "comparisons": comparisons,
    }
    if verify_checkpoints:
        result["checkpoint_audit"] = audit_checkpoints(models, catalog)
    path = RUNS / "industrial-training-comparison.json"
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    Path(stream.name).replace(path)
    print(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-checkpoints",
        action="store_true",
        help="Verify parameter deltas and the shared SID vocabulary",
    )
    compare(parser.parse_args(argv).verify_checkpoints)


if __name__ == "__main__":
    main()
