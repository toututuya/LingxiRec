"""Compare fixed Industrial test predictions with a paired bootstrap over users."""

import json

import numpy as np
from industrial import ROOT, digest, info_path, load_catalog, read_split, split_path, tally, train_counts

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


def compare():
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
    path = RUNS / "industrial-training-comparison.json"
    path.with_suffix(".new").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    path.with_suffix(".new").replace(path)
    print(path)


if __name__ == "__main__":
    compare()
