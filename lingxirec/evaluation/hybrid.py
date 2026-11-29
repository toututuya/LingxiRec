"""Fit train-only SID neighborhoods, freeze fusion on validation, then score the held-out requests."""

import argparse
import ast
import json
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from filelock import FileLock

from lingxirec.checkpoints import REVISION
from lingxirec.data.catalog import info_path, load_catalog, read_split, split_path, train_counts
from lingxirec.data.prepare import FILES
from lingxirec.evaluation.comparison import paired_statistics
from lingxirec.evaluation.ranking import metrics, tally, verify_upstream
from lingxirec.io import digest, write_json
from lingxirec.models.neighborhood import PurchaseNeighborhood, fuse, weight_grid
from lingxirec.paths import DATA, ROOT

RUNS = ROOT / "runs"
OUT = RUNS / "industrial-hybrid"
CFG = ROOT / "configs/industrial_hybrid.json"
PARENT_CFG = ROOT / "configs/industrial_sid_sft.json"
SOURCES = ["generator", "transition", "ease"]


def snapshot_inputs():
    paths = [split_path("train"), info_path(), DATA / "index/Industrial_and_Scientific.index.json"]
    hashes = {p.relative_to(DATA).as_posix(): digest(p) for p in paths}
    if any(FILES[k] != h for k, h in hashes.items()):
        raise ValueError("Train or catalog differs from the pinned release")
    return hashes


def fit(cfg, out):
    sources = snapshot_inputs()
    path = out / "neighborhood.npz"
    marker = out / "fit.json"
    if marker.is_file():
        old = json.loads(marker.read_text())
        if old["config"] == cfg and old["sources"] == sources and digest(path) == old["weights_sha256"]:
            return
        raise ValueError("Incompatible fitted neighborhood")
    start = time.monotonic()
    catalog = load_catalog()
    rows = read_split("train", catalog)
    mem = PurchaseNeighborhood.fit(rows, catalog.values(), cfg)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        staged = Path(temp) / path.name
        np.savez(
            staged,
            sids=np.array(mem.sids),
            popularity=mem.popularity,
            transitions=mem.transitions,
            ease=mem.ease,
        )
        staged.replace(path)
    summary = {
        "config": cfg,
        "sources": sources,
        "train_requests": len(rows),
        "train_users": len({r["user_id"] for r in rows}),
        "catalog_sids": len(mem.sids),
        "weights_sha256": digest(path),
        "size_bytes": path.stat().st_size,
        "fit_elapsed_s": time.monotonic() - start,
    }
    write_json(marker, summary)
    print(json.dumps(summary), flush=True)


def load_memory(cfg, out):
    marker = json.loads((out / "fit.json").read_text())
    path = out / "neighborhood.npz"
    if (
        marker["config"] != cfg
        or marker["sources"] != snapshot_inputs()
        or digest(path) != marker["weights_sha256"]
    ):
        raise ValueError("Fitted model differs from the declared train-only snapshot")
    with np.load(path, allow_pickle=False) as data:
        mem = PurchaseNeighborhood(
            data["sids"].tolist(), data["popularity"], data["transitions"], data["ease"], cfg["history_decay"]
        )
    return mem, marker


def checked_predictions(folder, revision, split, rows, catalog, counts, k):
    meta = json.loads((folder / "metrics.json").read_text())
    path = folder / "predictions.json"
    if (
        meta["split"] != split
        or meta["split_sha256"][split] != digest(split_path(split))
        or meta["split_sha256"]["train"] != digest(split_path("train"))
        or meta["catalog_sha256"] != digest(info_path())
        or meta["predictions_sha256"] != digest(path)
        or meta["model_revision"] != revision
        or meta["beams"] != k
    ):
        raise ValueError(f"Different requests, source weights or decoding in {folder}")
    records = json.loads(path.read_text())
    result = tally(rows, records, catalog, *counts, k, include_positions=True)
    positions = result.pop("positions")
    if (
        result["invalid_slots"]
        or result["duplicate_slots"]
        or any(meta[key] != v for key, v in result.items())
    ):
        raise ValueError(f"Prediction or scoring audit failed for {folder}")
    return meta, records, positions


def target_arrays(rows, catalog, frequency, memory):
    members = defaultdict(list)
    for item, sid in catalog.items():
        members[sid].append(item)
    representative = {
        sid: min(items, key=lambda item: (-frequency[item], item)) for sid, items in members.items()
    }
    targets = np.array([memory.indices[r["item_sid"]] for r in rows], dtype=np.int32)
    matches = np.array([int(r["item_id"]) == representative[r["item_sid"]] for r in rows])
    return targets, matches


def ranks_to_positions(ranking, targets, matches):
    found = ranking == targets[:, None]
    sid = np.where(found.any(axis=1), found.argmax(axis=1) + 1, 0)
    return {"author_sid": sid.tolist(), "actual_item": (sid * matches).tolist()}


def generator_revision():
    trained = json.loads((RUNS / "industrial-sid-sft/summary.json").read_text())
    expected = json.loads(PARENT_CFG.read_text())
    if (
        trained["smoke"]
        or trained["training_stage"] != "sid_sft"
        or trained["parent_sft_sha256"] != expected["parent_sft_sha256"]
        or trained["config"] != expected
    ):
        raise ValueError("Expected the formal independent SID continuation")
    return "lingxirec-sid_sft-" + trained["checkpoint_sha256"], trained["parent_sft_sha256"]


def visible_item_mask(rows):
    return np.array(
        [
            int(row["item_id"]) in {int(item) for item in ast.literal_eval(row["history_item_id"])}
            for row in rows
        ],
        dtype=bool,
    )


def history_results(rows, positions):
    seen = visible_item_mask(rows)
    result = {}
    for group, mask in (("item_in_visible_history", seen), ("item_outside_visible_history", ~seen)):
        count = int(mask.sum())
        result[group] = {
            "requests": count,
            "actual_item_at_10": {
                label: metrics(np.asarray(ranks["actual_item"])[mask].tolist(), [10])["10"]
                for label, ranks in positions.items()
            }
            if count
            else {},
        }
    return result


def validate_behavior(cfg, out):
    memory, fitted = load_memory(cfg, out)
    catalog = load_catalog()
    counts = train_counts(read_split("train", catalog))
    path = split_path("valid")
    valid_hash = digest(path)
    if valid_hash != FILES[path.relative_to(DATA).as_posix()]:
        raise ValueError("Validation requests differ from the pinned split")
    rows = read_split("valid", catalog)
    seen = visible_item_mask(rows)
    groups = {
        "all": np.arange(len(rows)),
        "item_in_visible_history": np.flatnonzero(seen),
        "item_outside_visible_history": np.flatnonzero(~seen),
    }
    summaries = {
        name: {"requests": len(ids), "actual_item_at_10": {}, "author_sid_at_10": {}}
        for name, ids in groups.items()
    }
    k = cfg["catalog_candidates_per_source"]
    rankings = memory.rank_rows((row["history_sids"] for row in rows), k)
    for source, ranked in zip(("transition", "ease"), rankings, strict=True):
        records = [
            {
                "input": (
                    "Can you predict the next possible item the user may expect, "
                    "given the following chronological interaction history: " + ", ".join(row["history_sids"])
                ),
                "output": row["item_sid"],
                "predict": [memory.sids[sid] for sid in ranking],
            }
            for row, ranking in zip(rows, ranked, strict=True)
        ]
        for group, ids in groups.items():
            if not len(ids):
                continue
            audit = tally([rows[i] for i in ids], [records[i] for i in ids], catalog, *counts, k)
            if audit["invalid_slots"] or audit["duplicate_slots"]:
                raise ValueError(f"Invalid validation ranking for {source}")
            summary = summaries[group]
            summary["actual_item_at_10"][source] = audit["actual_item"]["10"]
            summary["author_sid_at_10"][source] = audit["author_sid"]["10"]
            for baseline in ("train_last_item_transition", "train_popularity_item"):
                summary["actual_item_at_10"][baseline] = audit[baseline]["10"]
    result = {
        "split": "valid",
        "validation_sha256": valid_hash,
        "training_sources": fitted["sources"],
        "fit_sha256": fitted["weights_sha256"],
        "config": cfg,
        "groups": summaries,
    }
    write_json(out / "behavior-valid.json", result)
    print(json.dumps(summaries["all"]), flush=True)


def choose(grid):
    def key(row):
        g, t, _ = row["weights"]
        return row["actual_item"]["ndcg"], row["actual_item"]["hr"], g, t

    groups = {
        "generator": [r for r in grid if not any(r["weights"][1:])],
        "behavior": [r for r in grid if not r["weights"][0]],
        "hybrid": [r for r in grid if r["weights"][0] and any(r["weights"][1:])],
        "overall": grid,
    }
    return {name: max(options, key=key)["weights"] for name, options in groups.items()}


def select_or_test(split, cfg, out):
    selection_file = out / "selection.json"
    memory, fit_meta = load_memory(cfg, out)
    revision, parent = generator_revision()
    fixed = {
        "config": cfg,
        "fit_sha256": fit_meta["weights_sha256"],
        "model_revision": revision,
        "weight_order": SOURCES,
        "validation_sha256": digest(split_path("valid")),
    }
    if split == "test":
        selection = json.loads(selection_file.read_text())
        if any(selection[key] != v for key, v in fixed.items()) or selection["selected"] != choose(
            selection["grid"]
        ):
            raise ValueError("A matching frozen validation selection is required")
        val = json.loads((RUNS / "industrial-sid-sft-valid/metrics.json").read_text())
        if (
            selection["validation_predictions_sha256"] != val["predictions_sha256"]
            or val["model_revision"] != revision
        ):
            raise ValueError("Frozen selection is bound to a different validation decode")
    catalog = load_catalog()
    counts = train_counts(read_split("train", catalog))
    rows = read_split(split, catalog)
    k = cfg["catalog_candidates_per_source"]
    native, records, pure_positions = checked_predictions(
        RUNS / f"industrial-sid-sft-{split}", revision, split, rows, catalog, counts, k
    )
    if split == "valid" and set(native["split_sha256"]) != {"train", "valid"}:
        raise ValueError("Use --isolate-validation for the native validation decode")
    native_ranks = np.array(
        [[memory.indices[s.strip().strip('"')] for s in row["predict"]] for row in records], dtype=np.int32
    )
    rankings = (native_ranks, *memory.rank_rows((r["history_sids"] for r in rows), k))
    targets, matches = target_arrays(rows, catalog, counts[0], memory)
    if ranks_to_positions(native_ranks, targets, matches) != pure_positions:
        raise ValueError("Numeric and native rank scoring differ")

    def fused(weights):
        return fuse(rankings, weights, memory.popularity, cfg["rrf_offset"], k)

    if split == "valid":
        grid = []
        for weights in weight_grid(cfg["weight_grid_denominator"]):
            positions = ranks_to_positions(fused(weights), targets, matches)
            grid.append(
                {
                    "weights": list(weights),
                    **{key: metrics(values, [10])["10"] for key, values in positions.items()},
                }
            )
        result = {
            **fixed,
            "validation_predictions_sha256": native["predictions_sha256"],
            "validation_requests": len(rows),
            "grid": grid,
            "selected": choose(grid),
        }
        if selection_file.is_file() and result != json.loads(selection_file.read_text()):
            raise ValueError("A different selection already exists")
        write_json(selection_file, result)
        print("Frozen validation weights", result["selected"], flush=True)
        return

    positions = {"generator": pure_positions}
    models = {"generator": native}
    for label, folder, ref in (
        ("published", "industrial-test", REVISION),
        ("previous_sft", "industrial-sft-test", "lingxirec-sft-" + parent),
    ):
        models[label], _, positions[label] = checked_predictions(
            RUNS / folder, ref, split, rows, catalog, counts, k
        )
    for label in ("behavior", "hybrid"):
        weights = selection["selected"][label]
        ranked = fused(weights)
        predictions = [
            {"input": record["input"], "output": record["output"], "predict": [memory.sids[i] for i in order]}
            for record, order in zip(records, ranked, strict=True)
        ]
        path = out / f"{label}-test-predictions.json"
        write_json(path, predictions)
        result = tally(rows, predictions, catalog, *counts, k, include_positions=True)
        positions[label] = result.pop("positions")
        if (
            result["invalid_slots"]
            or result["duplicate_slots"]
            or positions[label] != ranks_to_positions(ranked, targets, matches)
        ):
            raise ValueError("Fused ranking failed the catalog or ID audit")
        result["upstream_calc"] = verify_upstream(path, result)
        result["predictions_sha256"] = digest(path)
        result["weights"] = weights
        models[label] = result
    comparisons = {}
    users = [r["user_id"] for r in rows]
    for new, old in (
        ("hybrid", "published"),
        ("hybrid", "previous_sft"),
        ("hybrid", "generator"),
        ("hybrid", "behavior"),
        ("generator", "previous_sft"),
        ("generator", "published"),
        ("behavior", "published"),
    ):
        comparisons[f"{new}_minus_{old}"] = {
            key: paired_statistics(
                positions[old][key],
                positions[new][key],
                users,
                replicates=cfg["bootstrap_replicates"],
                seed=cfg["seed"],
            )
            for key in ("author_sid", "actual_item")
        }
    results = {}
    for label, model in models.items():
        keys = [
            "author_sid",
            "actual_item",
            "upstream_calc",
            "predictions_sha256",
            "invalid_slots",
            "duplicate_slots",
        ]
        results[label] = {key: model[key] for key in keys}
        if "model_revision" in model:
            results[label]["model_revision"] = model["model_revision"]
        else:
            results[label]["weights"] = model["weights"]
    result = {
        **fixed,
        "selection_sha256": digest(selection_file),
        "selected": selection["selected"],
        "validation_winner": next(
            label
            for label in ("generator", "behavior", "hybrid")
            if selection["selected"][label] == selection["selected"]["overall"]
        ),
        "test_requests": len(rows),
        "test_users": len(set(users)),
        "test_sha256": digest(split_path("test")),
        "catalog_sha256": digest(info_path()),
        "models": results,
        "paired_comparisons": comparisons,
        "history_slices": history_results(rows, positions),
    }
    write_json(out / "test-summary.json", result)
    print(json.dumps({k: v["actual_item"]["10"] for k, v in results.items()}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "validate-behavior", "select", "test"))
    parser.add_argument("--config", type=Path, default=CFG)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    args.out.mkdir(exist_ok=True, parents=True)
    cfg = json.loads(args.config.read_text())
    with FileLock(str(args.out / ".hybrid.lock"), timeout=0):
        if args.command == "fit":
            fit(cfg, args.out)
        elif args.command == "validate-behavior":
            validate_behavior(cfg, args.out)
        else:
            select_or_test("valid" if args.command == "select" else "test", cfg, args.out)


if __name__ == "__main__":
    main()
