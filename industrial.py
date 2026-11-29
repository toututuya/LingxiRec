"""Reproduce the Industrial checkpoint on one GPU and audit real item IDs on Amazon Reviews 2018."""

import argparse
import ast
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from filelock import FileLock

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/Amazon"
NAME = "Industrial_and_Scientific_5_2016-10-2018-11"
UPSTREAM = "0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1"
REVISION = "365a03fc6601ed36abd69cc9a0a59025a3d31cdc"
WEIGHTS = "57531f3d80db89634368829980fbf077938e55a2c5c3f028d943e31e0bf86b55"
ASSETS = ROOT / "runs/assets"
MODEL = ASSETS / "Industrial_ckpt"
FILES = (
    "model.safetensors",
    "config.json",
    "generation_config.json",
    "added_tokens.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "merges.txt",
    "vocab.json",
)
CUTOFFS = (1, 3, 5, 10, 20, 50)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, obj):
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf8", newline="\n", delete=False
    ) as handle:
        json.dump(obj, handle, indent=2, allow_nan=False)
        handle.write("\n")
    Path(handle.name).replace(path)


def verify_model(folder, expected_sha=WEIGHTS):
    missing = [name for name in FILES if not (folder / name).is_file()]
    if missing:
        raise ValueError(f"Incomplete model in {folder}. Missing files: {missing}")
    if digest(folder / "model.safetensors") != expected_sha:
        raise ValueError(f"Checkpoint SHA-256 mismatch in {folder}")


def model_identity(folder):
    marker = folder / "lingxi_training.json"
    if not marker.is_file():
        verify_model(folder)
        return {"model_revision": REVISION}
    trained = json.loads(marker.read_text())
    weight_sha = trained["checkpoint_sha256"]
    verify_model(folder, weight_sha)
    stage = trained.get("training_stage", "sft")
    if stage not in {"sft", "grpo", "sid_sft"}:
        raise ValueError(f"Unknown training stage {stage}")
    return {
        "model_revision": f"lingxirec-{stage}-{weight_sha}",
        **({"parent_sft_sha256": trained["parent_sft_sha256"]} if stage in {"grpo", "sid_sft"} else {}),
        "base_model": trained["base_id"],
        "base_revision": trained["base_revision"],
        "training_selected_step": trained["selected_step"],
        "training_smoke": trained["smoke"],
    }


def fetch():
    from huggingface_hub import snapshot_download

    snapshot_download(
        "kkknight/MiniOneRec",
        revision=REVISION,
        local_dir=ASSETS,
        allow_patterns=["Industrial_ckpt/" + name for name in FILES],
        max_workers=4,
    )
    verify_model(MODEL)
    print(MODEL)


def split_path(split):
    return DATA / split / (NAME + ".csv")


def info_path():
    return DATA / "info" / (NAME + ".txt")


def load_catalog():
    index = DATA / "index/Industrial_and_Scientific.index.json"
    item_to_sid = {
        int(k): "".join(tokens) for k, tokens in json.loads(index.read_text(encoding="utf8")).items()
    }
    published = {}
    for line in info_path().read_text(encoding="utf8").splitlines():
        fields = line.split("\t")
        item_id = int(fields[-1])
        if item_id in published:
            raise ValueError(f"Duplicate published item ID {item_id}")
        published[item_id] = fields[0].strip()
    if published != item_to_sid:
        raise ValueError("The published item index and constrained-decoding catalog differ")
    return item_to_sid


def read_split(split, catalog):
    with split_path(split).open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for i, row in enumerate(rows):
        history_ids = [int(x) for x in ast.literal_eval(row["history_item_id"])]
        history_sids = ast.literal_eval(row["history_item_sid"])
        if (
            catalog[int(row["item_id"])] != row["item_sid"]
            or [catalog[x] for x in history_ids] != history_sids
        ):
            raise ValueError(f"Item-to-SID mismatch in {split} row {i}")
        row["history_sids"] = history_sids
        row["previous_item"] = history_ids[-1] if history_ids else None
    return rows


def metrics(positions, cutoffs):
    result = {}
    for k in cutoffs:
        hits = [pos for pos in positions if 1 <= pos <= k]
        result[str(k)] = {
            "hits": len(hits),
            "hr": len(hits) / len(positions),
            "ndcg": sum(1 / math.log2(pos + 1) for pos in hits) / len(positions),
        }
    return result


def train_counts(rows):
    frequency = Counter()
    transitions = defaultdict(Counter)
    for row in rows:
        item = int(row["item_id"])
        frequency[item] += 1
        if row["previous_item"] is not None:
            transitions[row["previous_item"]][item] += 1
    return frequency, transitions


def tally(rows, predictions, catalog, train_frequency, transitions, beams, *, include_positions=False):
    if not rows or len(rows) != len(predictions):
        raise ValueError("Incomplete predictions or mismatched split")
    members = defaultdict(list)
    for item, sid in catalog.items():
        members[sid].append(item)

    def by_frequency(item):
        return -train_frequency[item], item

    representative = {sid: min(items, key=by_frequency) for sid, items in members.items()}
    popular = sorted(catalog, key=by_frequency)[:beams]
    pop_rank = {item: i for i, item in enumerate(popular, 1)}
    transition_ranks = {}
    sid_positions, item_positions, pop_positions, transition_positions = [], [], [], []
    invalid = duplicates = collision_targets = collision_losses = 0
    for i, (row, record) in enumerate(zip(rows, predictions, strict=True)):
        sid = row["item_sid"]
        target = int(row["item_id"])
        expected_history = ", ".join(row["history_sids"])
        prefix, sep, history = record["input"].rpartition("chronological interaction history: ")
        if not prefix or not sep or history != expected_history or record["output"].strip() != sid:
            raise ValueError(f"Predictions and source requests differ at row {i}")
        ranking = [value.strip().strip('"') for value in record["predict"]]
        if len(ranking) != beams:
            raise ValueError(f"Expected {beams} beams at row {i}, got {len(ranking)}")
        invalid += sum(key not in members for key in ranking)
        duplicates += beams - len(set(ranking))
        pos = ranking.index(sid) + 1 if sid in ranking else 0
        exact = pos if representative[sid] == target else 0
        sid_positions.append(pos)
        item_positions.append(exact)
        pop_positions.append(pop_rank.get(target, 0))
        previous = row["previous_item"]
        if previous not in transition_ranks:
            following = transitions.get(previous, {})
            ordered = sorted(following, key=lambda item: (-following[item], *by_frequency(item)))
            ordered.extend(item for item in popular if item not in following)
            transition_ranks[previous] = {item: j for j, item in enumerate(ordered[:beams], 1)}
        transition_positions.append(transition_ranks[previous].get(target, 0))
        collision_targets += len(members[sid]) > 1
        collision_losses += bool(pos and not exact)
    cutoffs = [k for k in CUTOFFS if k <= beams]
    return {
        "requests": len(rows),
        "users": len({r["user_id"] for r in rows}),
        "catalog_items": len(catalog),
        "distinct_sids": len(members),
        "collision_groups": sum(len(items) > 1 for items in members.values()),
        "items_in_collision_groups": sum(len(items) for items in members.values() if len(items) > 1),
        "targets_in_collision_groups": collision_targets,
        "beams": beams,
        "predicted_slots": len(rows) * beams,
        "invalid_slots": invalid,
        "duplicate_slots": duplicates,
        "sid_hits_lost_to_item_resolution_at_beam_width": collision_losses,
        "author_sid": metrics(sid_positions, cutoffs),
        "actual_item": metrics(item_positions, cutoffs),
        "train_popularity_item": metrics(pop_positions, cutoffs),
        "train_last_item_transition": metrics(transition_positions, cutoffs),
        **(
            {"positions": {"author_sid": sid_positions, "actual_item": item_positions}}
            if include_positions
            else {}
        ),
    }


def score(split, predictions_path, beams, identity=None, *, isolate_validation=False):
    if isolate_validation and split != "valid":
        raise ValueError("Validation isolation requires the valid split")
    catalog = load_catalog()
    names = ("train", "valid") if isolate_validation else ("train", "valid", "test")
    splits = {name: read_split(name, catalog) for name in names}
    counts, transitions = train_counts(splits["train"])
    predictions = json.loads(predictions_path.read_text(encoding="utf8"))
    result = tally(splits[split], predictions, catalog, counts, transitions, beams)
    return {
        "split": split,
        "source_commit": UPSTREAM,
        **({"model_revision": REVISION} if identity is None else identity),
        "split_rows": {name: len(rows) for name, rows in splits.items()},
        "split_sha256": {name: digest(split_path(name)) for name in splits},
        "catalog_sha256": digest(info_path()),
        "predictions_sha256": digest(predictions_path),
        **result,
    }


def verify_upstream(predictions_path, result):
    command = [
        sys.executable,
        str(ROOT / "calc.py"),
        "--path",
        str(predictions_path),
        "--item_path",
        str(info_path()),
    ]
    output = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout
    checked = {}
    for metric, pattern in (("ndcg", r"NDCG:\s*\[([^\]]+)\]"), ("hr", r"HR\s+\[([^\]]+)\]")):
        match = re.search(pattern, output)
        if not match:
            raise ValueError(f"Could not read {metric} from the upstream scorer")
        reference = [float(x) for x in match[1].split()]
        actual = [s[metric] for s in result["author_sid"].values()]
        if len(reference) != len(actual) or any(
            not math.isclose(a, b, rel_tol=0, abs_tol=5.1e-8) for a, b in zip(reference, actual)
        ):
            raise ValueError(f"Upstream and item-audit SID metrics disagree for {metric}")
        checked[metric] = reference
    checked["cc"] = int(output.strip().splitlines()[-1])
    checked["cutoffs"] = [int(k) for k in result["author_sid"]]
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="Download and verify the published Industrial checkpoint")
    for command in ("run", "score"):
        p = commands.add_parser(command)
        p.add_argument("--split", choices=("valid", "test"), default="test")
        p.add_argument("--out", type=Path, help="Directory for predictions.json and metrics.json")
        p.add_argument("--beams", type=int, default=50, choices=CUTOFFS)
        p.add_argument("--verify-upstream", action="store_true", help="Cross-check SID metrics with calc.py")
        p.add_argument(
            "--isolate-validation", action="store_true", help="Read only train and valid during selection"
        )
        if command == "run":
            p.add_argument("--batch-size", type=int, default=8)
            p.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch()
        return
    identity = model_identity(args.model) if args.command == "run" else None
    prefix = "industrial"
    if identity and identity["model_revision"] != REVISION:
        prefix += "-" + identity["model_revision"].split("-")[1].replace("_", "-")
    out = args.out or ROOT / "runs" / f"{prefix}-{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    preds = out / "predictions.json"
    provenance = out / "predictions-model.json"
    with FileLock(str(out / ".industrial.lock"), timeout=0), tempfile.TemporaryDirectory(dir=out) as scratch:
        staged = Path(scratch) / preds.name
        if args.command == "run":
            from evaluate import main as generate

            generate(
                base_model=str(args.model),
                info_file=str(info_path()),
                category="Industrial_and_Scientific",
                test_data_path=str(split_path(args.split)),
                result_json_data=str(staged),
                batch_size=args.batch_size,
                num_beams=args.beams,
                max_new_tokens=256,
                length_penalty=0.0,
            )
        source = staged if args.command == "run" else preds
        stored = None
        if args.command == "score" and provenance.is_file():
            stored = json.loads(provenance.read_text())
            identity = stored["model"]
        result = score(args.split, source, args.beams, identity, isolate_validation=args.isolate_validation)
        if stored and result["predictions_sha256"] != stored["predictions_sha256"]:
            raise ValueError("Saved predictions do not match their model attribution")
        if args.verify_upstream:
            result["upstream_calc"] = verify_upstream(source, result)
        summary = Path(scratch) / "metrics.json"
        summary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
        if args.command == "run":
            origin = Path(scratch) / provenance.name
            origin.write_text(
                json.dumps({"model": identity, "predictions_sha256": result["predictions_sha256"]}, indent=2)
                + "\n",
                encoding="utf8",
            )
            staged.replace(preds)
            origin.replace(provenance)
        summary.replace(out / "metrics.json")
    print(json.dumps(result["actual_item"], indent=2))


if __name__ == "__main__":
    main()
