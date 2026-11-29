"""Read the published SID catalog and verify that each interaction resolves to the original product."""

import ast
import csv
import json
from collections import Counter, defaultdict

from lingxirec.paths import DATA

from .prepare import SPLIT


def split_path(split):
    return DATA / split / (SPLIT + ".csv")


def info_path():
    return DATA / "info" / (SPLIT + ".txt")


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


def train_counts(rows):
    frequency = Counter()
    transitions = defaultdict(Counter)
    for row in rows:
        item = int(row["item_id"])
        frequency[item] += 1
        if row["previous_item"] is not None:
            transitions[row["previous_item"]][item] += 1
    return frequency, transitions
