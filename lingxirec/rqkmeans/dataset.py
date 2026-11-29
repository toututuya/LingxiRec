"""Remap the pinned chronological ID splits. Only the frozen final evaluation may pack test labels."""

import ast
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
from filelock import FileLock
from transformers import AutoTokenizer

from lingxirec.data.catalog import load_catalog, split_path
from lingxirec.data.packing import BASE, BASE_REVISION, CUTOFF, write_split
from lingxirec.data.prepare import FILES, NAME
from lingxirec.io import digest, write_json
from lingxirec.paths import DATA, VENDOR
from lingxirec.rqkmeans.quantize import ART, RUN
from vendor.minionerec.data import BaseDataset, EvalSidDataset, SidItemFeatDataset


def mapping():
    design = json.loads((ART / "downstream_design.json").read_text())
    path = ART / design["mapping_relative_to_artifacts"]
    if digest(path) != design["downstream_mapping_sha256"]:
        raise ValueError("Downstream RQ codebook fingerprint mismatch")
    return {int(i): tokens for i, tokens in json.loads(path.read_text()).items()}, design


def tokenizer_for(catalog):
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    tokens = sorted({s for seq in catalog.values() for s in seq})
    if tokenizer.add_tokens(tokens) != len(tokens):
        raise ValueError("Expected fresh SID tokens on the general Qwen tokenizer")
    if any(
        tokenizer.encode(t, add_special_tokens=False) != [tokenizer.convert_tokens_to_ids(t)] for t in tokens
    ):
        raise ValueError("An added SID token is not atomic")
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def remap(split, dest, old, new):
    src = split_path(split)
    if digest(src) != FILES[src.relative_to(DATA).as_posix()] or new.keys() != old.keys():
        raise ValueError("Split or catalog fingerprint mismatch")
    with src.open(encoding="utf8", newline="") as f, dest.open("w", encoding="utf8", newline="") as out:
        rows = csv.DictReader(f)
        writer = csv.DictWriter(out, fieldnames=rows.fieldnames)
        writer.writeheader()
        count = 0
        for row in rows:
            history = [int(i) for i in ast.literal_eval(row["history_item_id"])]
            item = int(row["item_id"])
            if row["item_sid"] != old[item] or ast.literal_eval(row["history_item_sid"]) != [
                old[i] for i in history
            ]:
                raise ValueError(f"Unaligned original history/target in {split} row {count}")
            row["history_item_sid"] = repr(["".join(new[i]) for i in history])
            row["item_sid"] = "".join(new[item])
            writer.writerow(row)
            count += 1
    if count != {"train": 36259, "valid": 4532, "test": 4533}[split]:
        raise ValueError("Unexpected interaction count")
    return count


class CatalogAlignment(SidItemFeatDataset):
    """Reuse upstream prompt/label encoding while retaining the two examples for each product."""

    def __init__(self, metadata, catalog, tokenizer, **settings):
        BaseDataset.__init__(self, tokenizer=tokenizer, **settings)
        products = json.loads(metadata.read_text(encoding="utf8"))
        self.data = []
        for item in sorted(catalog):
            title = products[str(item)]["title"]
            if not title.strip():
                raise ValueError(f"Missing title for {item}")
            sid = "".join(catalog[item])
            self.data.extend(
                [
                    {"task": "sid2title", "input": sid, "output": title},
                    {"task": "title2sid", "input": title, "output": sid},
                ]
            )
        self.get_inputs()


def prepare(split):
    if split not in ("train", "valid", "test"):
        raise ValueError(split)
    if split == "test" and not (RUN / "frozen.json").is_file():
        raise ValueError("Test labels require the frozen model manifest")
    catalog, design = mapping()
    hash_id = design["downstream_mapping_sha256"]
    folder = RUN / "data" / hash_id[:16]
    folder.mkdir(parents=True, exist_ok=True)
    src = split_path(split)
    with FileLock(str(folder / f"{split}.lock")):
        meta_path = folder / f"{split}.json"
        ident = {
            "split": split,
            "mapping": hash_id,
            "source": digest(src),
            "base_revision": BASE_REVISION,
            "vendor": digest(VENDOR / "data.py"),
            "recipe": digest(Path(__file__)),
            "cutoff": CUTOFF,
        }
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta["identity"] == ident and all(
                digest(folder / file) == h for file, h in meta["files"].items()
            ):
                return folder, meta
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            tmp = Path(tmp)
            path = tmp / f"{split}.csv"
            count = remap(split, path, load_catalog(), catalog)
            tokenizer = tokenizer_for(catalog)
            common = dict(max_len=CUTOFF, category="industrial and scientific items", seed=42)
            requests = EvalSidDataset(str(path), tokenizer, **common)
            items = [int(v) for v in requests.data["item_id"]]
            for idx, item in enumerate(items):
                gold = (
                    tokenizer.convert_tokens_to_ids(catalog[item])
                    + tokenizer.encode("\n", add_special_tokens=False)
                    + [tokenizer.eos_token_id]
                )
                row = requests[idx]
                if (
                    row["labels"] != [-100] * (len(row["input_ids"]) - len(gold)) + gold
                    or row["input_ids"][-len(gold) :] != gold
                ):
                    raise ValueError(f"Mismatched target in {split} row {idx}")
            components = [("history_to_sid", requests)]
            files = [path.name, f"{split}.npz", f"{split}_items.npy"]
            np.save(tmp / files[-1], np.array(items, dtype=np.int32))
            if split == "train":
                # Keep both directions for every product, including the few identical titles.
                metadata = DATA / "index" / f"{NAME}.item.json"
                ds = CatalogAlignment(metadata, catalog, tokenizer, **common)
                components.append(("catalog_alignment", ds))
            packed = write_split(tmp / f"{split}.npz", components)
            meta = {
                "identity": ident,
                "variant": design["downstream_variant"],
                "requests": count,
                "packed": packed,
                "files": {file: digest(tmp / file) for file in files},
            }
            for file in files:
                (tmp / file).replace(folder / file)
            write_json(meta_path, meta)
    return folder, meta


if __name__ == "__main__":
    for name in ("train", "valid"):
        _, meta = prepare(name)
        print(json.dumps(meta), flush=True)
