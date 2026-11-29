"""Prepare the three upstream SFT tasks from the pinned training split and catalog."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from filelock import FileLock
from transformers import AutoTokenizer

from lingxirec.data.catalog import split_path
from lingxirec.data.prepare import FILES, NAME
from lingxirec.io import digest
from lingxirec.paths import DATA, ROOT, VENDOR
from vendor.minionerec.data import FusionSeqRecDataset, SidItemFeatDataset, SidSFTDataset
from vendor.minionerec.sft import TokenExtender

BASE_ID = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
BASE_SHA256 = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
BASE = ROOT / "runs/assets/Qwen2.5-1.5B-Instruct"
CACHE = ROOT / "runs/industrial-sft-inputs"
SEED = 42
CUTOFF = 512


def fetch_base():
    from huggingface_hub import snapshot_download

    snapshot_download(
        BASE_ID,
        revision=BASE_REVISION,
        local_dir=BASE,
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "tokenizer*",
            "merges.txt",
            "vocab.json",
        ],
    )
    if digest(BASE / "model.safetensors") != BASE_SHA256:
        raise ValueError("General-purpose Qwen weights differ from the pinned revision")


def make_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    tokens = TokenExtender(DATA / "index", NAME).get_new_tokens()
    if tokenizer.add_tokens(tokens) != len(tokens):
        raise ValueError("Expected a general-purpose tokenizer without Industrial SID tokens")
    if any(
        tokenizer.encode(t, add_special_tokens=False) != [tokenizer.convert_tokens_to_ids(t)] for t in tokens
    ):
        raise ValueError("A catalog token is not atomic")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def write_split(path, components):
    ids, offsets, prompt_lengths = [], [0], []
    sizes = {}
    for name, dataset in components:
        sizes[name] = len(dataset)
        for example in dataset:
            tokens = example["input_ids"]
            labels = example["labels"]
            prefix = next(i for i, x in enumerate(labels) if x != -100)
            if prefix == 0 or labels[prefix:] != tokens[prefix:] or len(tokens) > CUTOFF:
                raise ValueError("Expected a masked prompt followed by its unmasked response")
            ids.extend(tokens)
            offsets.append(len(ids))
            prompt_lengths.append(prefix)
    np.savez(
        path,
        ids=np.asarray(ids, dtype=np.int32),
        offsets=np.asarray(offsets, dtype=np.int64),
        prefixes=np.asarray(prompt_lengths, dtype=np.int16),
    )
    return {
        "components": sizes,
        "examples": len(prompt_lengths),
        "tokens": len(ids),
        "supervised_tokens": len(ids) - sum(prompt_lengths),
        "max_length": int(np.diff(offsets).max()),
    }


def prepare():
    source_paths = [
        split_path("train"),
        split_path("valid"),
        DATA / "index" / f"{NAME}.index.json",
        DATA / "index" / f"{NAME}.item.json",
    ]
    source_hashes = {p.relative_to(DATA).as_posix(): digest(p) for p in source_paths}
    if any(value != FILES[name] for name, value in source_hashes.items()):
        raise ValueError(
            "Restore the pinned training, validation and catalog files with python -m lingxirec prepare"
        )
    recipe = {
        "base_revision": BASE_REVISION,
        "data_sha256": source_hashes,
        "seed": SEED,
        "cutoff": CUTOFF,
        "templates_sha256": digest(VENDOR / "data.py"),
        "packing_sha256": digest(Path(__file__)),
    }
    fingerprint = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    cache = CACHE / fingerprint[:16]
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache / ".prepare.lock")):
        marker = cache / "manifest.json"
        if marker.is_file():
            saved = json.loads(marker.read_text())
            if saved["fingerprint"] == fingerprint and all(
                digest(cache / f"{k}.npz") == v for k, v in saved["packed_sha256"].items()
            ):
                return cache
        tokenizer = make_tokenizer()
        common = {
            "tokenizer": tokenizer,
            "max_len": CUTOFF,
            "seed": SEED,
            "category": "industrial and scientific items",
        }
        catalog = {"item_file": str(source_paths[3]), "index_file": str(source_paths[2])}

        def training_components():
            yield "history_to_sid", SidSFTDataset(train_file=str(source_paths[0]), **common)
            yield "sid_title_alignment", SidItemFeatDataset(**catalog, **common)
            yield (
                "history_to_title",
                FusionSeqRecDataset(train_file=str(source_paths[0]), **catalog, **common),
            )

        with tempfile.TemporaryDirectory(dir=cache) as scratch:
            temp = Path(scratch)
            train = write_split(temp / "train.npz", training_components())
            valid = write_split(
                temp / "valid.npz",
                [("history_to_sid", SidSFTDataset(train_file=str(source_paths[1]), **common))],
            )
            hashes = {s: digest(temp / f"{s}.npz") for s in ("train", "valid")}
            meta = dict(
                recipe,
                fingerprint=fingerprint,
                train=train,
                valid=valid,
                packed_sha256=hashes,
                vocab_size=len(tokenizer),
            )
            (temp / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
            for name in ("train.npz", "valid.npz", "manifest.json"):
                (temp / name).replace(cache / name)
    return cache


class PackedExamples:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.ids, self.offsets, self.prefixes = data["ids"], data["offsets"], data["prefixes"]

    def __len__(self):
        return len(self.prefixes)

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        start, end = self.offsets[index : index + 2]
        ids = self.ids[start:end].tolist()
        prefix = int(self.prefixes[index])
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * prefix + ids[prefix:]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-base", action="store_true")
    if parser.parse_args(argv).fetch_base:
        fetch_base()
    print(prepare(), flush=True)


if __name__ == "__main__":
    main()
