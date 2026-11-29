"""Diagnose product resolution before training and evaluate two explicitly separate fourth-token designs."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict

import numpy as np
import torch
from filelock import FileLock

from lingxirec.data.catalog import load_catalog, read_split, train_counts
from lingxirec.io import digest, write_json
from lingxirec.rqkmeans.quantize import (
    ART,
    CONFIG,
    RESULTS,
    catalog_inputs,
    fit_level,
    save_array,
    sid_summary,
)


def suffix_mapping(base):
    """Assign stable ordinals within each SID using only numeric catalog IDs."""
    groups = defaultdict(list)
    for item, code in base.items():
        groups[tuple(code)].append(int(item))
    return {
        str(item): [*prefix, f"<d_{rank}>"]
        for prefix, members in groups.items()
        for rank, item in enumerate(sorted(members))
    }


def resolution_ceiling(mapping, rows, frequency):
    members = defaultdict(list)
    for key, seq in mapping.items():
        members[tuple(seq)].append(int(key))
    selectable = {min(items, key=lambda i: (-frequency[i], i)) for items in members.values()}
    count = sum(int(row["item_id"]) in selectable for row in rows)
    return {
        "selectable_catalog_items": len(selectable),
        "requests": len(rows),
        "representable_targets": count,
        "unrepresentable_targets": len(rows) - count,
        "maximum_product_hr": count / len(rows),
    }


def inspect(device):
    x, ids, old, _ = catalog_inputs()
    quality = json.loads((ART / "sid_quality.json").read_text())
    qcfg = json.loads(CONFIG.read_text())["quantization"]
    root = ART / "ablations"
    root.mkdir(parents=True, exist_ok=True)
    base = json.loads((ART / "item_to_sid.json").read_text())
    residual = torch.as_tensor(x, dtype=torch.float64, device=device)
    codes = []
    for level in range(1, 4):
        with np.load(ART / f"codebooks/k256/level_{level}.npz") as saved:
            labels = saved["labels"]
            residual = residual - torch.as_tensor(saved["centers"][labels], device=device)
            codes.append(labels)
    folder = root / "four_level"
    folder.mkdir(exist_ok=True)
    centers, labels, record = fit_level(residual, 256, 3, qcfg)
    save_array(folder / "level_4.npz", centers=centers.cpu().numpy(), labels=labels.cpu().numpy())
    record["input_codebook_sha256"] = quality["codebook_sha256"]
    write_json(folder / "level_4.json", record)
    codes.append(labels.cpu().numpy())
    four = {str(i): [*base[str(i)], f"<d_{code}>"] for i, code in zip(ids, codes[-1], strict=True)}
    write_json(folder / "item_to_sid.json", four)
    suffix = suffix_mapping(base)
    if len({tuple(s) for s in suffix.values()}) != len(ids):
        raise ValueError("Disambiguation failed")
    suffix_folder = root / "collision_suffix"
    suffix_folder.mkdir(exist_ok=True)
    write_json(suffix_folder / "item_to_sid.json", suffix)
    original = load_catalog()
    train = read_split("train", original)
    valid = read_split("valid", original)
    freq, _ = train_counts(train)
    dup = Counter(hashlib.sha256(row.tobytes()).digest() for row in x)
    prefix_stats = {}
    for depth in range(1, 5):
        info = sid_summary(np.stack(codes[:depth], axis=1), 256)
        prefix_stats[str(depth)] = {k: v for k, v in info.items() if k != "layer_distributions"}
    report = {
        "codebook_sha256": quality["codebook_sha256"],
        "distinct_embedding_rows": len(dup),
        "items_with_exact_duplicate_embeddings": sum(n for n in dup.values() if n > 1),
        "prefix_quality": prefix_stats,
        "fourth_layer": record["winning_restart"],
        "fourth_layer_mse": (residual - centers[labels]).square().mean().item(),
        "fourth_layer_usage": int(labels.unique().numel()) / 256,
        "fourth_layer_iterations": record["initializations"][record["winning_restart"]]["iterations"],
        "validation_resolution_ceilings": {},
    }
    for name, mapping in [
        ("author", dict(zip(map(str, ids), old, strict=True))),
        ("three_level", base),
        ("four_level", four),
        ("collision_suffix", suffix),
    ]:
        report["validation_resolution_ceilings"][name] = resolution_ceiling(mapping, valid, freq)
    # Identity gate chosen before inspecting any downstream ranking. No split labels enter the decision.
    author_limit = quality["author"]["colliding_items"]
    if prefix_stats["3"]["colliding_items"] <= author_limit:
        name, path = "three_level", ART / "item_to_sid.json"
    elif prefix_stats["4"]["colliding_items"] <= author_limit:
        name, path = "four_level", folder / "item_to_sid.json"
    else:
        name, path = "collision_suffix", suffix_folder / "item_to_sid.json"
    report["downstream_variant"] = name
    report["mapping_relative_to_artifacts"] = path.relative_to(ART).as_posix()
    report["downstream_mapping_sha256"] = digest(path)
    report["identity_gate"] = (
        "first of three-level, genuine fourth-level, explicit ordinal suffix with colliding products no more numerous than the author catalog"
    )
    write_json(RESULTS / "collision_diagnosis.json", report)
    write_json(ART / "downstream_design.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    with FileLock(str(ART / ".fit.lock"), timeout=0):
        inspect(parser.parse_args().device)
