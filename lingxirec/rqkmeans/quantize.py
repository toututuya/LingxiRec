"""Fit traceable Euclidean residual K-means on the pinned Industrial text embedding export."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter

import numpy as np
import torch
from filelock import FileLock

from lingxirec.data.catalog import load_catalog
from lingxirec.data.prepare import FILES, NAME
from lingxirec.io import digest, write_json
from lingxirec.paths import DATA, ROOT

CONFIG = ROOT / "configs/rqkmeans.json"
ART = ROOT / "artifacts/rqkmeans"
RUN = ROOT / "runs/rqkmeans"
RESULTS = ROOT / "results/rqkmeans"
LEVELS = "abc"


def row_ids(metadata, author):
    """Mirror amazon_text2emb.py: cast metadata keys to integers, gather, sort, then stack."""
    ids = sorted(int(key) for key in metadata)
    if len(set(ids)) != len(ids) or set(ids) != set(map(int, author)) or len(ids) != len(author):
        raise ValueError("Embedding export and SID catalog have differing or ambiguous product IDs")
    return ids


def catalog_inputs():
    files = [f"index/{NAME}.{suffix}" for suffix in ("item.json", "index.json", "emb-qwen-td.npy")]
    actual = {name: digest(DATA / name) for name in files}
    if any(actual[name] != FILES[name] for name in files):
        raise ValueError("Unexpected upstream catalog or text embeddings")
    meta, author = (json.loads((DATA / name).read_text(encoding="utf-8")) for name in files[:2])
    ids = row_ids(meta, author)
    if set(load_catalog()) != set(ids):
        raise ValueError("Official decoding catalog disagrees with the metadata")
    x = np.load(DATA / files[2], allow_pickle=False)
    if x.ndim != 2 or x.shape[0] != len(ids) or not np.isfinite(x).all():
        raise ValueError("Invalid embedding export")
    norms = np.linalg.norm(x.astype(np.float32), axis=1)
    if not norms.min() > 0:
        raise ValueError("Empty product embedding")
    audit = {
        "sources_sha256": actual,
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "row_order": "numeric item ID sorted by upstream export after distributed gather",
        "ordered_item_ids_sha256": hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest(),
        "norm_min_median_max": np.quantile(norms, [0, 0.5, 1]).tolist(),
    }
    return x, ids, [author[str(i)] for i in ids], audit


def distribution(counts):
    counts = np.asarray(counts)
    probs = counts[counts > 0] / counts.sum()
    return {
        "min": int(counts.min()),
        "p50": float(np.median(counts)),
        "p95": float(np.quantile(counts, 0.95)),
        "max": int(counts.max()),
        "empty": int((counts == 0).sum()),
        "utilization": float((counts > 0).mean()),
        "dead_rate": float((counts == 0).mean()),
        "cv": float(counts.std() / counts.mean()),
        "entropy_nats": float(-(probs * np.log(probs)).sum()),
    }


def kmeans_plus_plus(pair_dist, k, rng):
    """Draw one D²-weighted center at each step. Pair distances are shared across restarts."""
    chosen = [int(rng.integers(len(pair_dist)))]
    nearest = pair_dist[chosen[0]].copy()
    for _ in range(1, k):
        nearest[chosen] = 0
        total = nearest.sum()
        if total <= 0:
            raise ValueError("Fewer distinct residual vectors than the requested number of centers")
        index = int(rng.choice(len(nearest), p=nearest / total))
        chosen.append(index)
        np.minimum(nearest, pair_dist[index], out=nearest)
    return chosen


def nearest(x, centers):
    distances = centers.square().sum(1)[None, :] - 2 * (x @ centers.T)
    return distances.argmin(1)


def lloyd(x, initial, cfg):
    centers = x[initial].clone()
    trace = []
    prior_loss = None
    for it in range(1, cfg["max_iter"] + 1):
        assignments = nearest(x, centers)
        sizes = torch.bincount(assignments, minlength=len(centers))
        empty = torch.nonzero(sizes == 0).flatten().tolist()
        if empty:
            error = (x - centers[assignments]).square().sum(1)
            for cluster in empty:
                idx = int(error.masked_fill(sizes[assignments] <= 1, -1).argmax())
                sizes[assignments[idx]] -= 1
                assignments[idx] = cluster
                sizes[cluster] += 1
                error[idx] = -1
        membership = torch.nn.functional.one_hot(assignments, len(centers)).to(x.dtype)
        updated = (membership.T @ x) / sizes[:, None]
        shift = (updated - centers).norm(dim=1).max().item()
        centers = updated
        loss = (x - centers[assignments]).square().sum().item()
        relative = None if prior_loss is None else abs(loss - prior_loss) / max(abs(prior_loss), 1e-20)
        stats = distribution(sizes.cpu().numpy())
        trace.append(
            {
                "iteration": it,
                "inertia": loss,
                "max_centroid_shift": shift,
                "relative_change": relative,
                "repaired_empty": len(empty),
                "mse": loss / x.numel(),
                **stats,
            }
        )
        if prior_loss is not None and loss > prior_loss + 1e-8 * max(prior_loss, 1):
            raise ValueError("Lloyd objective increased")
        if relative is not None and relative <= cfg["tol"] and shift <= cfg["tol"] and not empty:
            if torch.equal(nearest(x, centers), assignments):
                break
        prior_loss = loss
    else:
        raise ValueError("Lloyd iteration reached its cap before verified stationarity")
    return centers, assignments, trace


def fit_level(x, k, level, cfg):
    gram = x @ x.T
    sq = gram.diagonal()
    pair = (sq[:, None] + sq[None, :] - 2 * gram).clamp_min(0).cpu().numpy()
    del gram
    traces = []
    best = None
    attempts = cfg["n_init"]
    for attempt in range(attempts * 2):
        seed = np.random.SeedSequence([cfg["seed"], level, k, attempt])
        init = kmeans_plus_plus(pair, k, np.random.default_rng(seed))
        centers, assignment, trace = lloyd(x, init, cfg)
        inertia = trace[-1]["inertia"]
        traces.append(
            {"restart": attempt, "final_inertia": inertia, "iterations": len(trace), "trace": trace}
        )
        if best is None or inertia < best[0]:
            best = (inertia, attempt, centers, assignment)
        if attempt + 1 == attempts:
            values = [t["final_inertia"] for t in traces]
            if (max(values) - min(values)) / max(min(values), 1e-20) <= cfg["restart_spread_threshold"]:
                break
    _, index, centers, labels = best
    return centers, labels, {"winning_restart": index, "initializations": traces}


def sid_summary(codes, k):
    counts = Counter(tuple(row) for row in codes.tolist())
    bad = [n for n in counts.values() if n > 1]
    layers = [distribution(np.bincount(col, minlength=k)) for col in codes.T]
    return {
        "items": len(codes),
        "distinct_sids": len(counts),
        "unique_sid_rate": len(counts) / len(codes),
        "collision_groups": len(bad),
        "colliding_items": sum(bad),
        "collision_rate": sum(bad) / len(codes),
        "largest_sid_group": max(counts.values()),
        "layer_distributions": layers,
    }


def assigned_mse(x, codes, k):
    """Comparable text-space diagnostic when the author's original decoder is unavailable."""
    residual = x.copy()
    losses = []
    for col in codes.T:
        means = np.zeros((k, x.shape[1]), dtype=np.float64)
        np.add.at(means, col, residual)
        means /= np.maximum(np.bincount(col, minlength=k), 1)[:, None]
        residual -= means[col]
        losses.append(float(np.mean(residual**2)))
    return losses


def save_array(path, **arrays):
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, **arrays)
    temp.replace(path)


def run(device):
    cfg = json.loads(CONFIG.read_text())["quantization"]
    x, ids, old, audit = catalog_inputs()
    signature = hashlib.sha256(json.dumps([cfg, audit], sort_keys=True).encode()).hexdigest()
    ART.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    matrix = torch.as_tensor(x, dtype=torch.float64, device=device)
    author = np.array(
        [
            [
                int(re.fullmatch(rf"<{prefix}_(\d+)>", token)[1])
                for prefix, token in zip(LEVELS, row, strict=True)
            ]
            for row in old
        ]
    )
    if author.max() >= 256:
        raise ValueError("Author code exceeds the published 256-entry vocabulary")
    summary = {
        "audit": audit,
        "config": cfg,
        "signature": signature,
        "author": sid_summary(author, 256),
        "variants": {},
    }
    summary["author"]["text_space_fixed_assignment_mse"] = assigned_mse(x.astype(np.float64), author, 256)
    summary["author"]["native_reconstruction_mse"] = None
    for k in cfg["sizes"]:
        folder = ART / "codebooks" / f"k{k}"
        folder.mkdir(parents=True, exist_ok=True)
        residual = matrix.clone()
        levels = []
        columns = []
        for level in range(cfg["layers"]):
            file = folder / f"level_{level + 1}.npz"
            log = folder / f"level_{level + 1}.json"
            if file.exists() and log.exists():
                rec = json.loads(log.read_text())
                if rec["signature"] != signature or rec["array_sha256"] != digest(file):
                    raise ValueError("Incompatible cached codebook")
                with np.load(file) as saved:
                    centers = torch.as_tensor(saved["centers"], device=device)
                    labels = torch.as_tensor(saved["labels"], device=device)
                if not torch.equal(nearest(residual, centers), labels):
                    raise ValueError("Saved codebook no longer encodes its residual")
            else:
                centers, labels, rec = fit_level(residual, k, level, cfg)
                save_array(file, centers=centers.cpu().numpy(), labels=labels.cpu().numpy())
                rec.update(signature=signature, array_sha256=digest(file))
                write_json(log, rec)
            residual = residual - centers[labels]
            columns.append(labels.cpu().numpy())
            win = rec["initializations"][rec["winning_restart"]]
            values = [v["final_inertia"] for v in rec["initializations"]]
            levels.append(
                {
                    "level": level + 1,
                    "restart": rec["winning_restart"],
                    "restarts": len(values),
                    "iterations": win["iterations"],
                    "min_inertia": min(values),
                    "max_inertia": max(values),
                    "residual_mse": residual.square().mean().item(),
                    "cluster_sizes": np.bincount(columns[-1], minlength=k).tolist(),
                    "trace": win["trace"],
                }
            )
            print(
                "k",
                k,
                "level",
                level + 1,
                "iterations",
                win["iterations"],
                "mse",
                levels[-1]["residual_mse"],
                flush=True,
            )
        codes = np.stack(columns, axis=1)
        tokens = {
            str(i): [f"<{prefix}_{v}>" for prefix, v in zip(LEVELS, row, strict=True)]
            for i, row in zip(ids, codes, strict=True)
        }
        quality = sid_summary(codes, k)
        quality.update(
            levels=levels, text_space_fixed_assignment_mse=assigned_mse(x.astype(np.float64), codes, k)
        )
        summary["variants"][str(k)] = quality
        write_json(folder / "item_to_sid.json", tokens)
        if k == cfg["primary_size"]:
            write_json(ART / "item_to_sid.json", tokens)
            write_json(ART / "sid_vocab.json", sorted({t for row in tokens.values() for t in row}))
            temp = ART / "residual_embeddings.tmp.npy"
            np.save(temp, residual.cpu().numpy().astype(np.float32))
            temp.replace(ART / "residual_embeddings.npy")
    summary["codebook_sha256"] = digest(ART / "item_to_sid.json")
    write_json(ART / "sid_quality.json", summary)
    write_json(RESULTS / "sid_quality.json", summary)
    with (RESULTS / "sid_quality.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "scheme",
                "layer",
                "unique_sid_rate",
                "collision_rate",
                "collision_groups",
                "utilization",
                "dead_rate",
                "size_cv",
                "text_space_mse",
            ]
        )
        for name, info in [("author", summary["author"]), *summary["variants"].items()]:
            for layer, d in enumerate(info["layer_distributions"]):
                writer.writerow(
                    [
                        name,
                        layer + 1,
                        info["unique_sid_rate"],
                        info["collision_rate"],
                        info["collision_groups"],
                        d["utilization"],
                        d["dead_rate"],
                        d["cv"],
                        info["text_space_fixed_assignment_mse"][layer],
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    ART.mkdir(exist_ok=True, parents=True)
    with FileLock(str(ART / ".fit.lock"), timeout=0):
        run(args.device)
