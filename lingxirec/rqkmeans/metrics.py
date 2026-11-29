"""Score one held-out product per request with an explicit, train-frequency SID resolution rule."""

from collections import defaultdict

import numpy as np


def representatives(catalog, frequency):
    groups = defaultdict(list)
    for item, sid in catalog.items():
        groups[sid].append(item)
    return {sid: min(members, key=lambda i: (-frequency[i], i)) for sid, members in groups.items()}


def assess(targets, product_ranks, sid_ranks, catalog):
    if not len(targets) or len(targets) != len(product_ranks) or len(targets) != len(sid_ranks):
        raise ValueError("Incomplete predictions")
    positions = {"sid": [], "product": []}
    coverage = set()
    for target, products, sids in zip(targets, product_ranks, sid_ranks, strict=True):
        if len(products) != 50 or len(sids) != 50:
            raise ValueError("Every request must return 50 slots")
        coverage.update(products)
        for key, ranking, actual in [("product", products, int(target)), ("sid", sids, catalog[int(target)])]:
            positions[key].append(next((i for i, item in enumerate(ranking, 1) if item == actual), 0))
    result = {
        "requests": len(targets),
        "catalog_size": len(catalog),
        "covered_products_at50": len(coverage),
        "catalog_coverage_at50": len(coverage) / len(catalog),
    }
    for name, values in positions.items():
        ranks = np.array(values)
        for k in (1, 5, 10, 20, 50):
            hit = (ranks > 0) & (ranks <= k)
            result[f"{name}_hits{k}"] = int(hit.sum())
            result[f"{name}_hr{k}"] = float(hit.mean())
            if k == 10:
                result[f"{name}_ndcg10"] = float(np.sum(1 / np.log2(ranks[hit] + 1)) / len(ranks))
                if name == "product":
                    result["product_mrr10"] = float(np.sum(1 / ranks[hit]) / len(ranks))
    for k in (10, 50):
        result[f"collision_misses{k}"] = sum(
            0 < s <= k and not 0 < p <= k for s, p in zip(positions["sid"], positions["product"], strict=True)
        )
    return result


def assess_sid_ranks(targets, ranks, catalog, frequency):
    resolver = representatives(catalog, frequency)
    if any(len(set(row)) != 50 or any(s not in resolver for s in row) for row in ranks):
        raise ValueError("Beam returned an illegal or repeated SID")
    return assess(targets, [[resolver[s] for s in row] for row in ranks], ranks, catalog)
