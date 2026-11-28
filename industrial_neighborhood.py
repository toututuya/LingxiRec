"""History-only SID rankings learned from directional purchases and an EASE item model."""

from collections import defaultdict

import numpy as np


def history_weights(history, decay):
    """Use the last occurrence of each SID and retain its original distance from the end."""
    weights = {}
    for distance, sid in enumerate(reversed(history)):
        weights.setdefault(sid, decay**distance)
    return weights


def ease_coefficients(user_items, size, ridge):
    gram = np.zeros((size, size), dtype=np.float64)
    for items in user_items:
        indices = np.asarray(sorted(items), dtype=np.intp)
        gram[np.ix_(indices, indices)] += 1.0
    gram.flat[:: size + 1] += ridge
    precision = np.linalg.inv(gram)
    weights = -precision / np.diag(precision)[None, :]
    np.fill_diagonal(weights, 0.0)
    return weights.astype(np.float32)


class PurchaseNeighborhood:
    def __init__(self, sids, popularity, transitions, ease, decay):
        self.sids = list(sids)
        self.indices = {s: i for i, s in enumerate(self.sids)}
        self.popularity = popularity
        self.transitions = transitions
        self.ease = ease
        self.decay = decay

    @classmethod
    def fit(cls, rows, catalog_sids, cfg):
        sids = sorted(set(catalog_sids))
        index = {s: i for i, s in enumerate(sids)}
        n = len(sids)
        counts = np.zeros((n, n), dtype=np.float64)
        popularity = np.zeros(n, dtype=np.int64)
        users = defaultdict(set)
        for row in rows:
            target = index[row["item_sid"]]
            history = [index[s] for s in row["history_sids"]]
            popularity[target] += 1
            users[row["user_id"]].update([*history, target])
            for seed, weight in history_weights(history, cfg["history_decay"]).items():
                counts[seed, target] += weight
        repeat = counts.trace() / counts.sum() if counts.sum() else 0.0
        pop_prior = (popularity + 0.5) / (popularity.sum() + 0.5 * n)
        strength = cfg["transition_prior_count"]
        total = counts.sum(axis=1) + strength
        counts += strength * (1 - repeat) * pop_prior[None, :]
        counts.flat[:: n + 1] += strength * repeat
        transitions = (counts / total[:, None]).astype(np.float32)
        ease = ease_coefficients(list(users.values()), n, cfg["ease_l2"])
        return cls(sids, popularity, transitions, ease, cfg["history_decay"])

    def rank_history(self, history, k):
        seeds = history_weights([self.indices[s] for s in history], self.decay)
        if not seeds:
            popular = np.argsort(-self.popularity, kind="stable")[:k]
            return popular, popular
        positions = np.fromiter(seeds.keys(), dtype=np.intp)
        weights = np.fromiter(seeds.values(), dtype=np.float32)
        ids = np.arange(len(self.sids))
        rankings = []
        for matrix in (self.transitions, self.ease):
            scores = (matrix[positions] * weights[:, None]).sum(axis=0)
            rankings.append(np.lexsort((ids, -self.popularity, -scores))[:k])
        return tuple(rankings)

    def rank_rows(self, histories, k):
        rankings = [self.rank_history(history, k) for history in histories]
        return tuple(np.stack(source) for source in zip(*rankings))


def weight_grid(denominator):
    return [(g, t, denominator - g - t) for g in range(denominator + 1) for t in range(denominator - g + 1)]


def fuse(rankings, weights, popularity, offset, k):
    """Weighted reciprocal ranks over the union. Each output contains distinct, legal SIDs."""
    if len(rankings) != len(weights) or any(w < 0 for w in weights) or not any(weights):
        raise ValueError("Expected nonnegative weights for the ranking sources")
    active = [(source, w) for source, w in zip(rankings, weights, strict=True) if w]
    if len(active) == 1:
        return active[0][0][:, :k].copy()
    rows = len(active[0][0])
    result = np.empty((rows, k), dtype=np.int32)
    discounts = 1.0 / (offset + np.arange(1, k + 1))
    for i in range(rows):
        scores = {}
        for source, w in active:
            for sid, increment in zip(source[i, :k].tolist(), w * discounts, strict=True):
                scores[sid] = scores.get(sid, 0.0) + increment
        selected = sorted(scores, key=lambda sid: (-scores[sid], -popularity[sid], sid))[:k]
        if len(selected) != k:
            raise ValueError("Too few distinct catalog candidates")
        result[i] = selected
    return result
