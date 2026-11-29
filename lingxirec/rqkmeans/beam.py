"""Fixed-length trie beam search with shared prompt KV and unmodified full-vocabulary log probabilities."""

from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from lingxirec.data.packing import PackedExamples
from lingxirec.models.grpo import left_pad
from lingxirec.rqkmeans.metrics import assess_sid_ranks


class BeamTrie:
    def __init__(self, codes, device):
        self.leaves = sorted(set(codes))
        self.depth = len(self.leaves[0])
        if any(len(s) != self.depth for s in self.leaves):
            raise ValueError("Fixed-depth SID catalog required")
        self.tables = []
        prefixes = [()]
        for depth in range(self.depth):
            children = sorted({s[: depth + 1] for s in self.leaves})
            indices = {p: i for i, p in enumerate(prefixes)}
            grouped = [[] for _ in prefixes]
            for child, prefix in enumerate(children):
                grouped[indices[prefix[:-1]]].append((prefix[-1], child))
            width = max(map(len, grouped))
            action = torch.zeros((len(prefixes), width), dtype=torch.long)
            dest = torch.full_like(action, -1)
            for i, row in enumerate(grouped):
                action[i, : len(row)] = torch.tensor([v for v, _ in row])
                dest[i, : len(row)] = torch.tensor([j for _, j in row])
            self.tables.append((action.to(device), dest.to(device)))
            prefixes = children


def next_logits(model, ids, mask, cache=None):
    position = (mask.cumsum(1) - 1).clamp_min(0)[:, -ids.shape[1] :]
    out = model.model(
        input_ids=ids, attention_mask=mask, position_ids=position, past_key_values=cache, use_cache=True
    )
    return model.lm_head(out.last_hidden_state[:, -1]).float(), out.past_key_values


@torch.inference_mode()
def beam_batch(model, prompts, trie, suffix, pad, beams):
    """Score legal paths with original LM normalizers, prune after each SID token, and score newline/EOS."""
    device = model.get_input_embeddings().weight.device
    ids, mask = left_pad(prompts, pad, device)
    batch = len(prompts)
    states = torch.zeros(batch, dtype=torch.long, device=device)
    scores = torch.zeros((batch, 1), device=device)
    cache = None
    for action, dest in trie.tables:
        logits, cache = next_logits(model, ids, mask, cache)
        allowed = action[states]
        children = dest[states]
        local = logits.gather(1, allowed) - logits.logsumexp(1, keepdim=True)
        local.masked_fill_(children < 0, -torch.inf)
        old_width = scores.shape[1]
        new = (scores[:, :, None] + local.view(batch, old_width, -1)).view(batch, -1)
        width = min(beams, new.shape[1])
        scores, pick = new.topk(width, dim=1)
        if not torch.isfinite(scores).all():
            raise ValueError("Insufficient legal beam continuations")
        old = pick // allowed.shape[1] + torch.arange(batch, device=device)[:, None] * old_width
        old = old.flatten()
        slot = (pick % allowed.shape[1]).flatten()
        states = children[old, slot]
        ids = allowed[old, slot, None]
        cache.reorder_cache(old)
        mask = F.pad(mask.index_select(0, old), (0, 1), value=1)
    for token in suffix:
        logits, cache = next_logits(model, ids, mask, cache)
        scores = scores + (logits[:, token] - logits.logsumexp(1)).view_as(scores)
        ids = torch.full_like(ids, token)
        mask = F.pad(mask, (0, 1), value=1)
    order = scores.argsort(dim=1, descending=True, stable=True)
    return states.view_as(scores).gather(1, order).cpu().numpy()


@torch.inference_mode()
def token_nll(model, prompts, targets, pad, batch_size, device):
    depth = len(targets[0])
    sums = torch.zeros(depth, dtype=torch.float64, device=device)
    order = sorted(range(len(prompts)), key=lambda j: len(prompts[j]))
    for i in range(0, len(order), batch_size):
        part = order[i : i + batch_size]
        rows = [prompts[j] + list(targets[j][:-1]) for j in part]
        ids, mask = left_pad(rows, pad, device)
        pos = (mask.cumsum(1) - 1).clamp_min(0)
        hidden = model.model(
            input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False
        ).last_hidden_state
        # Match native logits before the full-vocabulary softmax. Ignore newline/EOS here.
        logits = model.lm_head(hidden[:, -depth:]).float()
        gold = torch.tensor([targets[j] for j in part], device=device)
        loss = F.cross_entropy(logits.flatten(0, 1), gold.flatten(), reduction="none").view(len(part), depth)
        sums += loss.sum(0, dtype=torch.float64)
    per = (sums / len(prompts)).cpu().tolist()
    return {"sid_nll": sum(per) / depth, "semantic_prefix3_nll": sum(per[:3]) / 3}


def requests(folder, split, limit=None):
    data = PackedExamples(folder / f"{split}.npz")
    targets = np.load(folder / f"{split}_items.npy")
    if limit is not None:
        targets = targets[:limit]
    prompts = []
    for i in range(len(targets)):
        start = data.offsets[i]
        prompts.append(data.ids[start : start + data.prefixes[i]].tolist())
    return prompts, targets


class Evaluator:
    def __init__(self, folder, split, tokenizer, catalog, device, limit=None, *, request_data=None):
        self.prompts, self.targets = requests(folder, split, limit) if request_data is None else request_data
        self.frequency = Counter(np.load(folder / "train_items.npy").tolist())
        self.codes = {item: tuple(tokenizer.convert_tokens_to_ids(sid)) for item, sid in catalog.items()}
        self.trie = BeamTrie(self.codes.values(), device)
        self.pad = tokenizer.eos_token_id
        self.suffix = tokenizer.encode("\n", add_special_tokens=False) + [self.pad]
        self.device = device

    @torch.inference_mode()
    def evaluate(self, model, cfg, output=None):
        model.eval()
        gold = [self.codes[int(i)] for i in self.targets]
        stats = token_nll(model, self.prompts, gold, self.pad, cfg["micro_batch"], self.device)
        beams = cfg["beams"]
        predictions = np.full((len(gold), beams), -1, dtype=np.int32)
        order = sorted(range(len(gold)), key=lambda i: len(self.prompts[i]))
        for start in range(0, len(order), cfg["decode_batch"]):
            ids = order[start : start + cfg["decode_batch"]]
            predictions[ids] = beam_batch(
                model, [self.prompts[i] for i in ids], self.trie, self.suffix, self.pad, beams
            )
        ranks = [[self.trie.leaves[j] for j in row] for row in predictions]
        stats.update(assess_sid_ranks(self.targets, ranks, self.codes, self.frequency))
        if output is not None:
            np.save(output, predictions, allow_pickle=False)
        return stats
