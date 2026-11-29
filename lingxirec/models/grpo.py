"""Catalog-constrained on-policy GRPO for the final Qwen2 decoder MLP."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class CatalogTrie:
    def __init__(self, sequences, device):
        unique = sorted({tuple(s) for s in sequences})
        if not unique or len(unique[0]) not in (3, 4) or any(len(s) != len(unique[0]) for s in unique):
            raise ValueError("Expected a catalog with one shared SID depth of three or four")
        self.depth = len(unique[0])
        tokens = sorted({token for sid in unique for token in sid})
        self.action_tokens = torch.tensor(tokens, device=device)
        self.local = {token: i for i, token in enumerate(tokens)}
        prefix = {(): 0}
        edges = []
        for sid in unique:
            for depth, token in enumerate(sid):
                child = sid[: depth + 1]
                if child not in prefix:
                    prefix[child] = len(prefix)
                    edges.append((prefix[child[:-1]], self.local[token], prefix[child]))
        self.transitions = torch.full((len(prefix), len(tokens)), -1, dtype=torch.long, device=device)
        parents, actions, children = (torch.tensor(v, device=device) for v in zip(*edges))
        self.transitions[parents, actions] = children
        self.leaf = {s: prefix[s] for s in unique}


class LastBlockPolicy:
    """Replay the final projection and RMSNorm. The adapted layer is downstream of every cached KV."""

    def __init__(self, model, trie, rank, alpha):
        self.model = model.eval().requires_grad_(False)
        self.trie = trie
        last = model.model.layers[-1]
        self.weight = last.mlp.down_proj.weight
        if last.mlp.down_proj.bias is not None:
            raise ValueError("The Qwen2 down projection must be bias-free")
        self.master_weight = self.weight.detach().to(dtype=torch.float32, copy=True)
        self.head = model.lm_head.weight.detach().index_select(0, trie.action_tokens)
        self.a = nn.Parameter(torch.empty(rank, self.weight.shape[1], device=self.weight.device))
        self.b = nn.Parameter(torch.zeros(self.weight.shape[0], rank, device=self.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / rank

    def merged(self):
        return torch.addmm(self.master_weight, self.b, self.a, alpha=self.scale).to(self.weight.dtype)

    @torch.no_grad()
    def features(self, ids, mask, keep=1, cache=None, use_cache=False):
        last = self.model.model.layers[-1]
        captured = []

        def capture(module, args):
            captured.append(args[0][:, -keep:, :].contiguous().clone())

        first = last.post_attention_layernorm.register_forward_pre_hook(capture)
        second = last.mlp.down_proj.register_forward_pre_hook(capture)
        try:
            pos = (mask.long().cumsum(dim=1) - 1).clamp(min=0)[:, -ids.shape[1] :]
            out = self.model.model(
                input_ids=ids,
                attention_mask=mask,
                position_ids=pos,
                past_key_values=cache,
                use_cache=use_cache,
            )
        finally:
            first.remove()
            second.remove()
        residual, activation = captured
        return residual, activation, out.past_key_values

    def logits(self, residual, activation, weight):
        hidden = self.model.model.norm(residual + F.linear(activation, weight))
        return F.linear(hidden, self.head).float()


def log_distribution(logits, transitions):
    return F.log_softmax(logits.masked_fill(transitions < 0, torch.finfo(logits.dtype).min), dim=-1)


def left_pad(prompts, pad, device):
    width = max(map(len, prompts))
    ids = torch.full((len(prompts), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, prompt in enumerate(prompts):
        ids[row, -len(prompt) :] = torch.as_tensor(prompt)
        mask[row, -len(prompt) :] = 1
    return ids.to(device), mask.to(device)


@torch.no_grad()
def sample_group(policy, prompts, group_size, generator, weight, pad):
    trie = policy.trie
    batch = len(prompts)
    ids, mask = left_pad(prompts, pad, weight.device)
    state = torch.zeros(batch, dtype=torch.long, device=weight.device)
    cache = None
    records = []
    for depth in range(trie.depth):
        residual, activation, cache = policy.features(ids, mask, cache=cache, use_cache=True)
        residual, activation = residual[:, 0], activation[:, 0]
        edges = trie.transitions[state]
        logps = log_distribution(policy.logits(residual, activation, weight), edges)
        count = group_size if depth == 0 else 1
        selected = torch.multinomial(logps.exp(), count, replacement=True, generator=generator)
        old = logps.gather(1, selected).reshape(-1)
        action = selected.reshape(-1)
        if depth == 0:
            cache.batch_repeat_interleave(group_size)
            mask = mask.repeat_interleave(group_size, 0)
            state, residual, activation = (
                x.repeat_interleave(group_size, 0) for x in (state, residual, activation)
            )
        records.append((residual, activation, state, action, old))
        state = trie.transitions[state, action]
        if depth + 1 < trie.depth:
            ids = trie.action_tokens[action, None]
            mask = F.pad(mask, (0, 1), value=1)
    stacked = [
        torch.stack(field, dim=1).reshape(batch, group_size, trie.depth, *field[0].shape[1:])
        for field in zip(*records)
    ]
    return (*stacked, state.reshape(batch, group_size))


def group_rewards(leaves, target, old_logps, eps):
    correct = leaves == target.unsqueeze(1)
    # Samples arrive in random order. Score ranks use the rollout policy and share a rank on ties.
    score = old_logps.sum(-1)
    ranks = (score[:, None, :] > score[:, :, None]).sum(-1) + 1
    discounts = 1.0 / torch.log2(ranks.float() + 1.0)
    penalties = -discounts / discounts.sum(1, keepdim=True)
    reward = torch.where(correct, 1.0, penalties) * correct.any(1, keepdim=True)
    advantage = (reward - reward.mean(1, keepdim=True)) / (reward.std(1, keepdim=True) + eps)
    return correct, reward, advantage


def policy_loss(logps, reference, edges, action, old, advantages, clip, beta):
    chosen = logps.gather(-1, action.unsqueeze(-1)).squeeze(-1)
    ratio = (chosen - old).exp()
    bounded = ratio.clamp(1 - clip, 1 + clip)
    term = torch.minimum(ratio * advantages, bounded * advantages)
    drift = (logps - reference).masked_fill(edges < 0, 0)
    kl = (logps.exp() * drift).sum(-1)
    return (-term + beta * kl).mean(), kl.detach().mean(), ((ratio - 1).abs() > clip).float().detach().mean()


@torch.no_grad()
def validation_features(policy, examples, micro, pad):
    device = policy.weight.device
    saved = []
    for start in range(0, len(examples), micro):
        batch = examples[start : start + micro]
        prompts = [prompt + list(tokens[:-1]) for prompt, tokens in batch]
        gold = torch.tensor([[policy.trie.local[t] for t in tokens] for _, tokens in batch], device=device)
        state = torch.zeros(len(batch), dtype=torch.long, device=device)
        states = []
        for action in gold.unbind(1):
            states.append(state)
            state = policy.trie.transitions[state, action]
        ids, mask = left_pad(prompts, pad, device)
        residual, activation, _ = policy.features(ids, mask, keep=policy.trie.depth)
        saved.append(tuple(x.cpu() for x in (residual, activation, torch.stack(states, dim=1), gold)))
    return saved


@torch.no_grad()
def validation_nll(policy, cache, weight):
    total = torch.zeros((), dtype=torch.float64, device=weight.device)
    count = 0
    for batch in cache:
        residual, activation, states, gold = (x.to(weight.device) for x in batch)
        logps = log_distribution(policy.logits(residual, activation, weight), policy.trie.transitions[states])
        total -= logps.gather(-1, gold.unsqueeze(-1)).sum(dtype=torch.float64)
        count += gold.numel()
    return total.item() / count
