"""Group-relative policy updates on an enumerated group of beam-proposed products."""

import math
from contextlib import contextmanager

import numpy as np
import torch
from torch.nn import functional as F

from lingxirec.models.grpo import left_pad
from lingxirec.rqkmeans.rollout_audit import sampled_beams


@contextmanager
def deployed(policy, weight):
    """Expose the current policy to native generation, then restore the frozen SFT reference."""
    with torch.no_grad():
        policy.weight.copy_(weight)
    try:
        yield
    finally:
        with torch.no_grad():
            policy.weight.copy_(policy.master_weight)


@torch.no_grad()
def replay_features(policy, prompts, answers, pad):
    """Prefill each prompt once. Last-block down-projection changes cannot alter any cached KV."""
    batch, group, length = answers.shape
    ids, mask = left_pad(prompts, pad, answers.device)
    root_r, root_a, cache = policy.features(ids, mask, use_cache=True)
    cache.batch_repeat_interleave(group)
    rows = answers.reshape(batch * group, length)
    tail_mask = F.pad(mask.repeat_interleave(group, dim=0), (0, length - 1), value=1)
    tail_r, tail_a, _ = policy.features(rows[:, :-1], tail_mask, keep=length - 1, cache=cache, use_cache=True)
    return (
        torch.cat((root_r.repeat_interleave(group, 0), tail_r), dim=1),
        torch.cat((root_a.repeat_interleave(group, 0), tail_a), dim=1),
    )


def path_scores(policy, residual, activation, answers, weight):
    """Full-vocabulary sequence log likelihood including the response newline and EOS."""
    hidden = policy.model.model.norm(residual + F.linear(activation, weight))
    logits = policy.model.lm_head(hidden).float()
    nll = F.cross_entropy(logits.flatten(0, 1), answers.flatten(), reduction="none")
    return -nll.view_as(answers).sum(-1)


@torch.no_grad()
def rewards_and_advantages(scores, correct, eps):
    old = scores.log_softmax(-1)
    p = old.exp()
    rank = (scores[:, None, :] > scores[:, :, None]).sum(-1) + 1
    discounts = (rank.float() + 1).log2().reciprocal()
    reward = torch.where(correct, 1.0, -discounts / discounts.sum(-1, keepdim=True))
    reward = reward * correct.any(-1, keepdim=True)
    mean = (p * reward).sum(-1, keepdim=True)
    centered = reward - mean
    std = (p * centered.square()).sum(-1, keepdim=True).sqrt()
    return old, centered / (std + eps), mean


def group_objective(scores, old_logp, reference_logp, advantages, clip, beta):
    """Exact old-policy expectation of the clipped surrogate on this fixed product group."""
    new_logp = scores.log_softmax(-1)
    new_p, old_p = new_logp.exp(), old_logp.exp()
    delta = new_logp - old_logp
    lower, upper = math.log1p(-clip), math.log1p(clip)
    clipped_p = old_p * delta.clamp(lower, upper).exp()
    # p_old times the unclipped ratio equals p_new. This form avoids division by tiny probabilities.
    preference = -torch.minimum(new_p * advantages, clipped_p * advantages).sum(-1).mean()
    kl = (new_p * (new_logp - reference_logp)).sum(-1).mean()
    outside = (old_p * ((delta < lower) | (delta > upper))).sum(-1).mean()
    return preference + beta * kl, preference.detach(), kl.detach(), outside.detach()


def update(policy, prompts, targets, vocabulary, cfg, opt, scheduler):
    lookup, leaves, codes, suffix, pad = vocabulary
    group = cfg["group_size"]
    with torch.no_grad():
        old_weight = policy.merged()
        candidates = []
        with deployed(policy, old_weight):
            for i in range(0, len(prompts), cfg["rollout_micro_batch"]):
                chunk = prompts[i : i + cfg["rollout_micro_batch"]]
                candidates.append(sampled_beams(policy.model, chunk, lookup, leaves, suffix, group, pad))
        candidates = np.concatenate(candidates)
        if np.any(np.diff(np.sort(candidates, axis=1), axis=1) == 0):
            raise ValueError("Beam proposal returned a repeated product")
        proposals = torch.as_tensor(candidates, device=policy.weight.device)
        correct = proposals == torch.as_tensor(targets, device=proposals.device)[:, None]
        tail = torch.tensor(suffix, device=proposals.device).expand(*proposals.shape, -1)
        answers = torch.cat((codes[proposals], tail), dim=-1)
        groups = []
        expected_reward = 0.0
        for i in range(0, len(prompts), cfg["score_micro_batch"]):
            part = slice(i, i + cfg["score_micro_batch"])
            gold = answers[part]
            r, a = replay_features(policy, prompts[part], gold, pad)
            old_scores = path_scores(policy, r, a, gold, old_weight)
            reference = path_scores(policy, r, a, gold, policy.weight).log_softmax(-1)
            old, advantage, reward = rewards_and_advantages(
                old_scores, correct[part], cfg["advantage_epsilon"]
            )
            groups.append((r, a, gold, old, reference, advantage))
            expected_reward += float(reward.sum())
    totals = np.zeros(4, dtype=np.float64)
    for _ in range(cfg["updates_per_rollout"]):
        opt.zero_grad(set_to_none=True)
        for r, a, gold, old, reference, advantage in groups:
            scores = path_scores(policy, r, a, gold, policy.merged())
            loss, preference, kl, clipped = group_objective(
                scores, old, reference, advantage, cfg["clip_epsilon"], cfg["kl_beta"]
            )
            n = len(gold)
            (loss * (n / len(prompts))).backward()
            totals[:3] += np.array([float(preference), float(kl), float(clipped)]) * n
        grad = torch.nn.utils.clip_grad_norm_(
            [policy.a, policy.b], cfg["max_grad_norm"], error_if_nonfinite=True
        )
        opt.step()
        scheduler.step()
        totals[3] += float(grad) * len(prompts)
    preference, kl, clipped, grad = (totals / cfg["updates_per_rollout"]).tolist()
    return {
        "prompts": len(prompts),
        "candidates": len(prompts) * group,
        "active_groups": int(correct.any(-1).sum()),
        "expected_reward_sum": expected_reward,
        "preference_sum": preference,
        "kl_sum": kl,
        "clip_mass_sum": clipped,
        "grad_sum": grad,
    }
