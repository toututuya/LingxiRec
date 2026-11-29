import unittest

import torch

from lingxirec.models.grpo import CatalogTrie, LastBlockPolicy
from lingxirec.rqkmeans.beam_policy import (
    deployed,
    group_objective,
    path_scores,
    replay_features,
    rewards_and_advantages,
)
from tests.test_rqkmeans_training import tiny_model


class BeamPolicyTests(unittest.TestCase):
    def test_path_replay_matches_native_logits_with_unequal_prompt_lengths(self):
        torch.manual_seed(42)
        model = tiny_model().eval()
        codes = [(9, 10, 11, 12), (9, 10, 11, 13), (12, 11, 10, 9)]
        policy = LastBlockPolicy(model, CatalogTrie(codes, "cpu"), 2, 4)
        prompts = [[1, 4, 5], [1, 6]]
        targets = torch.tensor([[list(code) + [4, 2] for code in codes] for _ in prompts])
        ref = policy.weight.clone()
        with torch.no_grad():
            policy.b.normal_(std=0.1)
        r, a = replay_features(policy, prompts, targets, 2)
        scores = path_scores(policy, r, a, targets, policy.merged())
        with torch.no_grad(), deployed(policy, policy.merged()):
            for i, prompt in enumerate(prompts):
                for j, target in enumerate(targets[i]):
                    seq = torch.tensor([prompt + target.tolist()])
                    logits = model(seq).logits[0, len(prompt) - 1 : -1].log_softmax(-1)
                    expected = logits.gather(1, target[:, None]).sum()
                    torch.testing.assert_close(scores[i, j], expected, atol=3e-5, rtol=1e-5)
        torch.testing.assert_close(policy.weight, ref, rtol=0, atol=0)
        scores.sum().backward()
        self.assertGreater(policy.b.grad.norm().item(), 0)

    def test_group_expectation_ranking_gradient_and_no_signal(self):
        scores = torch.tensor([[0.0, -0.3, -0.7], [-1.0, 0.0, 2.0]], requires_grad=True)
        hit = torch.tensor([[False, True, False], [False, False, False]])
        old, advantage, _ = rewards_and_advantages(scores.detach(), hit, 1e-4)
        torch.testing.assert_close((old.exp() * advantage).sum(-1), torch.zeros(2), atol=1e-6, rtol=0)
        loss, _, kl, mass = group_objective(scores, old, old, advantage, 0.2, 0.01)
        loss.backward()
        self.assertLess(scores.grad[0, 1], 0)
        torch.testing.assert_close(scores.grad[1], torch.zeros(3), atol=1e-7, rtol=0)
        self.assertEqual((kl.item(), mass.item()), (0.0, 0.0))
        shifted = scores.detach() + torch.tensor([[1.0, -1.5, 0.4], [0.0, 0.2, -0.2]])
        _, preference, kl, mass = group_objective(shifted, old, old, advantage, 0.2, 0.01)
        logp = shifted.log_softmax(-1)
        ratio = (logp - old).exp()
        literal = (
            -(old.exp() * torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)).sum(-1).mean()
        )
        torch.testing.assert_close(preference, literal)
        self.assertGreater(kl, 0)
        self.assertGreater(mass, 0)
