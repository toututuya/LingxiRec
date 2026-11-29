import copy
import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from lingxirec.models.grpo import (
    CatalogTrie,
    LastBlockPolicy,
    group_rewards,
    left_pad,
    log_distribution,
    policy_loss,
    sample_group,
    validation_features,
    validation_nll,
)


class IndustrialGrpoTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        self.catalog = [(10, 12, 14), (10, 13, 15), (11, 12, 14), (11, 13, 14)]
        config = Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=True,
        )
        self.policy = LastBlockPolicy(Qwen2ForCausalLM(config), CatalogTrie(self.catalog, "cpu"), 3, 6)
        with torch.no_grad():
            self.policy.b.normal_(0, 0.3)

    def test_cached_rollout_matches_merged_native_model_on_every_sampled_prefix(self):
        p = self.policy
        native = copy.deepcopy(p.model)
        with torch.no_grad():
            native.model.layers[-1].mlp.down_proj.weight.copy_(p.merged())
        prompts = [[5, 2, 7], [3, 4]]
        rng = torch.Generator().manual_seed(42)
        residual, activation, state, action, old, leaves = sample_group(
            p, prompts, 4, rng, p.merged().detach(), 0
        )
        self.assertTrue(all(x in p.trie.leaf.values() for x in leaves.flatten().tolist()))
        replay = log_distribution(p.logits(residual, activation, p.merged()), p.trie.transitions[state])
        torch.testing.assert_close(replay.gather(-1, action.unsqueeze(-1)).squeeze(-1), old)
        for row, prompt in enumerate(prompts):
            for j in range(4):
                tokens = p.trie.action_tokens[action[row, j]].tolist()
                ids, mask = left_pad([prompt + tokens[:2]], 0, "cpu")
                full = native(ids, attention_mask=mask).logits[0, -3:, :][:, p.trie.action_tokens]
                expected = log_distribution(full, p.trie.transitions[state[row, j]])
                torch.testing.assert_close(replay[row, j], expected, atol=1e-6, rtol=1e-5)
                self.assertEqual(p.trie.leaf[tuple(tokens)], leaves[row, j].item())
        val = validation_features(p, list(zip(prompts, self.catalog[:2])), 2, 0)
        nll = validation_nll(p, val, p.merged())
        expected = []
        for prompt, gold in zip(prompts, self.catalog):
            hidden = native(torch.tensor([prompt + list(gold[:2])])).logits[0, -3:, :][
                :, p.trie.action_tokens
            ]
            state_i = 0
            for t, logits in zip(gold, hidden):
                a = p.trie.local[t]
                expected.append(-log_distribution(logits, p.trie.transitions[state_i])[a].item())
                state_i = p.trie.transitions[state_i, a].item()
        self.assertAlmostEqual(nll, sum(expected) / len(expected), places=6)

    def test_group_rewards_ties_all_misses_clipping_and_reference_kl(self):
        leaves = torch.tensor([[2, 3, 5], [3, 5, 3], [3, 3, 3]])
        scores = torch.tensor([[-0.1, -0.5, -0.5], [-0.1, -0.2, -0.3], [-0.3, -0.3, -0.3]]).unsqueeze(-1)
        correct, reward, adv = group_rewards(leaves, torch.tensor([2, 1, 3]), scores, 1e-4)
        self.assertEqual(correct.sum().item(), 4)
        self.assertEqual(reward[0, 0].item(), 1)
        self.assertLess(reward[0, 1].item(), 0)
        self.assertEqual(reward[0, 2].item(), reward[0, 1].item())
        self.assertTrue(adv[1:].eq(0).all())
        self.assertAlmostEqual(adv[0].mean().item(), 0, places=6)
        current = torch.tensor([[0.8, 0.2], [0.2, 0.8]]).log()
        ref = torch.tensor([[0.5, 0.5], [0.5, 0.5]]).log()
        old = torch.tensor([0.5, 0.5]).log()
        loss, kl, fraction = policy_loss(
            current,
            ref,
            torch.zeros_like(current),
            torch.tensor([0, 0]),
            old,
            torch.tensor([1.0, -1.0]),
            0.2,
            0.1,
        )
        expected_kl = 0.8 * torch.log(torch.tensor(1.6)) + 0.2 * torch.log(torch.tensor(0.4))
        self.assertAlmostEqual(kl.item(), expected_kl.item(), places=6)
        self.assertAlmostEqual(loss.item(), -0.2 + 0.1 * expected_kl.item(), places=6)
        self.assertEqual(fraction.item(), 1.0)

    def test_backprop_updates_only_deployable_adapter(self):
        p = self.policy
        samples = sample_group(
            p, [[1, 2, 3], [1, 4]], 12, torch.Generator().manual_seed(3), p.merged().detach(), 0
        )
        residual, act, states, actions, old, leaves = samples
        _, _, adv = group_rewards(leaves, leaves[:, 0].clone(), old, 1e-4)
        edges = p.trie.transitions[states]
        logps = log_distribution(p.logits(residual, act, p.merged()), edges)
        ref = log_distribution(p.logits(residual, act, p.weight), edges)
        loss, _, _ = policy_loss(logps, ref, edges, actions, old, adv.unsqueeze(-1), 0.2, 0.01)
        loss.backward()
        self.assertGreater(p.b.grad.norm().item(), 0)
        self.assertGreater(p.a.grad.norm().item(), 0)
        self.assertTrue(all(param.grad is None for param in p.model.parameters()))
