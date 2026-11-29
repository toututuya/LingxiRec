import tempfile
import unittest
from collections import Counter
from pathlib import Path

import torch
from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM

from lingxirec.models.grpo import CatalogTrie, LastBlockPolicy, left_pad, sample_group
from lingxirec.models.sid_adapter import TiedSidAdapter
from lingxirec.rqkmeans.beam import BeamTrie, beam_batch
from lingxirec.rqkmeans.collisions import resolution_ceiling, suffix_mapping
from lingxirec.rqkmeans.sft import atomic_save, resume, selection, training_state


def tiny_model():
    return Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=40,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=True,
            eos_token_id=2,
            bos_token_id=1,
            pad_token_id=0,
        )
    )


class NewSidTrainingTests(unittest.TestCase):
    def test_explicit_suffix_order_and_train_only_resolution(self):
        base = {"20": ["a", "b", "c"], "5": ["a", "b", "c"], "13": ["x", "y", "z"]}
        unique = suffix_mapping(base)
        self.assertEqual(unique["5"], ["a", "b", "c", "<d_0>"])
        self.assertEqual(unique["20"][-1], "<d_1>")
        self.assertEqual(len({tuple(v) for v in unique.values()}), 3)
        rows = [{"item_id": 20}, {"item_id": 5}, {"item_id": 5}]
        freq = Counter({20: 3, 5: 1})
        self.assertEqual(resolution_ceiling(base, rows, freq)["representable_targets"], 1)
        self.assertEqual(resolution_ceiling(unique, rows, freq)["representable_targets"], 3)

    def test_interrupted_stochastic_update_and_native_four_token_export(self):
        torch.manual_seed(21)
        with tempfile.TemporaryDirectory() as tmp:
            model = tiny_model()
            model.save_pretrained(tmp)
            ids = torch.tensor([[1, 9, 6, 10, 11, 12, 13, 4, 2], [1, 12, 7, 9, 10, 11, 12, 4, 2]])
            mask = torch.ones_like(ids)
            labels = ids.clone()
            labels[:, :3] = -100

            def setup():
                net = TiedSidAdapter(
                    Qwen2ForCausalLM.from_pretrained(tmp),
                    [9, 10, 11, 12, 13],
                    {"rank": 2, "alpha": 4, "dropout": 0.2},
                )
                params = {n: p for n, p in net.named_parameters() if p.requires_grad}
                opt = torch.optim.AdamW(list(params.values()), lr=0.003)
                sch = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)
                return net, params, opt, sch

            def step(net, opt, sch):
                net.train()
                opt.zero_grad()
                logits, gold = net.answer_logits(ids, mask, labels)
                torch.nn.functional.cross_entropy(logits, gold).backward()
                opt.step()
                sch.step()

            net, params, opt, sch = setup()
            step(net, opt, sch)
            state = Path(tmp) / "progress.pt"
            atomic_save(state, training_state(params, opt, sch))
            step(net, opt, sch)
            restored, rparams, ropt, rsch = setup()
            resume(torch.load(state, weights_only=True), rparams, ropt, rsch)
            step(restored, ropt, rsch)
            self.assertEqual(opt.param_groups[0]["lr"], ropt.param_groups[0]["lr"])
            for name in params:
                torch.testing.assert_close(params[name], rparams[name], rtol=0, atol=0)
            restored.eval()
            expected, _ = restored.answer_logits(ids, mask, labels)
            merged = restored.export().eval()
            path = Path(tmp) / "merged"
            merged.save_pretrained(path)
            served = Qwen2ForCausalLM.from_pretrained(path).eval()
            logits = served(ids, attention_mask=mask).logits[:, :-1][labels[:, 1:] != -100]
            torch.testing.assert_close(expected, logits, atol=2e-6, rtol=1e-5)
            self.assertEqual(
                served.lm_head.weight.data_ptr(), served.get_input_embeddings().weight.data_ptr()
            )

    def test_cache_sharing_matches_native_constrained_generation_and_four_token_rollouts(self):
        torch.manual_seed(4)
        model = tiny_model().eval()
        prompts = [[1, 5, 6], [1, 7]]
        codes = [(a, b, 15, d) for a in (9, 10, 11) for b in (12, 13) for d in (16, 17)]
        trie = BeamTrie(codes, "cpu")
        tails = [4, 2]
        for beams in (3, 4):
            actual = beam_batch(model, prompts, trie, tails, 0, beams)
            ids, mask = left_pad(prompts, 0, "cpu")

            def allowed(request, tokens):
                prefix = tuple(tokens[ids.shape[1] :].tolist())
                if len(prefix) >= 4:
                    return [tails[min(len(prefix) - 4, 1)]]
                return sorted({s[len(prefix)] for s in codes if s[: len(prefix)] == prefix})

            config = GenerationConfig(
                num_beams=beams,
                num_return_sequences=beams,
                max_new_tokens=6,
                do_sample=False,
                length_penalty=0.0,
                pad_token_id=0,
                eos_token_id=2,
                bos_token_id=1,
            )
            reference = model.generate(
                ids,
                attention_mask=mask,
                generation_config=config,
                use_model_defaults=False,
                prefix_allowed_tokens_fn=allowed,
            )[:, ids.shape[1] : ids.shape[1] + 4]
            decoded = [trie.leaves[j] for row in actual for j in row]
            self.assertEqual(decoded, [tuple(v) for v in reference.tolist()])
        tree = CatalogTrie(codes, "cpu")
        policy = LastBlockPolicy(model, tree, rank=2, alpha=4)
        rollout = sample_group(policy, prompts, 8, torch.Generator().manual_seed(2), policy.weight, 0)
        self.assertEqual(rollout[3].shape, (2, 8, 4))
        self.assertTrue(all(i in tree.leaf.values() for i in rollout[-1].flatten().tolist()))

    def test_patience_uses_meaningful_ndcg_and_exact_ties_use_hr_then_nll(self):
        scores = [
            {"epoch": e, "product_ndcg10": d, "product_hr10": h, "sid_nll": n}
            for e, d, h, n in [
                (1, 0.1, 0.15, 3),
                (2, 0.10001, 0.16, 2),
                (3, 0.10001, 0.17, 2),
                (4, 0.10001, 0.17, 1),
            ]
        ]
        best, stale = selection(scores, 0.0001)
        self.assertEqual((best["epoch"], stale), (4, 3))
