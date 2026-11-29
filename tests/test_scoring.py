"""Item-level scoring regressions on a catalog with two products sharing a generated SID."""

import json
import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from lingxirec.data.catalog import train_counts
from lingxirec.evaluation.ranking import score, tally


class IndustrialScoringTest(unittest.TestCase):
    def setUp(self):
        self.catalog = {0: "A", 1: "A", 2: "B", 3: "C"}
        self.freq = Counter({0: 7, 2: 4, 1: 1})
        self.rows = [
            {"user_id": "u", "item_id": "1", "item_sid": "A", "history_sids": ["C"], "previous_item": 3},
            {"user_id": "v", "item_id": "2", "item_sid": "B", "history_sids": ["A"], "previous_item": 0},
        ]
        self.predictions = [
            {
                "input": "given the following chronological interaction history: C",
                "output": "A\n",
                "predict": ["invalid", "A", "B"],
            },
            {
                "input": "given the following chronological interaction history: A",
                "output": "B\n",
                "predict": ["C", "B", "B"],
            },
        ]

    def test_item_collision_and_invalid_rank_slots(self):
        result = tally(self.rows, self.predictions, self.catalog, self.freq, {}, 3)
        self.assertEqual(result["author_sid"]["3"]["hits"], 2)
        self.assertEqual(result["actual_item"]["3"]["hits"], 1)
        self.assertAlmostEqual(result["actual_item"]["3"]["ndcg"], 1 / (2 * math.log2(3)))
        self.assertEqual(result["invalid_slots"], 1)
        self.assertEqual(result["duplicate_slots"], 1)
        self.assertEqual(result["sid_hits_lost_to_item_resolution_at_beam_width"], 1)
        self.assertEqual(result["train_popularity_item"]["3"]["hits"], 2)

    def test_validation_selection_does_not_read_heldout_requests(self):
        with tempfile.TemporaryDirectory() as temp:
            predictions = Path(temp) / "predictions.json"
            predictions.write_text(json.dumps(self.predictions), encoding="utf8")
            with (
                patch("lingxirec.evaluation.ranking.load_catalog", return_value=self.catalog),
                patch("lingxirec.evaluation.ranking.read_split", return_value=self.rows) as read,
                patch("lingxirec.evaluation.ranking.digest", return_value="fixture"),
            ):
                result = score("valid", predictions, 3, isolate_validation=True)
        self.assertEqual([call.args[0] for call in read.call_args_list], ["train", "valid"])
        self.assertEqual(set(result["split_sha256"]), {"train", "valid"})

    def test_split_order_and_denominator(self):
        for wrong in [self.predictions[::-1], self.predictions[:1]]:
            with self.assertRaises(ValueError):
                tally(self.rows, wrong, self.catalog, self.freq, {}, 3)

    def test_train_only_transitions_and_popularity_backoff(self):
        train = [
            {"previous_item": None, "item_id": 0},
            {"previous_item": None, "item_id": 0},
            {"previous_item": 3, "item_id": 1},
            {"previous_item": None, "item_id": 2},
        ]
        freq, transitions = train_counts(train)
        result = tally(self.rows, self.predictions, self.catalog, freq, transitions, 3)
        self.assertEqual(result["train_popularity_item"]["1"]["hits"], 0)
        self.assertEqual(result["train_last_item_transition"]["1"]["hits"], 1)
        self.assertEqual(result["train_last_item_transition"]["3"]["hits"], 2)


class ConstrainedDecodingTest(unittest.TestCase):
    def test_serving_beam_scores_ignore_model_specific_generation_defaults(self):
        import torch
        from transformers import GenerationConfig, LogitsProcessorList, Qwen2Config, Qwen2ForCausalLM

        from vendor.minionerec.evaluate import generate_sid_beams

        torch.manual_seed(19)
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=24,
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                eos_token_id=22,
                pad_token_id=23,
                tie_word_embeddings=True,
            )
        ).eval()
        ids = torch.tensor([[3, 3, 3]])
        opts = GenerationConfig(
            num_beams=3,
            num_return_sequences=3,
            length_penalty=0.0,
            max_new_tokens=2,
            eos_token_id=22,
            pad_token_id=23,
            top_k=None,
            top_p=None,
        )

        def generate():
            return generate_sid_beams(model, ids, torch.ones_like(ids), opts, LogitsProcessorList())

        published = generate()
        model.generation_config.do_sample = True
        model.generation_config.repetition_penalty = 1.1
        model.generation_config.temperature = 0.7
        fine_tuned = generate()
        torch.testing.assert_close(fine_tuned.sequences, published.sequences, rtol=0, atol=0)
        torch.testing.assert_close(fine_tuned.sequences_scores, published.sequences_scores, rtol=0, atol=0)

    def test_separate_request_prefixes_and_eos_fallback(self):
        import torch

        from vendor.minionerec.LogitProcessor import ConstrainedLogitsProcessor

        calls = []

        def allowed(request, prefix):
            calls.append((request, prefix))
            return [1, 3] if request == 0 else []

        processor = ConstrainedLogitsProcessor(allowed, num_beams=2, base_model="qwen", eos_token_id=4)
        ids = torch.arange(16).view(4, 4)
        scores = torch.arange(20, dtype=torch.float32).view(4, 5)
        with self.assertWarns(UserWarning):
            first = processor(ids, scores)
        self.assertEqual(calls, [(0, [1, 2, 3]), (0, [5, 6, 7]), (1, [9, 10, 11]), (1, [13, 14, 15])])
        reference = torch.full_like(scores, float("-inf"))
        logp = scores.log_softmax(dim=-1)
        reference[:2, [1, 3]] = logp[:2, [1, 3]]
        reference[2:, 4] = logp[2:, 4]
        torch.testing.assert_close(first, reference, rtol=0, atol=0)
        calls.clear()
        with self.assertWarns(UserWarning):
            processor(ids, scores)
        self.assertEqual(calls, [(0, [3]), (0, [7]), (1, [11]), (1, [15])])


if __name__ == "__main__":
    unittest.main()
