import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from lingxirec.checkpoints import FILES, model_identity
from lingxirec.data.packing import PackedExamples
from lingxirec.training.sft import response_loss


class IndustrialTrainingTests(unittest.TestCase):
    def test_length_grouped_sampler_can_iterate_the_entire_dataset(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rows.npz"
            np.savez(path, ids=[9, 1, 2, 3, 4], offsets=[0, 2, 5], prefixes=[1, 2])
            data = PackedExamples(path)
            self.assertEqual([r["labels"] for r in data], [[-100, 1], [-100, -100, 4]])
            self.assertEqual(data[-1], data[1])
            with self.assertRaises(IndexError):
                data[len(data)]

    def test_response_loss_and_accumulated_gradients_match_standard_causal_lm(self):
        torch.manual_seed(42)
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=40,
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                tie_word_embeddings=True,
            )
        ).eval()
        batch = {
            "input_ids": torch.tensor([[1, 3, 20, 22, 2, 0], [7, 9, 8, 21, 4, 2]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]]),
            "labels": torch.tensor([[-100, -100, 20, 22, 2, -100], [-100, -100, -100, -100, 4, 2]]),
        }
        reference = model(**batch, use_cache=False).loss
        reference.backward()
        gradients = [p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        total = batch["labels"].ne(-100).sum()
        parts = [response_loss(model, {k: v[i : i + 1] for k, v in batch.items()}, total) for i in range(2)]
        torch.testing.assert_close(sum(parts), reference)
        for loss in parts:
            loss.backward()
        for param, expected in zip(model.parameters(), gradients, strict=True):
            torch.testing.assert_close(param.grad, expected, atol=1e-6, rtol=1e-5)

    def test_trained_checkpoint_attribution_is_bound_to_weight_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in FILES:
                (folder / name).write_bytes(b"test fixture")
            sha = hashlib.sha256(b"test fixture").hexdigest()
            marker = {
                "checkpoint_sha256": sha,
                "base_id": "fixture",
                "base_revision": "abc",
                "selected_step": 3,
                "smoke": True,
            }
            (folder / "lingxi_training.json").write_text(json.dumps(marker))
            self.assertEqual(model_identity(folder)["model_revision"], f"lingxirec-sft-{sha}")
            (folder / "model.safetensors").write_bytes(b"different weights")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                model_identity(folder)
