import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from lingxirec.models.sid_adapter import TiedSidAdapter, collate


class SidContinuationTests(unittest.TestCase):
    def test_only_the_five_answer_tokens_receive_labels_after_padding(self):
        batch = collate([torch.arange(6), torch.arange(9)], pad=99, device="cpu")
        self.assertEqual(batch["input_ids"].shape, (2, 16))
        self.assertEqual(batch["attention_mask"].sum(1).tolist(), [6, 9])
        self.assertEqual(batch["labels"][0].tolist(), [-100, 1, 2, 3, 4, 5] + [-100] * 10)
        self.assertEqual(batch["labels"][1].tolist(), [-100] * 4 + [4, 5, 6, 7, 8] + [-100] * 7)
        with self.assertRaisesRegex(ValueError, "prompt"):
            collate([torch.arange(5)], pad=99, device="cpu")

    def test_export_matches_tied_input_and_output_after_real_gradients(self):
        torch.manual_seed(42)
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=28,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                tie_word_embeddings=True,
            )
        )
        net = TiedSidAdapter(model, [9, 10, 11, 12], {"rank": 3, "alpha": 6, "dropout": 0.0})
        batch = collate(
            [torch.tensor([1, 9, 7, 10, 11, 12, 6, 2]), torch.tensor([1, 12, 9, 10, 11, 6, 2])], 0, "cpu"
        )
        net.eval()
        opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=0.01)
        loss = net.loss_sums(batch).sum()
        loss.backward()
        self.assertGreater(float(net.sid_rows.grad.norm()), 0)
        self.assertTrue(
            any(
                p.grad is not None and p.grad.norm() > 0
                for name, p in net.named_parameters()
                if "lora_B" in name
            )
        )
        opt.step()
        expected, targets = net.answer_logits(**batch)
        merged = net.export().eval()
        native = merged(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1]
        native = native[batch["labels"][:, 1:] != -100]
        self.assertEqual(len(targets), 10)
        self.assertEqual(
            merged.get_input_embeddings().weight.data_ptr(), merged.get_output_embeddings().weight.data_ptr()
        )
        torch.testing.assert_close(expected, native, atol=2e-6, rtol=1e-5)
