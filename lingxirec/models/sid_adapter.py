"""Qwen adapter and answer masking for next-product SID supervision on Amazon Industrial."""

import math
from collections.abc import Sequence

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.nn import functional as F

PROJECTIONS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SID_TOKENS = 3
SUFFIX_TOKENS = 2  # The published response template ends with a newline and EOS.
ANSWER_TOKENS = SID_TOKENS + SUFFIX_TOKENS
IGNORE_INDEX = -100


class TiedSidAdapter(nn.Module):
    """Apply LoRA to Qwen and use the same trainable SID rows for history input and next-token output."""

    def __init__(self, model, ids: Sequence[int], cfg):
        super().__init__()
        if model.get_input_embeddings().weight.data_ptr() != model.get_output_embeddings().weight.data_ptr():
            raise ValueError("Expected Qwen tied input and output embeddings")
        self.adapter = get_peft_model(
            model,
            LoraConfig(
                r=cfg["rank"],
                lora_alpha=cfg["alpha"],
                lora_dropout=cfg["dropout"],
                target_modules=PROJECTIONS,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
        table = model.get_input_embeddings().weight
        self.register_buffer("ids", torch.tensor(ids, dtype=torch.long, device=table.device))
        lookup = torch.full((table.shape[0],), -1, dtype=torch.long, device=table.device)
        lookup[self.ids] = torch.arange(len(ids), device=table.device)
        self.register_buffer("lookup", lookup)
        self.sid_rows = nn.Parameter(table.detach().index_select(0, self.ids).float().clone())

    def answer_logits(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return full-vocabulary logits and gold tokens at the shifted, supervised answer positions."""
        model = self.adapter.get_base_model()
        embedded = model.get_input_embeddings()(input_ids)
        row_indices = self.lookup[input_ids]
        sid_embeddings = F.embedding(row_indices.clamp_min(0), self.sid_rows).to(embedded.dtype)
        inputs = torch.where((row_indices >= 0).unsqueeze(-1), sid_embeddings, embedded)
        hidden = model.model(
            inputs_embeds=inputs, attention_mask=attention_mask, use_cache=False
        ).last_hidden_state

        targets = labels[:, 1:]
        active = targets.ne(IGNORE_INDEX)
        answer_states = hidden[:, :-1][active]
        logits = model.lm_head(answer_states)
        sid_logits = F.linear(answer_states, self.sid_rows.to(answer_states.dtype))
        return logits.index_copy(1, self.ids, sid_logits).float(), targets[active]

    def loss_sums(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Sum SID and suffix cross-entropies separately for weighting across microbatches."""
        logits, targets = self.answer_logits(**batch)
        losses = F.cross_entropy(logits, targets, reduction="none")
        sid = self.lookup[targets] >= 0
        return torch.stack((losses.masked_select(sid).sum(), losses.masked_select(~sid).sum()))

    @torch.no_grad()
    def export(self):
        """Merge LoRA and write the learned SID rows into the native shared embedding table."""
        native = self.adapter.merge_and_unload(safe_merge=True)
        table = native.get_input_embeddings().weight
        table.index_copy_(0, self.ids, self.sid_rows.to(table.dtype))
        native.tie_weights()
        native.config.use_cache = True
        return native


def collate(rows: Sequence[torch.Tensor], pad: int, device: torch.device | str) -> dict[str, torch.Tensor]:
    """Right-pad prompt/answer sequences and supervise only the final SID, newline and EOS."""
    width = 8 * math.ceil(max(row.numel() for row in rows) / 8)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, IGNORE_INDEX)
    for i, row in enumerate(rows):
        end = row.numel()
        if end <= ANSWER_TOKENS:
            raise ValueError("A training row needs a prompt before its five-token SID answer")
        ids[i, :end] = row
        mask[i, :end] = 1
        labels[i, end - ANSWER_TOKENS : end] = row[-ANSWER_TOKENS:]
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device), "labels": labels.to(device)}
