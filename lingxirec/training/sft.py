"""Single-GPU full-parameter SFT of general-purpose Qwen on the three Industrial tasks."""

import argparse
import json
import math
import re
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from filelock import FileLock
from torch.utils.data import Subset
from transformers import (
    AutoModelForCausalLM,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from lingxirec.data.packing import (
    BASE,
    BASE_ID,
    BASE_REVISION,
    BASE_SHA256,
    SEED,
    PackedExamples,
    make_tokenizer,
    prepare,
)
from lingxirec.io import digest, write_json
from lingxirec.paths import ROOT


def response_loss(model, inputs, token_count=None):
    """Full-vocabulary causal CE at response positions, including the terminal newline and EOS."""
    labels = inputs["labels"][:, 1:]
    active = labels.ne(-100)
    hidden = model.model(
        input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False
    ).last_hidden_state
    logits = model.lm_head(hidden[:, :-1][active])
    targets = labels[active]
    loss = F.cross_entropy(logits.float(), targets, reduction="sum")
    return loss / (targets.numel() if token_count is None else token_count)


class ResponseTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss = response_loss(model, inputs, num_items_in_batch)
        return (loss, {"loss": loss}) if return_outputs else loss


class CheckLastStep(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == state.max_steps:
            control.should_evaluate = True
            control.should_save = True
        return control


def train(args):
    cfg = json.loads(args.config.read_text())
    micro = args.micro_batch or cfg["micro_batch"]
    effective = cfg["effective_batch"]
    if cfg["seed"] != SEED or cfg["epochs"] != 1 or micro < 1 or effective % micro:
        raise ValueError("Expected one seed-42 epoch and an effective batch divisible by the microbatch")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Select one BF16-capable GPU with CUDA_VISIBLE_DEVICES")
    if digest(BASE / "model.safetensors") != BASE_SHA256:
        raise ValueError("Training requires the pinned general-purpose Qwen checkpoint")
    cache = prepare()
    data = json.loads((cache / "manifest.json").read_text())
    training = PackedExamples(cache / "train.npz")
    validation = PackedExamples(cache / "valid.npz")
    if args.smoke:
        longest = np.argsort(np.diff(training.offsets), kind="stable")[-micro:]
        sample = np.random.default_rng(SEED).permutation(len(training))
        rows = list(dict.fromkeys([*longest.tolist(), *sample.tolist()]))[: 2 * effective]
        training = Subset(training, rows)
        validation = Subset(validation, range(min(64, len(validation))))
    steps = math.ceil(len(training) / effective)
    interval = max(1, math.ceil(steps / cfg["validation_checks_per_epoch"]))
    out = args.out
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    previous = get_last_checkpoint(str(checkpoints))
    design = {
        "base_id": BASE_ID,
        "base_revision": BASE_REVISION,
        "base_weights_sha256": BASE_SHA256,
        "input_fingerprint": data["fingerprint"],
        "config": cfg,
        "micro_batch": micro,
        "training_examples": len(training),
        "validation_examples": len(validation),
        "smoke": args.smoke,
        "optimizer_steps": steps,
        "validation_interval": interval,
    }
    design_path = out / "design.json"
    if design_path.exists():
        saved = json.loads(design_path.read_text())
        previous_input = saved["input_fingerprint"]
        if previous_input != design["input_fingerprint"] and re.fullmatch("[0-9a-f]{64}", previous_input):
            # Moving the packing module changes its source hash. Reuse an existing run
            # identity only when both packed splits and their source data are identical.
            previous_manifest = cache.parent / previous_input[:16] / "manifest.json"
            if previous_manifest.is_file():
                original = json.loads(previous_manifest.read_text())
                same_inputs = all(
                    original[key] == data[key] for key in ("base_revision", "data_sha256", "packed_sha256")
                )
                if original["fingerprint"] == previous_input and same_inputs:
                    design["input_fingerprint"] = previous_input
        if saved != design:
            raise ValueError("Different training design already present in this output directory")
    best = out / "best"
    if best.exists():
        result = json.loads((best / "lingxi_training.json").read_text())
        if digest(best / "model.safetensors") != result["checkpoint_sha256"]:
            raise ValueError("Saved trained checkpoint hash mismatch")
        write_json(out / "summary.json", result)
        print("Completed checkpoint verified", result["checkpoint_sha256"], flush=True)
        return
    if previous and not args.resume:
        raise ValueError("An intermediate checkpoint exists. Pass --resume to continue it")
    write_json(design_path, design)
    set_seed(SEED)
    tokenizer = make_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    probe = model.model.layers[-1].self_attn.q_proj.weight.detach().float().cpu().clone()
    options = TrainingArguments(
        output_dir=str(checkpoints),
        seed=SEED,
        data_seed=SEED,
        num_train_epochs=1,
        per_device_train_batch_size=micro,
        per_device_eval_batch_size=micro,
        gradient_accumulation_steps=effective // micro,
        learning_rate=cfg["learning_rate"],
        warmup_ratio=cfg["warmup_ratio"],
        lr_scheduler_type="cosine",
        max_grad_norm=cfg["max_grad_norm"],
        weight_decay=cfg["weight_decay"],
        optim="adamw_torch_fused",
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        group_by_length=True,
        eval_strategy="steps",
        eval_steps=interval,
        save_strategy="steps",
        save_steps=interval,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        logging_steps=1 if args.smoke else 5,
        report_to=[],
        disable_tqdm=True,
        remove_unused_columns=False,
        label_names=["labels"],
    )
    trainer = ResponseTrainer(
        model=model,
        args=options,
        train_dataset=training,
        eval_dataset=validation,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, pad_to_multiple_of=8),
        callbacks=[CheckLastStep()],
    )
    # Trainer supplies the number of target tokens in the entire accumulation window.
    trainer.model_accepts_loss_kwargs = True
    initial_path = out / "initial_validation.json"
    if not previous or not initial_path.exists():
        write_json(initial_path, trainer.evaluate(metric_key_prefix="initial"))
    initial_loss = json.loads(initial_path.read_text())["initial_loss"]
    print("Starting SFT", json.dumps(design), "initial validation NLL", initial_loss, flush=True)
    run = trainer.train(resume_from_checkpoint=previous if args.resume else None)
    state = trainer.state
    if state.global_step != steps or not state.best_model_checkpoint:
        raise RuntimeError("The full planned training or validation selection did not finish")
    selected_step = int(re.search(r"checkpoint-(\d+)$", state.best_model_checkpoint)[1])
    delta = model.model.layers[-1].self_attn.q_proj.weight.detach().float().cpu() - probe
    if not torch.isfinite(delta).all() or not torch.count_nonzero(delta):
        raise RuntimeError("No finite update to the probed transformer weight")
    model.config.use_cache = True
    tokenizer.padding_side = "left"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp) / "best"
        model.save_pretrained(folder, safe_serialization=True, max_shard_size="5GB")
        tokenizer.save_pretrained(folder)
        summary = {
            **design,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "max_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "updates_completed": state.global_step,
            "selected_step": selected_step,
            "initial_validation_nll": initial_loss,
            "best_validation_nll": state.best_metric,
            "validation": [
                {"step": h["step"], "nll": h["eval_loss"]} for h in state.log_history if "eval_loss" in h
            ],
            "training": run.metrics,
            "probe": {
                "name": "last_layer.self_attn.q_proj.weight",
                "changed": int(delta.count_nonzero()),
                "elements": delta.numel(),
                "l2_delta": float(delta.norm()),
            },
            "checkpoint_sha256": digest(folder / "model.safetensors"),
        }
        write_json(folder / "lingxi_training.json", summary)
        folder.rename(best)
    write_json(out / "summary.json", summary)
    print("Selected step", selected_step, "validation NLL", state.best_metric, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/industrial_sft.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--micro-batch", type=int, help="Physical batch; effective batch stays fixed")
    parser.add_argument(
        "--smoke", action="store_true", help="Two updates including the longest training rows"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    args.out = args.out or ROOT / "runs" / ("industrial-sft-smoke" if args.smoke else "industrial-sft")
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.out / ".train.lock"), timeout=0):
        train(args)


if __name__ == "__main__":
    main()
