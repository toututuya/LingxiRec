"""Fetch and identify the published and independently trained Industrial checkpoints."""

import json

from lingxirec.io import digest
from lingxirec.paths import ROOT

REVISION = "365a03fc6601ed36abd69cc9a0a59025a3d31cdc"
WEIGHTS = "57531f3d80db89634368829980fbf077938e55a2c5c3f028d943e31e0bf86b55"
ASSETS = ROOT / "runs/assets"
MODEL = ASSETS / "Industrial_ckpt"
FILES = (
    "model.safetensors",
    "config.json",
    "generation_config.json",
    "added_tokens.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "merges.txt",
    "vocab.json",
)


def verify_model(folder, expected_sha=WEIGHTS):
    missing = [name for name in FILES if not (folder / name).is_file()]
    if missing:
        raise ValueError(f"Incomplete model in {folder}. Missing files: {missing}")
    if digest(folder / "model.safetensors") != expected_sha:
        raise ValueError(f"Checkpoint SHA-256 mismatch in {folder}")


def model_identity(folder):
    marker = folder / "lingxi_training.json"
    if not marker.is_file():
        verify_model(folder)
        return {"model_revision": REVISION}
    trained = json.loads(marker.read_text())
    weight_sha = trained["checkpoint_sha256"]
    verify_model(folder, weight_sha)
    stage = trained.get("training_stage", "sft")
    if stage not in {"sft", "grpo", "sid_sft"}:
        raise ValueError(f"Unknown training stage {stage}")
    return {
        "model_revision": f"lingxirec-{stage}-{weight_sha}",
        **({"parent_sft_sha256": trained["parent_sft_sha256"]} if stage in {"grpo", "sid_sft"} else {}),
        "base_model": trained["base_id"],
        "base_revision": trained["base_revision"],
        "training_selected_step": trained["selected_step"],
        "training_smoke": trained["smoke"],
    }


def fetch():
    from huggingface_hub import snapshot_download

    snapshot_download(
        "kkknight/MiniOneRec",
        revision=REVISION,
        local_dir=ASSETS,
        allow_patterns=["Industrial_ckpt/" + name for name in FILES],
        max_workers=4,
    )
    verify_model(MODEL)
    print(MODEL)
