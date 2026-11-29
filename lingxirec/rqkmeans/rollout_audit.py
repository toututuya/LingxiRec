"""Compare rollout diversity on identical training requests from the frozen SFT parent."""

import hashlib
import json
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

from lingxirec.io import digest, write_json
from lingxirec.models.grpo import CatalogTrie, LastBlockPolicy, left_pad, sample_group
from lingxirec.rqkmeans.beam import requests
from lingxirec.rqkmeans.dataset import mapping, prepare
from lingxirec.rqkmeans.quantize import CONFIG, RESULTS, RUN
from vendor.minionerec.LogitProcessor import ConstrainedLogitsProcessor


def beam_vocabulary(codes, tok):
    """Build the prefix lookup used by the upstream Qwen constrained logits processor."""
    pad = tok.eos_token_id
    suffix = tok.encode("\n", add_special_tokens=False) + [pad]
    root = tuple(tok.encode("### Response:\n", add_special_tokens=False))
    if len(root) != 3:
        raise ValueError("Expected the upstream Qwen response prefix")
    children = defaultdict(set)
    for code in codes:
        path = code + tuple(suffix)
        for d, token in enumerate(path):
            children[path[:d] if d else root].add(token)
    lookup = {prefix: sorted(values) for prefix, values in children.items()}
    return lookup, root, suffix


def sampled_beams(model, prompts, lookup, leaves, suffix, width, pad):
    """Use the author's non-vLLM beam-sampling settings and prefix processor with the new SID catalog."""
    ids, mask = left_pad(prompts, pad, model.device)
    processor = ConstrainedLogitsProcessor(
        lambda _, prefix: lookup.get(tuple(prefix), []), width, base_model="Qwen2.5", eos_token_id=pad
    )
    depth = len(next(iter(leaves)))
    config = GenerationConfig(
        num_beams=width,
        num_return_sequences=width,
        do_sample=True,
        temperature=1.0,
        top_k=None,
        top_p=None,
        length_penalty=0.0,
        max_new_tokens=depth + len(suffix),
        eos_token_id=pad,
        pad_token_id=pad,
    )
    outputs = model.generate(
        ids,
        attention_mask=mask,
        generation_config=config,
        logits_processor=[processor],
        use_model_defaults=False,
    )
    sequences = outputs[:, ids.shape[1] :].tolist()
    if any(seq[depth:] != suffix or tuple(seq[:depth]) not in leaves for seq in sequences):
        raise ValueError("Beam sampling returned a path outside the catalog")
    return np.array([leaves[tuple(seq[:depth])] for seq in sequences]).reshape(len(prompts), width)


@torch.inference_mode()
def audit():
    seed, rows, batch_size = 7143, 1024, 8
    if torch.cuda.device_count() != 1:
        raise ValueError("Select one GPU for the paired rollout audit")
    device = torch.device("cuda:0")
    set_seed(seed)
    parent = RUN / "sft/seed_42"
    checkpoint = parent / "best"
    manifest = json.loads((parent / "summary.json").read_text())
    catalog, design = mapping()
    folder, meta = prepare("train")
    if (
        manifest["smoke"]
        or manifest["mapping"] != design["downstream_mapping_sha256"]
        or digest(checkpoint / "model.safetensors") != manifest["checkpoint_sha256"]
    ):
        raise ValueError("Verified formal SFT checkpoint required")
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    codes = {item: tuple(tok.convert_tokens_to_ids(sid)) for item, sid in catalog.items()}
    trie = CatalogTrie(codes.values(), device)
    if len(trie.leaf) != len(catalog):
        raise ValueError("Product-level comparison needs an unambiguous SID mapping")
    cfg = json.loads(CONFIG.read_text())["grpo"]
    policy = LastBlockPolicy(model, trie, cfg["lora_rank"], cfg["lora_alpha"])
    pad = tok.eos_token_id
    lookup, root, suffix = beam_vocabulary(trie.leaf, tok)
    prompts, targets = requests(folder, "train")
    indices = np.random.default_rng(seed).choice(len(targets), rows, replace=False)
    selected_hash = hashlib.sha256(np.sort(indices).astype("<i8").tobytes()).hexdigest()
    order = sorted(indices, key=lambda i: len(prompts[i]))
    if any(tuple(prompts[i][-3:]) != root for i in order):
        raise ValueError("Packed training prompt differs from the author response boundary")
    groups, informative = {}, {}
    for width in (8, 16):
        generator = torch.Generator(device=device).manual_seed(seed)
        set_seed(seed)
        for name in ("independent", "sampled_beam"):
            label = f"{name}_{width}"
            hits, distinct = [], []
            for start in range(0, rows, batch_size):
                idx = order[start : start + batch_size]
                batch = [prompts[i] for i in idx]
                gold = np.array([trie.leaf[codes[int(targets[i])]] for i in idx])
                if name == "independent":
                    candidates = (
                        sample_group(policy, batch, width, generator, policy.weight, pad)[-1].cpu().numpy()
                    )
                else:
                    candidates = sampled_beams(model, batch, lookup, trie.leaf, suffix, width, pad)
                hits.extend((candidates == gold[:, None]).sum(axis=1).tolist())
                distinct.extend((1 + np.count_nonzero(np.diff(np.sort(candidates, axis=1)), axis=1)).tolist())
            matches = np.array(hits)
            mixed = (matches > 0) & (matches < width)
            informative[label] = mixed
            groups[label] = {
                "width": width,
                "mean_distinct_products": float(np.mean(distinct)),
                "target_slots": sum(hits),
                "all_miss_groups": int((matches == 0).sum()),
                "all_hit_groups": int((matches == width).sum()),
                "mixed_groups": int(mixed.sum()),
                "mixed_fraction": float(mixed.mean()),
            }
            print(label, groups[label], flush=True)
    comparisons = {}
    for left, right in (
        ("independent_8", "sampled_beam_8"),
        ("independent_16", "sampled_beam_16"),
        ("sampled_beam_8", "sampled_beam_16"),
        ("independent_8", "independent_16"),
    ):
        a, b = informative[left], informative[right]
        comparisons[f"{left}_to_{right}"] = {
            "gained_mixed": int((~a & b).sum()),
            "lost_mixed": int((a & ~b).sum()),
            "delta_fraction": float(b.mean() - a.mean()),
        }
    write_json(
        RESULTS / "grpo/rollout_diagnostic.json",
        {
            "stage": "sampling_only",
            "split": "train",
            "requests": rows,
            "population": len(targets),
            "audit_seed": seed,
            "batch_size": batch_size,
            "train_file_sha256": meta["identity"]["source"],
            "selected_row_indices_sha256": selected_hash,
            "sft_parent_sha256": manifest["checkpoint_sha256"],
            "train_updates": 0,
            "groups": groups,
            "paired_changes": comparisons,
        },
    )


if __name__ == "__main__":
    audit()
