"""Model export (S4): seeded tiny Llama + real Hugging Face Llama → per-layer
safetensors shards.

`dain-tiny-16L` is a real Llama-family transformer (through transformers'
LlamaForCausalLM) with a byte-level tokenizer, generated deterministically from
a fixed seed. Every node rebuilds identical weights, so the whole distributed
pipeline is hermetic and parity-checkable without network or gated weights
(spec §18 decision; TinyLlama/Qwen run through the same code path on real nodes).

`export_hf_model` adds the real-model path: any decoder checkpoint whose
`model_type` is in the runtime family registry (llama, qwen3, ...) is sharded
the same way, in fp32 or fp16. Its fast tokenizer (`tokenizer.json`) is stored
next to the shards and served by the coordinator; the manifest records the
digest so nodes verify the download (spec §11), plus `adapter_id` and the
normalized architecture config so stages rebuild the right family's modules.
"""

from __future__ import annotations

import hashlib
import os

import torch
from dain_common.model_store import is_safe_model_id, load_manifest  # noqa: F401 (re-exported)
from dain_common.schemas import ModelManifest, ShardRef
from safetensors.torch import save_file
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaForCausalLM

from dain_node.families import (
    FAMILIES,
    rope_parameters_for,
    rope_theta_from_config,
    scaling_for_manifest,
)

DEV_MODEL_ID = "dain-tiny-16L"
DTYPE = torch.float32


def _dtype_for(label: str) -> torch.dtype:
    if label == "fp16":
        return torch.float16
    return torch.float32


def tiny_config(layers: int = 16, hidden: int = 64) -> LlamaConfig:
    return LlamaConfig(
        vocab_size=256,
        hidden_size=hidden,
        intermediate_size=172,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        eos_token_id=0,
        bos_token_id=1,
        tie_word_embeddings=False,
        rope_parameters=rope_parameters_for(10000.0, None),
    )


def _write_shards(
    out_dir: str,
    *,
    model_id: str,
    name: str,
    config: LlamaConfig,
    state: dict[str, torch.Tensor],
    layers_per_shard: int,
    dtype_label: str,
    tokenizer_bytes: bytes | None = None,
    tokenizer_hash: str | None = None,
) -> ModelManifest:
    """Emit per-layer safetensors shards + manifest (+ tokenizer.json)."""
    if not is_safe_model_id(model_id):
        raise ValueError(f"unsafe model id {model_id!r} refused at write time")
    dtype = _dtype_for(dtype_label)
    layers = config.num_hidden_layers
    os.makedirs(out_dir, exist_ok=True)
    model_dir = os.path.join(out_dir, model_id)
    os.makedirs(model_dir, exist_ok=True)

    shards: list[ShardRef] = []
    starts = list(range(0, layers, layers_per_shard))
    for shard_idx, start in enumerate(starts):
        end = min(start + layers_per_shard, layers) - 1
        shard_id = f"layers_{start:02d}_{end:02d}"
        tensors: dict[str, torch.Tensor] = {}
        if shard_idx == 0:
            tensors["model.embed_tokens.weight"] = (
                state["model.embed_tokens.weight"].to(dtype).contiguous()
            )
        for i in range(start, end + 1):
            prefix = f"model.layers.{i}."
            for key, tensor in state.items():
                if key.startswith(prefix):
                    tensors[key] = tensor.to(dtype).contiguous()
        if shard_idx == len(starts) - 1:
            tensors["model.norm.weight"] = state["model.norm.weight"].to(dtype).contiguous()
            tensors["lm_head.weight"] = state["lm_head.weight"].to(dtype).contiguous()

        path = os.path.join(model_dir, f"{shard_id}.safetensors")
        save_file(tensors, path)
        with open(path, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        shards.append(
            ShardRef(
                model_id=model_id,
                shard_id=shard_id,
                content_hash=digest,
                layer_start=start,
                layer_end=end,
                size_bytes=os.path.getsize(path),
            )
        )

    if tokenizer_bytes is not None:
        with open(os.path.join(model_dir, "tokenizer.json"), "wb") as fh:
            fh.write(tokenizer_bytes)

    manifest = ModelManifest(
        model_id=model_id,
        name=name,
        layers=layers,
        hidden=config.hidden_size,
        heads=config.num_attention_heads,
        kv_heads=config.num_key_value_heads,
        intermediate=config.intermediate_size,
        vocab_size=config.vocab_size,
        eos_token_id=config.eos_token_id,
        rope_theta=rope_theta_from_config(config),
        dtype=dtype_label,
        adapter_id=getattr(config, "model_type", None) or "llama",
        architecture=getattr(config, "model_type", None),
        architecture_config={
            "runtime": "family-stage-v2",
            "hidden_act": getattr(config, "hidden_act", "silu"),
            "max_position_embeddings": getattr(config, "max_position_embeddings", 2048),
            "rms_norm_eps": getattr(config, "rms_norm_eps", 1e-6),
            "rope_scaling": scaling_for_manifest(config),
            "attention_bias": getattr(config, "attention_bias", False),
            "attention_dropout": getattr(config, "attention_dropout", 0.0),
            "mlp_bias": getattr(config, "mlp_bias", False),
            "head_dim": getattr(config, "head_dim", None),
            "tie_word_embeddings": getattr(config, "tie_word_embeddings", False),
            "layer_types": getattr(config, "layer_types", None),
            "bos_token_id": getattr(config, "bos_token_id", None),
            "pad_token_id": getattr(config, "pad_token_id", None),
        },
        tokenizer_file="tokenizer.json" if tokenizer_bytes is not None else None,
        tokenizer_hash=tokenizer_hash,
        shards=tuple(shards),
    )
    with open(os.path.join(model_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        fh.write(manifest.model_dump_json(indent=2))
    return manifest


def export_tiny_llama(
    out_dir: str,
    *,
    model_id: str = DEV_MODEL_ID,
    layers: int = 16,
    layers_per_shard: int = 4,
    seed: int = 1,
) -> ModelManifest:
    """Export the seeded model as contiguous per-layer shards + manifest.json."""
    torch.manual_seed(seed)
    config = tiny_config(layers=layers)
    model = LlamaForCausalLM(config)
    model.eval()
    return _write_shards(
        out_dir,
        model_id=model_id,
        name=f"DAIN Tiny Llama ({layers}L, seeded)",
        config=config,
        state=model.state_dict(),
        layers_per_shard=layers_per_shard,
        dtype_label="fp32",
    )


def export_hf_model(
    out_dir: str,
    *,
    model_id: str,
    name: str | None = None,
    hf_name: str | None = None,
    model=None,
    tokenizer: object | None = None,
    layers_per_shard: int = 4,
    dtype: str = "fp16",
) -> ModelManifest:
    """Export a real decoder-only checkpoint to the same shard format.

    Any family in the runtime registry (`dain_node.families.FAMILIES`) is
    accepted — the exporter records `adapter_id` + the normalized
    architecture config, and the stage runner rebuilds that family's own
    modules. Pass `model`/`tokenizer` directly for hermetic tests, or leave
    them None and give `hf_name` to pull both from the Hugging Face Hub
    (or a local directory). The model is sharded in the requested dtype;
    the tokenizer `tokenizer.json` is embedded in the model dir and its
    sha256 recorded in the manifest so nodes verify it.
    """
    if model is None:
        if not hf_name:
            raise ValueError("provide either `model` or `hf_name`")
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(hf_name, torch_dtype=torch.float32)
    model.eval()
    config = model.config
    model_type = getattr(config, "model_type", None)
    if model_type not in FAMILIES:
        raise ValueError(
            f"export_hf_model supports {sorted(FAMILIES)} (got {model_type!r})"
        )

    if tokenizer is None:
        if not hf_name:
            raise ValueError("provide either `tokenizer` or `hf_name`")
        tokenizer = __import__("transformers").AutoTokenizer.from_pretrained(hf_name, use_fast=True)
    tokenizer_bytes = tokenizer.backend_tokenizer.to_str().encode("utf-8")
    tokenizer_hash = hashlib.sha256(tokenizer_bytes).hexdigest()

    state: dict[str, torch.Tensor] = dict(model.state_dict())
    # Wrapper-nested text towers (Gemma3's `model.language_model.*`) are
    # remapped once here onto the family-neutral `model.*` shard naming —
    # same rule as ModelAdapter.normalize_state in model_export.
    if model_type == "gemma3_text":
        _prefix = "model.language_model."
        state = {
            ("model." + k[len(_prefix):] if k.startswith(_prefix) else k): v
            for k, v in state.items()
        }
    # Tied embeddings (Llama 1B/3B tie by default): state_dict holds one shared
    # tensor under both keys, but synthesize a copy defensively so the last
    # shard always carries lm_head.
    if "lm_head.weight" not in state and "model.embed_tokens.weight" in state:
        state["lm_head.weight"] = state["model.embed_tokens.weight"].detach().clone()
    if "lm_head.weight" not in state:
        raise ValueError("checkpoint has no lm_head.weight")

    return _write_shards(
        out_dir,
        model_id=model_id,
        name=name or f"HF {model_id} ({model_type})",
        config=config,
        state=state,
        layers_per_shard=layers_per_shard,
        dtype_label=dtype,
        tokenizer_bytes=tokenizer_bytes,
        tokenizer_hash=tokenizer_hash,
    )
