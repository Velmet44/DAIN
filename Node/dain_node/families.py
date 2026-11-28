"""Model-family registry (S25): dense decoder families the node can run.

transformers is pinned exactly (see Node/pyproject.toml); each family
contributes:

* its config class and inner-model class — transformers 5 exposes every
  dense decoder family as ``<Fam>Model`` with the same ``.layers`` /
  ``.rotary_emb`` / ``.norm`` / ``.embed_tokens`` surface —
* manifest ↔ transformers config translation. Rope settings live in the
  transformers 5 ``rope_parameters`` dict; the old flat ``rope_theta``
  config field and constructor kwarg are gone,
* runtime hooks the stage builder consults (embedding scale; rotary and
  norm module classes).

Stages are built from a meta-constructed inner model (a real model context
wires the attention dispatch) and weights are ``assign``-loaded from the
exporters' family-neutral ``model.layers.{i}.*`` shard naming.
"""

from __future__ import annotations

from typing import Any

from transformers.models.gemma3.configuration_gemma3 import Gemma3TextConfig
from transformers.models.gemma3.modeling_gemma3 import (
    Gemma3RMSNorm,
    Gemma3RotaryEmbedding,
    Gemma3TextModel,
)
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import (
    LlamaModel,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)
from transformers.models.mistral.configuration_mistral import MistralConfig
from transformers.models.mistral.modeling_mistral import (
    MistralModel,
    MistralRMSNorm,
    MistralRotaryEmbedding,
)
from transformers.models.phi3.configuration_phi3 import Phi3Config
from transformers.models.phi3.modeling_phi3 import (
    Phi3Model,
    Phi3RMSNorm,
    Phi3RotaryEmbedding,
)
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Model,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
)


def rope_parameters_for(theta: float, rope_scaling: dict[str, Any] | None) -> dict[str, Any]:
    """Build the transformers-5 ``rope_parameters`` dict from DAIN's flat fields.

    ``rope_type`` mirrors the pre-5 layout: the scaling dict's own
    ``rope_type`` when scaling is applied, else ``"default"`` (v5 keeps the
    factor fields on ``config.rope_scaling``). Nested per-type scaling dicts
    are NOT flattened here — they pass through via ``rope_params`` — and any
    other unrecognized shape raises instead of silently degrading.
    """
    if isinstance(rope_scaling, dict) and any(
        isinstance(v, dict) for v in rope_scaling.values()
    ):
        raise ValueError(
            f"nested rope scaling {sorted(rope_scaling)} needs explicit "
            "per-family handling (see RuntimeFamily.rope_params)"
        )
    rope_type = "default"
    if rope_scaling:
        rope_type = rope_scaling.get("rope_type") or "default"
    return {"rope_theta": float(theta), "rope_type": rope_type}


def rope_theta_from_config(config: Any) -> float:
    """Read the rope base frequency from a transformers 5 model config."""
    params = getattr(config, "rope_parameters", None)
    if isinstance(params, dict):
        # Gemma3-style nested rope: per-attention-type dicts; the full
        # attention theta is the representative base frequency.
        full = params.get("full_attention")
        if isinstance(full, dict):
            return float(full.get("rope_theta", 10000.0))
        return float(params.get("rope_theta", 10000.0))
    return float(getattr(config, "rope_theta", 10000.0))


def scaling_for_manifest(config: Any) -> dict[str, Any] | None:
    """Normalize a transformers 5 config's rope scaling for DAIN manifests.

    v5 defaults ``rope_scaling`` to an alias of ``rope_parameters``
    (``{"rope_theta", "rope_type": "default"}``). A manifest records ``None``
    when no scaling is active and the scaling dict otherwise, so downstream
    readers keep the pre-5 meaning of the field.
    """
    scaling = getattr(config, "rope_scaling", None)
    if not isinstance(scaling, dict):
        return None
    if scaling.get("rope_type", "default") == "default" and set(scaling) <= {
        "rope_theta",
        "rope_type",
    }:
        return None
    return dict(scaling)


class RuntimeFamily:
    """One dense decoder family: what the stage builder needs to run it."""

    key: str = ""
    display_name: str = ""
    config_class: Any = None
    model_class: Any = None
    rotary_class: Any = None
    norm_class: Any = None
    # Attention variants this family mixes (Gemma3 alternates sliding/full).
    # Single-type families use `(None,)` and never consult layer types.
    attention_types: tuple = (None,)
    # Sliding-window families need their window on the stage config (mask
    # construction reads it off cfg at stage-build time). Missing window =
    # hard error, never a silent full-attention fallback.
    needs_sliding_window: bool = False

    def rope_params(self, manifest: Any) -> dict[str, Any]:
        """transformers-5 `rope_parameters` for a stage config.

        Flat by default (built from the manifest's theta + scaling); nested
        dicts (Gemma3-style per-type rope) pass through untouched.
        """
        arch: dict[str, Any] = manifest.architecture_config or {}
        rope_scaling = arch.get("rope_scaling")
        if isinstance(rope_scaling, dict) and "full_attention" in rope_scaling:
            return rope_scaling
        return rope_parameters_for(manifest.rope_theta, rope_scaling)

    def stage_config(self, manifest: Any, layer_start: int, layer_end: int) -> Any:
        """Family config for a *stage* (num_hidden_layers = stage width).

        Per-layer config arrays are sliced to the stage's global range so
        attention modules built with stage-local indices still classify
        themselves correctly (Gemma3 sliding vs full).
        """
        arch: dict[str, Any] = manifest.architecture_config or {}
        n_layers = layer_end - layer_start + 1
        rope_params = self.rope_params(manifest)
        # v5 merges `rope_scaling` INTO `rope_parameters`: when the params
        # are already nested per attention type the scaling must not also be
        # passed (it would nest inside itself). Flat families keep the
        # scaling dict, which v5 expects alongside flat params.
        rope_scaling = arch.get("rope_scaling")
        if isinstance(rope_params, dict) and "full_attention" in rope_params:
            rope_scaling = None
        kwargs: dict[str, Any] = {
            "num_hidden_layers": n_layers,
        }
        # Token ids some families need at construction (Phi3 sizes its
        # embedding padding from pad_token_id). Only forwarded when the
        # manifest records them — None would clobber family defaults.
        for _tok_key in ("bos_token_id", "pad_token_id"):
            _tok_val = arch.get(_tok_key)
            if _tok_val is not None:
                kwargs[_tok_key] = _tok_val
        # Sliding-window families need their window on the stage config (mask
        # construction reads it off cfg at stage-build time). A missing
        # window is a hard error, never a silent full-attention fallback.
        if self.needs_sliding_window:
            window = (manifest.architecture_config or {}).get("sliding_window")
            if not isinstance(window, int) or window <= 0:
                raise ValueError(
                    f"family {self.key!r} needs architecture_config.sliding_window "
                    f"(got {window!r})"
                )
            kwargs["sliding_window"] = window
        layer_types = self.layer_types_for(arch, layer_start, layer_end)
        if layer_types is not None:
            kwargs["layer_types"] = layer_types
        cfg = self.config_class(
            vocab_size=manifest.vocab_size,
            hidden_size=manifest.hidden,
            intermediate_size=manifest.intermediate,
            num_attention_heads=manifest.heads,
            num_key_value_heads=manifest.kv_heads,
            hidden_act=arch.get("hidden_act", "silu"),
            max_position_embeddings=arch.get("max_position_embeddings", 2048),
            rms_norm_eps=arch.get("rms_norm_eps", 1e-6),
            rope_parameters=rope_params,
            rope_scaling=rope_scaling,
            attention_bias=arch.get("attention_bias", False),
            attention_dropout=arch.get("attention_dropout", 0.0),
            mlp_bias=arch.get("mlp_bias", False),
            head_dim=arch.get("head_dim"),
            tie_word_embeddings=arch.get("tie_word_embeddings", False),
            **kwargs,
        )
        return cfg

    def layer_types_for(
        self, arch: dict[str, Any], layer_start: int, layer_end: int
    ) -> list[str] | None:
        """Per-layer attention types for a global range, or None (uniform)."""
        return None

    def rotary_embeddings(
        self, rotary: Any, hidden: Any, position_ids: Any, layer_type: str | None
    ) -> Any:
        """Position embeddings for one layer (some families key by type)."""
        return rotary(hidden, position_ids)

    def embed_scale_for(self, manifest: Any) -> float | None:
        """Output multiplier for the embedding table (Gemma-style scaling)."""
        return None


class LlamaFamily(RuntimeFamily):
    key = "llama"
    display_name = "Llama-family (decoder-only)"
    config_class = LlamaConfig
    model_class = LlamaModel
    rotary_class = LlamaRotaryEmbedding
    norm_class = LlamaRMSNorm


class Qwen3Family(RuntimeFamily):
    key = "qwen3"
    display_name = "Qwen3 dense (decoder-only)"
    config_class = Qwen3Config
    model_class = Qwen3Model
    rotary_class = Qwen3RotaryEmbedding
    norm_class = Qwen3RMSNorm


class MistralFamily(RuntimeFamily):
    key = "mistral"
    display_name = "Mistral dense (decoder-only)"
    config_class = MistralConfig
    model_class = MistralModel
    rotary_class = MistralRotaryEmbedding
    norm_class = MistralRMSNorm


class Phi3Family(RuntimeFamily):
    # model_type of Phi-3/Phi-4 dense checkpoints. Fused qkv_proj and
    # gate_up_proj do not match the per-projection storage-INT4 packing
    # filter and stay fp16 — packing stays correct, just less compressed.
    key = "phi3"
    display_name = "Phi-3/Phi-4 dense (decoder-only)"
    config_class = Phi3Config
    model_class = Phi3Model
    rotary_class = Phi3RotaryEmbedding
    norm_class = Phi3RMSNorm


class Gemma3Family(RuntimeFamily):
    # model_type of Gemma3 dense text checkpoints.
    key = "gemma3_text"
    display_name = "Gemma3 dense text tower (decoder-only)"
    config_class = Gemma3TextConfig
    model_class = Gemma3TextModel
    rotary_class = Gemma3RotaryEmbedding
    norm_class = Gemma3RMSNorm
    attention_types = ("sliding_attention", "full_attention")
    # Stage configs must carry the sliding window (mask construction reads
    # it off cfg at stage-build time).
    needs_sliding_window = True

    def layer_types_for(
        self, arch: dict[str, Any], layer_start: int, layer_end: int
    ) -> list[str] | None:
        full = arch.get("layer_types")
        if not isinstance(full, list) or not full:
            # No silent uniform fallback: a typeless Gemma3 stage would run
            # every layer with the wrong mask/rotary.
            raise ValueError(
                "gemma3_text manifests must record architecture_config.layer_types"
            )
        return list(full[layer_start : layer_end + 1])

    def rotary_embeddings(
        self, rotary: Any, hidden: Any, position_ids: Any, layer_type: str | None
    ) -> Any:
        return rotary(hidden, position_ids, layer_type or "full_attention")

    def embed_scale_for(self, manifest: Any) -> float | None:
        # Mirrors Gemma3TextScaledWordEmbedding (hidden**0.5).
        return float(manifest.hidden**0.5)


FAMILIES: dict[str, type[RuntimeFamily]] = {}


def register_family(family: type[RuntimeFamily]) -> None:
    FAMILIES[family.key] = family


register_family(LlamaFamily)
register_family(Qwen3Family)
register_family(MistralFamily)
register_family(Phi3Family)
register_family(Gemma3Family)


def get_family(key: str | None) -> type[RuntimeFamily]:
    """Resolve a manifest ``adapter_id`` to its family (llama = legacy default)."""
    key = key or "llama"
    family = FAMILIES.get(key)
    if family is None:
        raise ValueError(
            f"architecture {key!r} is not supported by this node build. "
            f"Supported: {', '.join(sorted(FAMILIES))}"
        )
    return family
