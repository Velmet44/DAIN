"""Compute accounting math (spec §15) — model registry, FLOP estimates, credits.

The coordinator derives FLOPs from these static tables; nodes never self-report
FLOPs (untrusted input, §15/§16). Parameter counts are first-order constants
for the reference models (spec §18) used by scoring, scheduling and the ledger.
"""

from __future__ import annotations

from dataclasses import dataclass

from dain_common.schemas import LedgerEvent, TaskOutcome


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    name: str
    layers: int
    hidden: int
    params_total: float
    params_active: float
    kv_dim: int
    experts: int | None = None


# Reference models (spec §18). Values match Docs/spec.md §9 feasibility notes.
# `dain-tiny-16L` is the hermetic dev model (16 layers, hidden 64, byte-level
# vocab) the simulator partitions across nodes; its parameter count is a
# first-order constant measured from the generated Llama config.
MODELS: dict[str, ModelSpec] = {
    "dain-tiny-16L": ModelSpec(
        model_id="dain-tiny-16L",
        name="DAIN tiny dev model",
        layers=16,
        hidden=64,
        params_total=3.1e5,
        params_active=3.1e5,
        kv_dim=64,
    ),
    "tinyllama-1.1b": ModelSpec(
        model_id="tinyllama-1.1b",
        name="TinyLlama-1.1B",
        layers=22,
        hidden=2048,
        params_total=1.1e9,
        params_active=1.1e9,
        kv_dim=256,
    ),
    "qwen2.5-7b": ModelSpec(
        model_id="qwen2.5-7b",
        name="Qwen2.5-7B-Instruct",
        layers=28,
        hidden=3584,
        params_total=7.6e9,
        params_active=7.6e9,
        kv_dim=512,
    ),
    "qwen3-32b": ModelSpec(
        model_id="qwen3-32b",
        name="Qwen3-32B",
        layers=64,
        hidden=4096,
        params_total=32.8e9,
        params_active=32.8e9,
        kv_dim=1024,
    ),
    "olmoe-1b-7b": ModelSpec(
        model_id="olmoe-1b-7b",
        name="OLMoE-1B-7B",
        layers=16,
        hidden=2048,
        params_total=6.9e9,
        params_active=1.0e9,
        kv_dim=2048,
        experts=64,
    ),
}


def get_model(model_id: str) -> ModelSpec:
    spec = MODELS.get(model_id)
    if spec is None:
        raise KeyError(f"unknown model_id {model_id!r}; known: {sorted(MODELS)}")
    return spec


def flops_per_token(model_id: str) -> float:
    """First-order dense/MoE decode FLOPs: `2 × active parameters × 1 token` (§15)."""
    return 2.0 * get_model(model_id).params_active


def flops_for_stages(model_id: str, n_layers: int, tokens: int) -> float:
    """FLOPs for a contiguous stage of `n_layers` layers over `tokens` tokens.

    Uniform-per-layer approximation: `2 × (active params / L) × n_layers × tokens`.
    MoE routing variance is averaged into `params_active` (per-token expectation).
    """
    spec = get_model(model_id)
    if not 0 < n_layers <= spec.layers:
        raise ValueError(f"n_layers must be in (0, {spec.layers}] for {model_id}")
    if tokens < 0:
        raise ValueError("tokens must be >= 0")
    return 2.0 * (spec.params_active / spec.layers) * n_layers * tokens


def flops_for_manifest(manifest, n_layers: int, tokens: int) -> float:
    """First-order FLOPs for a model with no static registry entry (S25).

    Any exported family lands here: user exports (``qwen3-0.6b-real``) are not
    reference models, so the static table cannot know them. Active parameters
    are derived from the manifest's own materialized shard bytes
    (coordinator-observed, never node-claimed — the §15 trust rule holds):
    fp16/fp32 shards load as-is, storage-INT4 shards expand ~4× to fp16 at
    node load, packed TorchAO INT4 shards hold ~0.5 byte/param.
    """
    if tokens < 0:
        raise ValueError("tokens must be >= 0")
    layers = getattr(manifest, "layers", 0) or 0
    if not 0 < n_layers <= max(layers, n_layers):
        raise ValueError(f"n_layers must be in (0, {layers}]")
    total = float(sum(getattr(s, "size_bytes", 0) for s in manifest.shards))
    if total <= 0:
        raise ValueError("manifest records no shard bytes")
    quant = getattr(manifest, "quantization", None)
    backend = getattr(quant, "backend", "none") if quant is not None else "none"
    if backend == "storage_int4":
        total *= 4.0
    elif getattr(manifest, "format", None) == "torch_pt" and backend not in ("none", None):
        total *= 2.0
    dtype_label = str(getattr(manifest, "dtype", "fp32") or "fp32").lower()
    bytes_per_param = 2.0 if dtype_label in ("fp16", "bf16") else 4.0
    params = total / bytes_per_param
    return 2.0 * (params / max(layers, 1)) * n_layers * tokens


def estimate_prompt_tokens(prompt: str) -> int:
    """Deterministic coordinator-side `tokens_in` estimate for the ledger.

    The coordinator has no tokenizer, so it approximates English text at
    ~4 chars/token (a standard heuristic) with a floor of 1. It is computed
    from the prompt the coordinator itself received — never node-claimed —
    so `tokens_in` stays consistent with the client-visible length check (§15).
    """
    return max(1, (len(prompt) + 3) // 4)


@dataclass(frozen=True)
class CreditWeights:
    """Illustrative defaults (spec §15); the coordinator makes them configurable.

    Calibration note: on qwen2.5-7b the FLOP term contributes ~1.52 credits per
    token (2·7.6e9·1e-10) and the token term 1.0 per token, so the two agree in
    magnitude; the time term adds utilization-weighted wall-clock credit.
    """

    w_tok: float = 1.0
    w_flop: float = 1e-10
    w_time: float = 0.05


OUTCOME_FACTOR: dict[TaskOutcome, float] = {
    TaskOutcome.SUCCESS: 1.0,
    TaskOutcome.RETRIED_AWAY: 0.2,
    TaskOutcome.FAILED: 0.0,
}


def credit(event: LedgerEvent, weights: CreditWeights | None = None) -> float:
    """Credit for one ledger event (spec §15); 0 for FAILED by construction."""
    weights = weights or CreditWeights()
    if event.gpu_util_avg is not None:
        util_factor = event.gpu_util_avg / 100.0
    elif event.cpu_util_avg is not None:
        util_factor = event.cpu_util_avg / 100.0
    else:
        util_factor = 1.0
    base = (
        weights.w_tok * (event.tokens_in + event.tokens_out)
        + weights.w_flop * event.flops_est
        + weights.w_time * event.compute_seconds * util_factor
    )
    return base * OUTCOME_FACTOR[event.outcome]
