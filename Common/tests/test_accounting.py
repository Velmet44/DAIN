"""S1 checkpoint: accounting math goldens (spec §15)."""

import pytest

from dain_common import (
    MODELS,
    CreditWeights,
    LedgerEvent,
    TaskOutcome,
    credit,
    estimate_prompt_tokens,
    flops_for_manifest,
    flops_for_stages,
    flops_per_token,
    get_model,
)


def event(**overrides) -> LedgerEvent:
    values = {
        "node_id": "node-alpha",
        "job_id": "job-0001",
        "model_id": "qwen2.5-7b",
        "stage_idx": 3,
        "attempt": 0,
        "partition_id": "layers_12_18",
        "tokens_in": 100,
        "tokens_out": 50,
        "flops_est": 3.8e11,
        "compute_seconds": 2.0,
        "gpu_util_avg": 50.0,
        "outcome": TaskOutcome.SUCCESS,
        "ts": 1.75e9,
    }
    values.update(overrides)
    return LedgerEvent(**values)


# -- model registry goldens (values match Docs/spec.md §9/§18) -----------------


def test_model_registry_reference_models() -> None:
    assert set(MODELS) == {
        "dain-tiny-16L",
        "tinyllama-1.1b",
        "qwen2.5-7b",
        "qwen3-32b",
        "olmoe-1b-7b",
    }
    dev = MODELS["dain-tiny-16L"]
    assert dev.layers == 16
    assert dev.experts is None  # dense dev model
    olmoe = MODELS["olmoe-1b-7b"]
    assert olmoe.experts == 64
    assert olmoe.params_active < olmoe.params_total  # MoE: sparse activation


def test_flops_per_token_golden() -> None:
    assert flops_per_token("tinyllama-1.1b") == pytest.approx(2.2e9)
    assert flops_per_token("qwen2.5-7b") == pytest.approx(1.52e10)
    assert flops_per_token("qwen3-32b") == pytest.approx(6.56e10)
    assert flops_per_token("olmoe-1b-7b") == pytest.approx(2.0e9)  # active params only


def test_flops_for_stages_golden() -> None:
    # 2 × (7.6e9 / 28) × 7 layers × 100 tokens = 3.8e11
    assert flops_for_stages("qwen2.5-7b", n_layers=7, tokens=100) == pytest.approx(3.8e11)
    # Whole model must equal the per-token estimate × tokens
    whole = flops_for_stages("qwen2.5-7b", n_layers=28, tokens=1000)
    assert whole == pytest.approx(flops_per_token("qwen2.5-7b") * 1000)


def test_flops_for_stages_rejects_bad_layer_count() -> None:
    with pytest.raises(ValueError):
        flops_for_stages("qwen2.5-7b", n_layers=0, tokens=10)
    with pytest.raises(ValueError):
        flops_for_stages("qwen2.5-7b", n_layers=29, tokens=10)


def test_unknown_model_raises_keyerror() -> None:
    with pytest.raises(KeyError):
        get_model("gpt-99")


def _fake_manifest(**overrides):
    from dain_common.schemas import ModelManifest, ShardRef

    shards = (
        ShardRef(
            model_id="qwen3-0.6b-real",
            shard_id="layers_00_06",
            content_hash="0" * 64,
            layer_start=0,
            layer_end=6,
            size_bytes=500_000_000,
        ),
        ShardRef(
            model_id="qwen3-0.6b-real",
            shard_id="layers_07_13",
            content_hash="1" * 64,
            layer_start=7,
            layer_end=13,
            size_bytes=200_000_000,
        ),
    )
    values = {
        "model_id": "qwen3-0.6b-real",
        "name": "qwen3 test",
        "layers": 28,
        "hidden": 1024,
        "heads": 16,
        "kv_heads": 8,
        "intermediate": 3072,
        "vocab_size": 151936,
        "eos_token_id": 151645,
        "dtype": "fp16",
        "shards": shards,
    }
    values.update(overrides)
    return ModelManifest(**values)


def test_flops_for_manifest_derives_from_shard_bytes() -> None:
    # S25: user exports are not registry models — FLOPs come from the
    # manifest's own materialized bytes: (500MB + 200MB) fp16 = 350M params;
    # 2 × (350M / 28) × 7 layers × 100 tokens = 1.75e10.
    manifest = _fake_manifest()
    assert flops_for_manifest(manifest, n_layers=7, tokens=100) == pytest.approx(1.75e10)
    whole = flops_for_manifest(manifest, n_layers=28, tokens=1000)
    assert whole == pytest.approx(2.0 * 350e6 * 1000)


def test_flops_for_manifest_storage_int4_expands() -> None:
    from dain_common.schemas import QuantizationSpec

    manifest = _fake_manifest(
        format="safetensors",
        quantization=QuantizationSpec(
            backend="storage_int4",
            scheme="int4_storage",
            bits=4,
            group_size=128,
            activation_dtype="fp16",
            packing_version="1",
            quantizer_version="dain-storage-int4-1",
            coverage="selected",
            packing_layout="storage",
        )
    )
    # Packed bytes expand ~4× to fp16 at load: 700MB → 2.8GB → 1.4B params.
    assert flops_for_manifest(manifest, n_layers=28, tokens=10) == pytest.approx(
        2.0 * 1.4e9 * 10
    )


def test_flops_for_manifest_rejects_empty() -> None:
    manifest = _fake_manifest(shards=())
    with pytest.raises(ValueError):
        flops_for_manifest(manifest, n_layers=7, tokens=100)


def test_prompt_token_estimate_golden() -> None:
    # ~4 chars per token, floor of 1 (coordinator-side tokens_in, spec §15).
    assert estimate_prompt_tokens("") == 1
    assert estimate_prompt_tokens("abcd") == 1
    assert estimate_prompt_tokens("abcdefgh") == 2
    assert estimate_prompt_tokens("Once upon a time") == 4  # 16 chars → 4 tokens
    assert estimate_prompt_tokens("a" * 100) == 25


# -- credit function (spec §15) -------------------------------------------------


def test_credit_golden_success() -> None:
    # 1.0 × 150 + 1e-10 × 3.8e11 + 0.05 × 2.0 × 0.5 = 150 + 38 + 0.05 = 188.05
    assert credit(event()) == pytest.approx(188.05, rel=1e-9)


def test_credit_outcome_factors() -> None:
    retried = event(outcome=TaskOutcome.RETRIED_AWAY)
    failed = event(outcome=TaskOutcome.FAILED)
    assert credit(retried) == pytest.approx(188.05 * 0.2, rel=1e-9)
    assert credit(failed) == 0.0


def test_credit_falls_back_to_cpu_util_then_full() -> None:
    cpu_only = event(gpu_util_avg=None, cpu_util_avg=25.0)
    no_telemetry = event(gpu_util_avg=None, cpu_util_avg=None)
    weights = CreditWeights(w_tok=0.0, w_flop=0.0, w_time=1.0)  # isolate the time term
    assert credit(cpu_only, weights) == pytest.approx(2.0 * 0.25, rel=1e-9)
    assert credit(no_telemetry, weights) == pytest.approx(2.0 * 1.0, rel=1e-9)


def test_credit_weights_are_configurable() -> None:
    heavy_tokens = credit(event(), CreditWeights(w_tok=10.0, w_flop=0.0, w_time=0.0))
    assert heavy_tokens == pytest.approx(150.0 * 10.0, rel=1e-9)
