"""Unit tests for dain_sim.benchmarks pure helpers (no subprocesses)."""

from dain_sim.benchmarks import (
    REF_BATCH8_TOK_PER_S,
    _model_params_b,
    predict_single_stream_ms_per_tok,
)


def test_model_params_known_families() -> None:
    assert _model_params_b("qwen2.5-7b") == 7.6
    assert _model_params_b("Qwen3-32B") == 32.0
    assert _model_params_b("llama-3.2-1b-int4s") == 1.2
    assert _model_params_b("Llama-3.2-3B-Instruct") == 3.2


def test_model_params_dev_model_is_tiny() -> None:
    assert _model_params_b("dain-tiny-16L") < 0.1


def test_predict_reference_point_matches_spec() -> None:
    assert predict_single_stream_ms_per_tok(7.6, 7) == 112.0


def test_predict_scales_with_hops() -> None:
    one_hop = predict_single_stream_ms_per_tok(7.6, 1)
    seven_hops = predict_single_stream_ms_per_tok(7.6, 7)
    assert seven_hops - one_hop == 60.0


def test_predict_scales_with_params() -> None:
    small = predict_single_stream_ms_per_tok(0.02, 1)
    big = predict_single_stream_ms_per_tok(7.6, 1)
    assert 0 < small < big


def test_batch_reference_is_spec_value() -> None:
    assert REF_BATCH8_TOK_PER_S == 1700.0
