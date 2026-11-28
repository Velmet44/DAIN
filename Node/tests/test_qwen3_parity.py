"""S25b: Qwen3 family parity — FamilyStageModel vs a full HF Qwen3 reference.

Hermetic like the Llama parity tests: a seeded tiny Qwen3 (explicit
head_dim so the stage rebuild matches the reference exactly) is instant-
iated in-process, its state dict is manifest-described by hand (the same
fields the exporter records), and stages built from it must match the
reference logits to 1e-3 plus produce identical greedy streams.
"""

import torch
from dain_common.schemas import ModelManifest
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from dain_node.families import rope_theta_from_config, scaling_for_manifest
from dain_node.llm import StageModel

PROMPT_IDS = [79, 115, 115, 105, 112, 33]
STEPS = 6
_LAYERS = 4
_HIDDEN = 64
_HEADS = 4
_KV_HEADS = 2
_HEAD_DIM = _HIDDEN // _HEADS


def tiny_qwen3_config() -> Qwen3Config:
    # Explicit head_dim: real Qwen3 checkpoints record theirs in the
    # manifest (128 for production sizes); the synthetic tiny config must
    # record a consistent value the same way.
    return Qwen3Config(
        vocab_size=256,
        hidden_size=_HIDDEN,
        intermediate_size=128,
        num_hidden_layers=_LAYERS,
        num_attention_heads=_HEADS,
        num_key_value_heads=_KV_HEADS,
        head_dim=_HEAD_DIM,
        max_position_embeddings=128,
        eos_token_id=0,
        bos_token_id=1,
        tie_word_embeddings=False,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
    )


def qwen3_manifest(config: Qwen3Config) -> ModelManifest:
    return ModelManifest(
        model_id="qwen3-tiny-test",
        name="qwen3 tiny parity",
        layers=config.num_hidden_layers,
        hidden=config.hidden_size,
        heads=config.num_attention_heads,
        kv_heads=config.num_key_value_heads,
        intermediate=config.intermediate_size,
        vocab_size=config.vocab_size,
        eos_token_id=config.eos_token_id,
        rope_theta=rope_theta_from_config(config),
        dtype="fp32",
        adapter_id="qwen3",
        architecture="qwen3",
        architecture_config={
            "runtime": "family-stage-v2",
            "hidden_act": getattr(config, "hidden_act", "silu"),
            "max_position_embeddings": getattr(config, "max_position_embeddings", 128),
            "rms_norm_eps": getattr(config, "rms_norm_eps", 1e-6),
            "rope_scaling": scaling_for_manifest(config),
            "attention_bias": getattr(config, "attention_bias", False),
            "attention_dropout": getattr(config, "attention_dropout", 0.0),
            "mlp_bias": getattr(config, "mlp_bias", False),
            "head_dim": getattr(config, "head_dim", None),
            "tie_word_embeddings": getattr(config, "tie_word_embeddings", False),
        },
    )


def test_qwen3_single_stage_logits_parity() -> None:
    torch.manual_seed(7)
    config = tiny_qwen3_config()
    reference = Qwen3ForCausalLM(config).eval()
    manifest = qwen3_manifest(config)
    state = dict(reference.state_dict())
    stage = StageModel(manifest, 0, manifest.layers - 1, state)
    stage.begin_job()
    with torch.no_grad():
        ours = stage.next_token_logits_full(PROMPT_IDS)
        expected = reference(torch.tensor([PROMPT_IDS])).logits[0, -1, :]
    max_diff = float((ours[0] - expected).abs().max())
    assert max_diff < 1e-3, f"qwen3 logits max diff {max_diff}"


def test_qwen3_pipeline_matches_full_reference() -> None:
    torch.manual_seed(7)
    config = tiny_qwen3_config()
    reference = Qwen3ForCausalLM(config).eval()
    manifest = qwen3_manifest(config)
    state = dict(reference.state_dict())
    stages = [
        StageModel(manifest, 0, 1, state),
        StageModel(manifest, 2, 3, state),
    ]
    for stage in stages:
        stage.begin_job()
    with torch.no_grad():
        expected_tokens = []
        current = list(PROMPT_IDS)
        for _ in range(STEPS):
            logits = reference(torch.tensor([current])).logits[0, -1, :]
            token = int(torch.argmax(logits).item())
            expected_tokens.append(token)
            current.append(token)
    distributed_tokens = []
    hidden = stages[0].forward_ids(PROMPT_IDS)
    for _ in range(STEPS):
        hidden = stages[1].forward_hidden(hidden)
        logits = stages[1].logits_from(hidden)[0, -1, :]
        token = int(torch.argmax(logits).item())
        distributed_tokens.append(token)
        hidden = stages[0].embed_one(token)
    assert distributed_tokens == expected_tokens
