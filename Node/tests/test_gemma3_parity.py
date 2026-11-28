"""S25c: Gemma3 family parity — FamilyStageModel vs a full HF Gemma3 reference.

The adversarial family: nested rope parameters, sliding/full attention
alternation (7 layers → 6 sliding + 1 full), scaled embeddings, extra
norms. A seeded tiny Gemma3TextModel is built in-process, manifest-described
by hand (the same fields the exporter records), and stages built from it
must match the reference logits to 1e-3 plus produce identical greedy
streams — including across a stage boundary placed between a sliding and
the full layer.
"""

import torch
from dain_common.schemas import ModelManifest
from transformers.models.gemma3.configuration_gemma3 import Gemma3TextConfig
from transformers.models.gemma3.modeling_gemma3 import Gemma3TextModel

from dain_node.families import rope_theta_from_config, scaling_for_manifest
from dain_node.llm import StageModel

PROMPT_IDS = [79, 115, 115, 105, 112, 33]
STEPS = 5
_LAYERS = 7
_HIDDEN = 64
_HEADS = 4
_KV_HEADS = 2
_HEAD_DIM = _HIDDEN // _HEADS


def tiny_gemma3_config() -> Gemma3TextConfig:
    return Gemma3TextConfig(
        vocab_size=256,
        hidden_size=_HIDDEN,
        intermediate_size=128,
        num_hidden_layers=_LAYERS,
        num_attention_heads=_HEADS,
        num_key_value_heads=_KV_HEADS,
        head_dim=_HEAD_DIM,
        max_position_embeddings=128,
        sliding_window=32,
        tie_word_embeddings=False,
    )


def gemma3_manifest(config: Gemma3TextConfig) -> ModelManifest:
    return ModelManifest(
        model_id="gemma3-tiny-test",
        name="gemma3 tiny parity",
        layers=config.num_hidden_layers,
        hidden=config.hidden_size,
        heads=config.num_attention_heads,
        kv_heads=config.num_key_value_heads,
        intermediate=config.intermediate_size,
        vocab_size=config.vocab_size,
        eos_token_id=2,
        rope_theta=rope_theta_from_config(config),
        dtype="fp32",
        adapter_id="gemma3_text",
        architecture="gemma3_text",
        architecture_config={
            "runtime": "family-stage-v2",
            "hidden_act": getattr(config, "hidden_act", "gelu_pytorch_tanh"),
            "max_position_embeddings": getattr(config, "max_position_embeddings", 128),
            "rms_norm_eps": getattr(config, "rms_norm_eps", 1e-6),
            "rope_scaling": scaling_for_manifest(config),
            "attention_bias": getattr(config, "attention_bias", False),
            "attention_dropout": getattr(config, "attention_dropout", 0.0),
            "mlp_bias": getattr(config, "mlp_bias", False),
            "head_dim": getattr(config, "head_dim", None),
            "tie_word_embeddings": getattr(config, "tie_word_embeddings", False),
            "layer_types": list(getattr(config, "layer_types", [])),
            "sliding_window": getattr(config, "sliding_window", None),
        },
    )


def test_gemma3_single_stage_logits_parity() -> None:
    torch.manual_seed(11)
    config = tiny_gemma3_config()
    reference = Gemma3TextModel(config).eval()
    manifest = gemma3_manifest(config)
    # Exported shards use the family-neutral `model.` prefix; the inner text
    # model has bare names — prefix them the way the exporter remaps them.
    raw = dict(reference.state_dict())
    state = {f"model.{k}": v for k, v in raw.items()}
    # Synthesize lm_head like the exporters do (tied default would omit it,
    # but the explicit False config above keeps the head out of state).
    if "lm_head.weight" not in state and "model.embed_tokens.weight" in state:
        state["lm_head.weight"] = state["model.embed_tokens.weight"].detach().clone()
    stage = StageModel(manifest, 0, manifest.layers - 1, state)
    stage.begin_job()
    with torch.no_grad():
        hidden = stage.next_token_logits_full(PROMPT_IDS)
        out = reference(torch.tensor([PROMPT_IDS])).last_hidden_state
        # Gemma3's norm multiplies by (1 + w), not w — use the reference's
        # own norm module (independent of the stage under test).
        normed = reference.norm(out)
        expected = (normed @ state["lm_head.weight"].t())[:, -1, :]
    max_diff = float((hidden[0] - expected).abs().max())
    assert max_diff < 1e-3, f"gemma3 logits max diff {max_diff}"


def test_gemma3_pipeline_matches_full_reference() -> None:
    torch.manual_seed(11)
    config = tiny_gemma3_config()
    reference = Gemma3TextModel(config).eval()
    manifest = gemma3_manifest(config)
    raw = dict(reference.state_dict())
    state = {f"model.{k}": v for k, v in raw.items()}
    if "lm_head.weight" not in state and "model.embed_tokens.weight" in state:
        state["lm_head.weight"] = state["model.embed_tokens.weight"].detach().clone()
    head_w = state["lm_head.weight"]
    ref_norm = reference.norm

    def _logits(hidden: torch.Tensor) -> torch.Tensor:
        # Same (1 + w) norm convention as the reference (see above).
        normed = ref_norm(hidden)
        return (normed @ head_w.to(hidden.dtype).t())[:, -1, :]

    # Split between layer 4 (sliding) and 5 (full): the boundary crosses types.
    stages = [StageModel(manifest, 0, 4, state), StageModel(manifest, 5, 6, state)]
    for stage in stages:
        stage.begin_job()

    with torch.no_grad():
        expected_tokens = []
        current = list(PROMPT_IDS)
        for _ in range(STEPS):
            out = reference(torch.tensor([current])).last_hidden_state
            token = int(torch.argmax(_logits(out)).item())
            expected_tokens.append(token)
            current.append(token)

    distributed_tokens = []
    hidden = stages[0].forward_ids(PROMPT_IDS)
    for _ in range(STEPS):
        hidden = stages[1].forward_hidden(hidden)
        token = int(torch.argmax(_logits(hidden)).item())
        distributed_tokens.append(token)
        hidden = stages[0].embed_one(token)
    assert distributed_tokens == expected_tokens
