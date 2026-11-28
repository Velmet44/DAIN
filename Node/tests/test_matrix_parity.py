"""S25d: Mistral + Phi3 family parity — near-zero-code proof of the generic path.

Both families reuse the base RuntimeFamily with no overrides (uniform
attention, flat rope, no embedding scale). Seeded tiny configs are built
in-process, manifest-described by hand, and stages built from them must
match the reference logits to 1e-3 plus produce identical greedy streams.
Phi-3's fused qkv_proj / gate_up_proj are exercised as-is (extra coverage
that fused projections load correctly through the generic path).
"""

import torch
from dain_common.schemas import ModelManifest
from transformers.models.mistral.configuration_mistral import MistralConfig
from transformers.models.mistral.modeling_mistral import MistralForCausalLM
from transformers.models.phi3.configuration_phi3 import Phi3Config
from transformers.models.phi3.modeling_phi3 import Phi3ForCausalLM

from dain_node.families import rope_theta_from_config, scaling_for_manifest
from dain_node.llm import StageModel

PROMPT_IDS = [79, 115, 115, 105, 112, 33]
STEPS = 5


def tiny_manifest(config, adapter_id: str, arch: str) -> ModelManifest:
    return ModelManifest(
        model_id=f"{adapter_id}-tiny-test",
        name=f"{adapter_id} tiny parity",
        layers=config.num_hidden_layers,
        hidden=config.hidden_size,
        heads=config.num_attention_heads,
        kv_heads=config.num_key_value_heads,
        intermediate=config.intermediate_size,
        vocab_size=config.vocab_size,
        eos_token_id=getattr(config, "eos_token_id", 0) or 0,
        rope_theta=rope_theta_from_config(config),
        dtype="fp32",
        adapter_id=adapter_id,
        architecture=arch,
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
            "layer_types": getattr(config, "layer_types", None),
            "bos_token_id": getattr(config, "bos_token_id", None),
            "pad_token_id": getattr(config, "pad_token_id", None),
        },
    )


def _check_family(config, model_cls, adapter_id: str, seed: int) -> None:
    torch.manual_seed(seed)
    reference = model_cls(config).eval()
    manifest = tiny_manifest(config, adapter_id, adapter_id)
    # ForCausalLM state dicts already carry the family-neutral `model.`
    # prefix (only bare inner-model states need prefixing, cf. Gemma3).
    state = dict(reference.state_dict())
    if "lm_head.weight" not in state and "model.embed_tokens.weight" in state:
        state["lm_head.weight"] = state["model.embed_tokens.weight"].detach().clone()
    stage = StageModel(manifest, 0, manifest.layers - 1, state)
    stage.begin_job()
    with torch.no_grad():
        got = stage.next_token_logits_full(PROMPT_IDS)
        expected = reference(torch.tensor([PROMPT_IDS])).logits[0, -1, :]
    max_diff = float((got[0] - expected).abs().max())
    assert max_diff < 1e-3, f"{adapter_id} logits max diff {max_diff}"

    # Greedy stream parity through a mid-model split.
    mid = manifest.layers // 2
    a = StageModel(manifest, 0, mid - 1, state)
    b = StageModel(manifest, mid, manifest.layers - 1, state)
    for s in (a, b):
        s.begin_job()
    with torch.no_grad():
        want, cur = [], list(PROMPT_IDS)
        for _ in range(STEPS):
            tok = int(torch.argmax(reference(torch.tensor([cur])).logits[0, -1, :]).item())
            want.append(tok)
            cur.append(tok)
    have = []
    hidden = a.forward_ids(PROMPT_IDS)
    for _ in range(STEPS):
        hidden = b.forward_hidden(hidden)
        tok = int(torch.argmax(b.logits_from(hidden)[0, -1, :]).item())
        have.append(tok)
        hidden = a.embed_one(tok)
    assert have == want, f"{adapter_id} greedy mismatch {have} vs {want}"


def test_mistral_parity() -> None:
    config = MistralConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    _check_family(config, MistralForCausalLM, "mistral", seed=21)


def test_phi3_parity() -> None:
    config = Phi3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    # Phi3Config does not take tokenizer ids as constructor kwargs the way
    # Llama-family configs do — set them directly for the tiny vocab.
    config.eos_token_id = 0
    config.bos_token_id = 1
    config.pad_token_id = 0
    _check_family(config, Phi3ForCausalLM, "phi3", seed=22)
