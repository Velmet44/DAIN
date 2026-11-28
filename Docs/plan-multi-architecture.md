# DAIN — Multi-Architecture Runtime Plan (S25)

**Status: S25a–d implemented and unit-verified 2026-11-28; cross-component
gate running. S25e (GPU pilot) pending hardware.**
Owner goal: serve a **variety of current model families** — not "any model" —
with the **same node setup on CPU, discrete GPU, and integrated GPU**, on the
latest transformers line. This is the vehicle that finally completes the
**S10 GPU pilot** (its 2026-09 CPU-methodology close named the Llama-only
export as the Qwen blocker).

Companion analysis: the 2026-11-28 log entry documents a full
transformers 5.24.1 attempt against the *current* Llama-wired runtime and the
three breakage layers it hit. That attempt is the migration map for this plan:
the correct move is **not** to patch the old runtime forward, but to fold the
upgrade into the architecture generalization.

---

## 1. What is already family-agnostic (verified in code)

The repository is closer to multi-arch than the "Llama-only" label suggests:

| Piece | State | Evidence |
|---|---|---|
| Shard weight naming | **Generic** | every exporter slices on `model.layers.{i}.*` (shard_export.py:88, model_export.py:326) — the same convention used by Qwen, Mistral, Gemma, Phi |
| Tokenizer runtime | **Generic** | `HFTokenizer` wraps `tokenizers.Tokenizer.from_file` — family-independent |
| Wire protocol | **Generic** | `SoftwareInfo.supported_adapters` (schemas.py:127) and `ModelManifest.adapter_id` / `architecture_config: dict` already exist |
| Export framework | **Half-generic** | `ModelAdapter` base + `register_adapter` registry + per-family `quantizable_layers` filter exist; only `LlamaAdapter` is registered |
| storage-int4 packing | **Nearly generic** | key filter matches `model.layers.<N>.<self_attn|mlp>.<proj>.weight` — family-shaped, not llama-shaped |

The Llama-only reality lives in exactly two places:

1. **Runtime** (`llm.py` StageModel): builds stages from bare
   `LlamaDecoderLayer` / `LlamaRMSNorm` / `LlamaRotaryEmbedding` with a manual
   rotary call and a hand-built `LlamaConfig` — hard-wired to one family's
   module classes and one version's tensor layout (the code the v5 attempt
   broke on).
2. **Export gates** (`shard_export.py`, `model_export.py` `detect_model`):
   only `llama` passes; `import_gguf.py` maps only llama GGUF tensors.

## 2. Design

### 2.1 Principle: let transformers own the layer internals

The S5-era runtime hand-drives Llama internals. Generalizing that approach to
N families would mean reimplementing every family's attention/norm/rope
variants — unmaintainable, and it is precisely what broke against
transformers 5. Instead, stages are built **from the family's own modules
inside a real model context**:

```
manifest.adapter_id ──► adapter = ADAPTERS[adapter_id]
                      ──► cfg    = adapter.config_from_dict(hf_config)
                      ──► body   = adapter.build_model(cfg)      # e.g. Qwen3Model(cfg)
                      ──► stage  = FamilyStage(body.layers[i:j], body.rotary_emb,
                                              body.norm, embed/lm_head refs, adapter flags)
```

- `build_model` constructs the family's inner decoder (the `*Model`, not
  `ForCausalLM`) via its own modeling module with
  `num_hidden_layers = stage layer count`, so the module tree is exactly
  stage-shaped. All attention variants (GQA, QK-norm, sliding-window,
  soft-capping), norm placement (pre-norm vs Gemma's pre+post), rope variants
  (theta, yarn, llama3-style), and embedding scaling (Gemma's
  `sqrt(hidden)`) stay **inside transformers' code**, which we pin exactly.
- One call shape for every family: v5's dense decoder layers accept
  `layer(hidden_states, position_ids, past_key_value=DynamicCache,
  cache_position, position_embeddings)`. The runner's `_run_step` stays a
  single implementation.
- Building stages from a model context (not bare layers) is also what
  resolves the v5 standalone-module pitfall recorded on 2026-11-28: v5's
  attention dispatch (`config._attn_implementation`) is only initialized by a
  real model; bare `LlamaDecoderLayer(cfg, ...)` got `None` and a tensor-layout
  mismatch. Inside `Qwen3Model(cfg)` the dispatch is correct.
- **transformers is pinned exactly** (5.24.1 at S25a, bumped deliberately
  thereafter with a parity gate) — the same policy as today, because the
  runtime depends on module internals.

### 2.2 Manifest & versioning

`ModelManifest` already carries `adapter_id` and `architecture_config`;
extend by convention, not new fields:

```jsonc
"adapter_id": "qwen3",
"architecture_config": {
  "hf_config": { ...entire config.json of the source checkpoint... },
  "runtime": "family-stage-v2",
  "embed_scale": 0.0,          // adapter-set; >0 → scale embeddings (Gemma)
  "tie_word_embeddings": false
}
```

- `runtime: "family-stage-v2"` is the defense-in-depth marker: a node whose
  runtime is older (DainNode 1.0.0) refuses the stage at load, even if a
  coordinator bug let it through the placement gate.
- Coordinator placement gains one filter: `model.adapter_id ∈
  node.software.supported_adapters` (the field already flows through the
  protocol; the same gate pattern as the S22 torchao layout gate). Old nodes
  advertise `("llama",)` and can never be scheduled a Qwen3 shard — the
  public fleet stays safe while it upgrades.
- Sharding math (throughput-proportional sizing, replica-first, warm budget)
  is layer-count driven and already family-neutral.

### 2.3 Export (HF checkpoints)

- `detect_model` keeps its registry; each family registers a
  `DenseDecoderAdapter(ModelAdapter)` subclass providing:
  `config_from_dict`, `build_model`, `quant_projs` (projection names for
  storage-int4), `validate_model`, and family flags (`embed_scale`,
  fused-projection notes).
- Per-layer shard slicing is already on the universal `model.layers.{i}.*`
  keys — the exporter's loop is unchanged; only the model load
  (`AutoModelForCausalLM`) and the gates change.
- `Scripts/export-model.ps1` / admin-page Model Export card accept any
  registered family automatically (they shell out to the node exporter).
- GGUF import (`import_gguf.py`) stays **Llama-only through S25** and is
  re-evaluated at the end: llama.cpp tensor names are per-architecture, so
  it is its own mapping workload, deliberately decoupled from this plan.

### 2.4 Device tiers — one setup, three worlds

The node keeps **one bundle, one config, zero forks**; the device is picked
by a capability probe at startup (the existing `select_device` grows one
tier):

| Tier | Hardware | Path | Notes |
|---|---|---|---|
| 1 | NVIDIA dGPU | `cuda` (existing) | fp16 execution, CUDA wheels |
| 2 | Intel iGPU / Arc | `torch.xpu` probe | stock torch wheels ship the XPU backend; falls back silently to CPU when absent — verified in the S25c spike, no separate build |
| 3 | AMD/older iGPU, CPU-only | CPU fp16 | universal baseline; the 2-core reference host is this tier |

- storage-int4 (the recommended quantization track) materializes **fp16 on
  the selected device** — it is device-agnostic by design and keeps the
  same-setup promise: shards download ~4× smaller, then run at the device's
  native speed.
- The TorchAO runtime-int4 track stays pinned `<0.11` (0.18's CPU kernels
  require the mslk shim — unchanged by this plan; revisit when mslk ships).

### 2.5 transformers 5 migration map (from the 2026-11-28 attempt)

1. **Rope config**: `LlamaConfig.rope_theta` → `rope_parameters`
   dict `{"rope_theta", "rope_type"}`; the old constructor kwarg is silently
   dropped. The reverted `rope_compat` helper (in the log entry) is the
   read/write bridge; under §2.1 the bridge lives inside the adapters.
2. **Rotary**: `LlamaRotaryEmbedding(config)` — no `device` kwarg; the v5
   forward moves `inv_freq` internally.
3. **Attention dispatch**: construct stages inside a model context (§2.1)
   — the standalone-layer `apply_rotary_pos_emb` mismatch does not apply.

## 3. Family matrix (the "variety, not any model" line)

Target set — dense decoder-only, all in transformers 5.24.1, latest
generations:

| Family | model_type | Representative sizes | License | What it exercises |
|---|---|---|---|---|
| Llama 3.x | `llama` | 1B/3B/8B | Llama 3 License | parity anchor; regression baseline |
| **Qwen3 dense** | `qwen3` | 0.6B / 1.7B / 4B / 8B | Apache 2.0 | QK-norm attention, yarn-capable rope; **S10 pilot model**; 0.6B/1.7B run on the 8 GB dev host |
| **Gemma 3 dense** | `gemma3_text` | 1B / 4B / 12B | Gemma Terms ⚠ decision | pre+post norms, sliding-window attention, `sqrt(hidden)` embedding scale |
| Mistral | `mistral` | 7B v0.3 / Small 3.x | Apache 2.0 | proves the generic path adds nothing |
| Phi-4 | `phi3`/`phi4` | 14B (MoE phi-4-mini excluded) | MIT | partial rotary + fused projections edge |

Out of scope (unchanged non-goals): **all MoE** (Qwen3-MoE, OLMoE,
gpt-oss — still S11), multimodal, encoder-decoder, and
`trust_remote_code` models (hard security no).

License decision points for the owner: Qwen3/Mistral/Phi-4 are
Apache-2.0/MIT (accepted by the "latest models" direction); **Gemma 3
needs an explicit yes** on the Gemma Terms before its adapter ships
publicly.

## 4. Delivery phases (S25a–S25e)

Each phase ends green, committed, logged; stages.md rows are added at
execution time. Parity gates follow the S5 pattern: distributed pipeline vs
single-node reference vs HF reference logits (max |Δ| < 1e-3 fp32) and
greedy token-stream identity.

### S25a — Foundation: transformers 5 + Llama-only family runtime (1 session)
- Pin `transformers==5.24.1`; port the rope bridge into the runtime path.
- Rebuild **Llama** stages via §2.1 (`LlamaModel(cfg)` context, not bare
  layers). No new families yet — prove the new runtime shape on the anchor.
- **Gate**: full Node + Sim suites green incl. all existing parity tests
  (the S5 logits gates are the referee that the v5 layout is numerically
  right), plus the S24 sweep tests.

### S25b — Generic runtime + Qwen3 (1–2 sessions)
- `FamilyStageModel` refactor: adapter registry drives construction; the
  runner's `_run_step` becomes single-implementation over the v5 call shape.
- `Qwen3Adapter` (HF export + storage-int4 proj map + family flags) +
  coordinator `supported_adapters` placement gate + node-side
  `runtime: family-stage-v2` guard.
- Tests: **tiny-config Qwen3 parity** (synthesized config, no download —
  the existing tiny-Llama test pattern), then real Qwen3-0.6B/1.7B CPU
  smoke on the dev host (fp16 1.2–3.4 GB — fits the 8 GB box).
- **Gate**: parity green for llama + qwen3; e2e + chaos matrix on the sim;
  export of a real Qwen3 checkpoint end-to-end.

### S25c — Gemma 3 + device tiers (1 session)
- `Gemma3Adapter`: post-norms, sliding-window, embedding scale — the
  adversarial family for the generic claim.
- `select_device` gains the `xpu` tier (probe, silent CPU fallback); iGPU
  smoke on any available Intel machine (VM or laptop), CPU regression on
  the reference host. If no Intel GPU exists anywhere, the tier merges
  untested-behind-probe (documented honestly) — no fake claims.
- **Gate**: tiny-config Gemma3 parity; device-probe unit tests; manual
  smoke on each reachable tier.

### S25d — Matrix proof + tail decisions (1 session, optional)
- `MistralAdapter` + `Phi4Adapter` (partial rotary, fused qkv — the edge
  cases), ideally with **near-zero adapter code** as the design's proof.
- Decide GGUF-import generalization (separate workstream) — defer by
  default.
- **Gate**: tiny-config parity ×5 families in CI (CPU-only, synthesized
  configs — no model downloads in CI).

### S25e — S10 completion (the payoff, needs hardware)
- Pilot re-run per the original S10 checkpoint, upgraded to Qwen3:
  sharded across the pool, single-stream tok/s + TTFT + batch-N ceilings,
  30-min stability, energy via ledger where telemetry exists; the §9 v0.3
  envelope (with the overhead floor) is the prediction to compare against.
- CPU-only fallback (if the VM has no GPU): methodology re-run with
  Qwen3-1.7B on the pool (single-node replica + N-node pipeline) and the
  GPU acceptance stays explicitly pending — same honesty as the 2026-09
  close, but this time with the intended family.
- Output: `Docs/pilot-report.md` update + `stages.md` S10 row finally
  fully ticked when real GPUs are attached.

## 5. Risks & mitigations

| Risk | Mitigation |
|---|---|
| v5 module internals shift again on a future bump | keep the exact-pin policy; every bump re-runs the parity gates (they exist precisely for this) |
| family layer call-shapes drift in later v5.x | pinned exact; conformance test per registered adapter asserts the call shape |
| Intel XPU wheel gap on some setups | probe-first with silent CPU fallback; single setup never forks; spike before shipping the tier |
| old public nodes receiving new-family shards | coordinator `supported_adapters` gate + node-side runtime marker (double lock) |
| QK-norm / sliding-window cost on CPU tiers | accepted: those are throughput tiers, S22 admission control already handles slow nodes |
| S10e without GPUs | CPU methodology re-run keeps the stage honest; GPU numbers land when hardware exists |

## 6. Spec amendments to record as phases land

- **§8/§18**: partition strategies and reference models updated from
  "MVP: one model (Llama)" to the dense-decoder family matrix (§3);
  Qwen2.5-7B references superseded by Qwen3.
- **§21**: transformers pinned `==5.24.1` (rationale: family modules in the
  runtime); device tiers documented (cuda/xpu/cpu, one setup).
- **§10 message families**: `SHARD_MANIFEST` gains the `adapter_id` +
  `runtime` conventions (already representable in the schema).

## 7. Session budget

| Phase | Sessions | Risk |
|---|---|---|
| S25a | 1 | highest — the v5 port of the anchor |
| S25b | 1–2 | the generic refactor core |
| S25c | 1 | family edges + device tier |
| S25d | 1 (optional) | low |
| S25e | 1 + hardware | pilot logistics, not code |

If S25a exceeds 2× its budget, stop and write a blockers note (stages.md §7
rule) instead of hacking the constraint.
