# DAIN — Development Log

Append-only work log, newest entry last. One entry per work session / stage.
Format: what was done, decisions made, deviations from Docs/stages.md, gate results.

---

## 2026-09-08 — Specification & planning (pre-S0)

- Wrote `Docs/spec.md` v0.1 (skeletal, 20 sections) per project brief.
- Ran feasibility simulations to pressure-test the spec instead of asserting it:
  - Scoring/ranking over a synthetic 20-node heterogeneous pool → clean separation
    (0.14–0.36), top-K admits all high-end nodes. Formula kept.
  - Stage-sizing comparison: score-proportional layer split gave **0%** throughput gain
    over equal split; throughput-proportional split gave **~43% over score-proportional**
    and **~2.8× over equal**. §8.1 rewritten to size stages by measured throughput.
- v0.2 additions from a second feasibility pass (real model dims, memory bandwidth):
  - §9 latency envelope: single-stream decode ≈ Σ stage_compute + hops×RTT (7B on 8×3060-class
    ≈ 112 ms/tok); 7B fp16 (15.2 GB) cannot fit a 12 GB card; 32B-class fits no consumer GPU
    → sharding is an *enabler*, not just an optimization. Batch-8 pipelined ceilings ~1.7k tok/s.
  - §10 NAT model: nodes connect outbound-only (no inbound ports).
  - §18 reference models: TinyLlama-1.1B / Qwen2.5-7B / Qwen3-32B / OLMoE-1B-7B.
  - §21 technology stack locked; §20 open questions 11–12 added.

## 2026-09-08 — S0: Bootstrap & toolchain ✅ (commit 2cd11ad)

- uv workspace with members `Common`/`Coordinator`/`Node`/`Sim` → packages
  `dain-common`/`dain-coordinator`/`dain-node`/`dain-sim`; CPython 3.12 pinned via
  `.python-version`; root `package = false`, `link-mode = "copy"` (cross-filesystem cache).
- Root `dev` dependency-group installs all four members + pytest/ruff/httpx, so a plain
  `uv sync` yields a complete development environment (first sync did not — fixed).
- FastAPI coordinator skeleton with `GET /healthz`; `python -m dain_coordinator` entry point.
- Live-socket smoke: server spawned from the venv, `{"status":"ok"}` received, clean shutdown.
- Gates: `uv run ruff check .` clean · `uv run pytest` 2 passed.
- Decisions: Python 3.12 (system has 3.14; 3.12 has the broadest PyTorch wheel support);
  ruff rules E/F/W/I/UP/B; third-party starlette TestClient deprecation warnings noted,
  not actionable by us.
- Deviations: curl checkpoint satisfied via scripted smoke (same assertion, venv python).

## 2026-09-08 — S1: Protocol & shared schemas ✅ (commit 2983e9a)

- `schemas.py`: `Envelope{v, type, ts, payload}` — protocol-version-validated,
  `extra="forbid"`, frozen; all 9 message families with payload models
  (`REGISTER…SHARD_MANIFEST`); `NodeState`/`JobState`/`TaskOutcome` as `StrEnum`;
  `CapabilityManifest` plausibility validators (free ≤ total, TFLOPS bounds);
  `JobAssign` graph validators (contiguous stages, prompt on entry stage only,
  ascending layers); `LedgerEvent.idempotency_key = (job_id, stage_idx, attempt)`;
  `parse_payload()` dispatch table `PAYLOAD_TYPES`.
- `config.py`: `ProtocolConfig` (5 s heartbeat × 3 missed = 15 s offline),
  `ScoringWeights` (spec §7 defaults; network 0.15 split into net_bw 0.10 + net_lat 0.05,
  reliability 0.15 into uptime 0.10 + failure_rate 0.05; sum-to-1 validated),
  `ScoringRefs`, `ScoringConfig`.
- `scoring.py`: `norm`/`norm_inv` saturating normalizations, `ewma`,
  `is_feasible` (hard VRAM gate; CPU-only nodes feasible only for 0-VRAM partitions),
  `score_node` — **weight redistribution for structurally missing components**
  (no power telemetry → no energy score; CPU-only → no mem_bw score), soft penalty
  (×0.5) when uptime < 0.8. Returns per-component breakdown for observability.
- `accounting.py`: `MODELS` registry for the 4 reference models;
  `flops_per_token` = 2·params_active; `flops_for_stages` = uniform per-layer
  approximation; `credit()` with outcome factors SUCCESS 1.0 / RETRIED_AWAY 0.2 / FAILED 0.0,
  utilization falls back GPU → CPU → 1.0.
- Tests: 42 new (schemas 20, scoring 13, accounting 9). Golden scores pinned from a
  one-off reference run: n4090 0.6990619 > n3060 0.5010521 > ncpu 0.2884220 > nflakey
  0.2210550. Suite total **44 passed**, ruff clean.
- Bring-up lessons (fixture drift caught by the goldens, exactly their purpose):
  default GPU fixture omitted `mem_bw_gbs` (→ redistribution changed the score), and the
  CPU-only fixture used different net values than the golden run. Rule going forward:
  golden fixtures must be *literally identical* to the golden computation.
- Decisions/deviations: `StrEnum` per ruff UP042 (py312); `zip(strict=False)` for the
  adjacent-pairs layer-ordering check (B905 satisfied explicitly, semantics intended);
  weight sub-split documented in `ScoringWeights` docstring; `.gitattributes` added for
  LF normalization after CRLF warning noise on Windows.
- Next: **S2 — Coordinator core** (registry, auth, heartbeats, state machine) per
  `Docs/stages.md`.

## 2026-09-08 — Repository restructure: per-project isolation (user request)

- Dropped the root uv workspace: root `pyproject.toml`, `uv.lock`, `.venv`,
  `.python-version`, and root caches removed. The root now holds only shared docs/config:
  `README.md`, `.gitignore`, `.gitattributes`, `Docs/`, `Deploy/`, `Builds/` (gitignored),
  and the four project directories (+ `Client/` from S9).
- Each Python project is now **standalone**: own `pyproject.toml`, `uv.lock`, `.venv`,
  `.python-version` (3.12), ruff + pytest config, and its own `tests/` directory.
  Tests relocated: schema/scoring/accounting/smoke suites → `Common/tests/`, healthz →
  `Coordinator/tests/`, placeholders in `Node/tests/` and `Sim/tests/`; root `Tests/`
  dissolved.
- `dain-common` is consumed via editable path dependency
  (`{ path = "../Common", editable = true }`) in Coordinator/Node/Sim — single protocol
  source of truth, no root workspace.
- Conventions locked and documented: gates run **inside the project directory**;
  cross-component integration tests live in `Sim/tests/`; Sim entry points are modules
  (`python -m dain_sim.cluster|chaos|benchmarks`).
- `Docs/stages.md` updated everywhere (§2 DoD, §3 architecture, S0–S11 command paths);
  `README.md` rewritten; spec §21 tooling row amended.
- Rationale: user asked for a clean root and per-project isolation (one venv each for
  node and coordinator). This also matches the deployment reality — coordinator ships to
  a VPS, nodes ship to provider machines, each syncing independently.
- Accepted trade-off: dependency resolution duplicated across four lockfiles (all on
  3.12; uv's shared wheel cache makes this cheap), and a protocol change requires
  re-running `uv sync` in consumer projects.
- Gates re-run in all four projects: Common **43 passed**, Coordinator **1 passed**,
  Node **1 passed**, Sim **1 passed**; ruff clean everywhere.
- Next: **S2 — Coordinator core**.

## 2026-09-08 — S2: Coordinator core ✅

- `dain_common` (S1 pkg): `RegisterAck` gained `node_token` — the per-node credential
  issued at first registration and used for WS auth (spec §11 amended to match).
- `settings.py`: `CoordinatorSettings` (env-driven; heartbeat 5 s × 3 missed = 15 s
  offline; join token; min_score 0.05; overload/thermal thresholds; `uptime_alpha`).
- `store.py`: `SQLiteRegistry` — single connection + lock, WAL, portable SQL schema
  (`nodes` + `state_history`); JSON columns for manifest/metrics/score components;
  only the WAL pragma is SQLite-specific. NodeRow ↔ row mapping is the serialization
  boundary.
- `nodes.py`: `NodeService` — registration (join token → per-node token via
  `secrets.token_hex`, comparison via `secrets.compare_digest`), heartbeat handling
  (server-clock timestamps, seq-gap warnings, uptime EWMA), score recomputation on
  every report, and the **spec §6 state machine enforced by an explicit transition
  table** (`ALLOWED_TRANSITIONS`, incl. from-None registration edge). DEGRADED on:
  score < min_score / thermal > 90 °C / 3 consecutive overload strikes (>97 % util);
  automatic recovery on a clean report; OFFLINE on heartbeat timeout; re-registration
  and WS reconnect paths both restore ONLINE with history preserved. `mark_busy` /
  `mark_online` exposed for the S6 scheduler. WS message dispatch (malformed → 4400,
  identity mismatch → 4400, unauthenticated → 4401); later-stage message families are
  logged and deferred (JOB_STATUS S4+, SHARD_MANIFEST S5, LEDGER_EVENT S8).
- `monitor.py`: `HeartbeatMonitor` background task (tick 0.5 s, exception-proof);
  `api.py`: REST `POST /node/register`, `POST /node/deregister`, WS `/node/ws`,
  admin `GET /admin/nodes[?state=]` and `GET /admin/nodes/{id}` with full history.
  `logging_setup.py`: JSON formatter with node_id/job_id correlation (text default).
- Tests (Coordinator, compressed timings ≈ 50×): 20 passed — registration/auth
  lifecycle incl. the gate sequence register→ONLINE→silence→OFFLINE→re-register→ONLINE,
  thermal/overload degrade + recovery, deregister auth (403/404), state-machine unit
  tests against the spec table, restart persistence (records + tokens + history +
  monitor working across processes), wire-validity of the REST body.
- Sim: `tests/helpers.py` (in-process uvicorn cluster + fake WS nodes) and the
  **20-node × 60 s real-socket stability checkpoint — passed (64.9 s)**: 20/20 ONLINE,
  exactly one history entry per node (zero spurious flips), heartbeat counts healthy.
  Sim dev deps += dain-coordinator (editable path), httpx, websockets.
- Bring-up lessons: starlette WS close codes surface on `WebSocketDisconnect.code`
  (assert the attribute, not str()); close-before-accept raises at connect, close
  after accept must be *received* to be observed; dataclasses use `dataclasses.replace`
  (no `model_copy`); a helper named `test_settings` gets collected by pytest — renamed
  to `make_settings`.
- Decisions: sync sqlite3 + lock accepted at MVP scale (≤ 100 nodes, sub-ms ops) with
  async/Postgres deferred to the HA path; admin endpoints unauthenticated until S9
  hardening; DEGRADED evaluation is immediate for score/thermal, strike-counted (3)
  for overload.
- Next: **S3 — Node agent skeleton + local cluster sim** per `Docs/stages.md`.

## 2026-09-08 — S3: Node agent skeleton + local cluster sim ✅

- `logging_setup` moved to `dain_common` (both agents share the JSON-correlation
  formatter); Coordinator imports updated.
- `dain_node` (deps += httpx, psutil, websockets):
  - `settings.py`: `NodeSettings` (DAIN_COORD_URL is a **base** URL — agent derives
    `/node/ws` and REST endpoints; state path; reconnect bounds; stub net figures).
  - `identity.py`: persistent node identity (`node_id` + issued `node_token`,
    atomic tmp+replace writes, corrupt-file → fresh join). Spec §11: re-registration
    reuses node_id; history survives because it is keyed by node_id.
  - `capabilities.py`: psutil CPU/RAM always; torch/CUDA GPU (vram via `mem_get_info`,
    TFLOPS/mem-BW from a name table — *claimed*, unverified per spec §7) else CPU-only.
  - `executor.py`: `Executor` base (no-op lifecycle hooks) + deterministic
    `FakeExecutor` (sha1-of-prompt token stream); S4 wires the real HF executor.
  - `agent.py`: `NodeAgent` — REST registration each session (join token first,
    per-node token after; rejected token → automatic re-join under same node_id),
    heartbeat loop (ack'ed interval, seq, psutil/CUDA metrics), receive loop raced
    against the stop event (`asyncio.wait FIRST_COMPLETED`) so a silent server can
    never block shutdown, capped exponential backoff (0.5→8 s), `StopGuard` for
    SIGINT/SIGTERM/SIGBREAK → deregister → exit 0. Incoming JOB_ASSIGN is logged and
    deferred to S4.
- `dain_sim.server`: in-process uvicorn coordinator helper (moved out of test helpers).
- `dain_sim.cluster`: one-command cluster — spawns coordinator + N real
  `python -m dain_node` subprocesses (per-node state dirs, varied reported bandwidth),
  polls the registry for `--duration`, graceful-stops all agents, prints a per-node
  health summary (final state / transitions / heartbeats / score / shutdown reason),
  exit 0 iff: all heartbeating, zero spurious OFFLINE flips, all deregistered.
- Checkpoints:
  - `uv run python -m dain_sim.cluster --nodes 12 --duration 60` → **HEALTHY, exit 0**:
    12/12 online throughout, 12 heartbeats each, exactly 2 transitions (registered +
    deregistered), differentiated scores (0.320–0.344), all `deregistered`.
  - `tests/test_reconnect.py` → passed: hard-kill (no deregister) → OFFLINE in ~3 s
    (well within the 15 s budget) → restart with persisted identity → same node_id
    re-registered ONLINE → graceful stop → `deregistered`.
- Gates: Common 43, Coordinator 20, Node 11, Sim 3 — all passed, ruff clean.
- Bring-up lessons: the agent's receive loop blocked `async for` on a silent server,
  which postponed deregister until `heartbeat_timeout` won the race — fixed by racing
  receive vs stop-event and cancelling pending tasks; `_summarize()` call-signature
  bug only surfaced via the real CLI run (exit-code assertions in bash pipelines are
  polluted by grep — capture with `$?` directly after `;`, not inside a pipe);
  `Executor` kept a plain base class (no ABC) because its hooks have defaults.
- Decisions: seq resets to 0 across agent restarts (server logs a gap warning;
  persistent counters deferred until needed); net BW/latency are configured stubs
  until S10; admin REST stays unauthenticated until S9.
- Next: **S4 — Single-node inference path** (real model, streaming).

## 2026-09-08 — S4: Single-node inference path ✅

- Common: `TOKEN_BATCH` message family; `ModelManifest` (served by the model store);
  `ActivationRelayHeader.role` (`hidden` | `sampled_token`); `StageAssignment.expert_ids`
  (S11 skeleton). Spec §10/§18 amended.
- Node: torch 2.14.0+cpu + transformers pinned **exactly 4.46.3** (the stage runner uses
  Llama decoder-layer internals — parity tests are the correctness gate). Modules:
  `shard_export.py` (seeded dev model `dain-tiny-16L` → per-layer safetensors shards +
  manifest), `byte_tokenizer.py` (vocab 256, byte 0 = EOS), `model_store` IO in
  `dain_common.model_store`, `llm.py` (`ModelStoreClient` with sha256-verified shard
  download/caching; `StageModel` — explicit weight mapping, only assigned layers
  instantiated; own 4D causal-mask builder — no HF internals; greedy/temperature
  sampling), `jobs.py` (`JobHandler`: JOB_ASSIGN → generation → TOKEN_BATCH).
  **Protocol invariant: only the sampling stage emits TOKEN_BATCH**; entry stage owns
  the loop and reports lifecycle via JOB_STATUS.
- Coordinator: `connections.py` (per-node WS registry, send locks, disconnect hook),
  `jobs.py` (`JobTracker` state machine QUEUED→DISPATCHED→RUNNING→STREAMING→
  COMPLETED/FAILED with idempotent terminal writes + per-job SSE queues;
  `ActivationRelay` routes hidden/sampled_token chunks between stage nodes),
  `/v1/completions` (SSE + non-streaming JSON), `/v1/models`, `/v1/jobs/{id}`,
  `/model/manifest|shard` (node-token authenticated, path-traversal guarded),
  API-key auth on /v1.
- Tests: Node 15 (shard parity vs HF reference = **0.000000 max diff**; greedy
  determinism; 4-stage in-process pipeline parity < 1e-3 + identical greedy tokens;
  tokenizer/identity/executor), Coordinator 20, Sim e2e checkpoint: coordinator +
  1 real agent subprocess → ≥20 streamed SSE tokens, valid framing, job COMPLETED,
  auth 401, non-streaming parity. All gates green.
- Bring-up lessons (the big one): `sample_token` indexed `logits[0, -1]` assuming
  [B,T,V], but the runner emits [B,V] — argmax over a scalar silently returned
  0, which the eos check swallowed as an immediate EOS. Diagnosed by comparing
  node logits tails against the HF reference (identical!) → the bug was in shape
  handling, not the model. Also: registration now carries `model_store_url`
  (derived from request base); node setup failures are reported to the client as
  error TOKEN_BATCHes instead of dying silently; orphaned agent processes from
  crashed runs can impersonate a pool (kill strays / use unique join tokens in
  shared environments).
- Decisions: dev model is hermetic (seeded tiny Llama) — real TinyLlama/Qwen use the
  same code path when weights are present; transformers pinned exactly; single-node
  = a stage covering all layers (one code path for S4/S5).
- Next: **S5 — Distributed pipeline**.

## 2026-09-09 — S5: Distributed pipeline ✅

- `partition.py`: `build_placement` — K = clamp(ceil(L/target), 1, max_k, |pool|);
  feasible = ONLINE + live WS connection + per-stage capacity share; ranked by score;
  **stage sizes ∝ throughput proxy** (claimed TFLOPS, CPU cores as relative proxy)
  via largest-remainder integer split with min 1 layer (spec §8.1 — the §12 formal
  scheduler lands in S6 on top of this). Largest-remainder handles the min-1 clamp
  overshoot explicitly.
- Completions: multi-stage dispatch — one JOB_ASSIGN per stage (`my_stage_idx` per
  node, prompt only on entry); BUSY marking for exclusive per-node execution
  (MVP has no intra-node batching; deadlock-free because BUSY nodes are excluded
  from new placements); `_release` returns nodes BUSY→ONLINE in a finally (both
  streaming and non-streaming paths). Stage latencies exposed in `/v1/jobs/{id}`.
- Node: per-node `node_lock` serializing generation/steps (defense in depth),
  grad disabled globally (inference-only — fixes `numpy()` on requires_grad),
  **early-activation buffer** for activations arriving before the stage runtime
  registers (race: entry prefills immediately), ack-per-step via JOB_STATUS.
- Checkpoint: `test_pipeline_parity.py` — 1-agent reference completion ≡ 4-agent
  distributed completion (16 layers → 4 stages × 4 layers) ≡ in-process HF greedy
  reference; job view shows 4 stages with layer ranges [0,4,8,12] and latencies.
  Full Sim suite green 2× consecutively (plus early flakes diagnosed below).
- Bring-up lessons: activations for not-yet-built stage runtimes must be BUFFERED,
  never dropped (entry prefills immediately); a node is not dispatchable between
  REST registration and WS attach — placement now requires live connections and
  /admin/nodes exposes `connected`; heredoc-based python patches in Git Bash are
  fragile (silent non-application) — verify patches by asserting the new content;
  the machine has 4 cores — full-suite CPU contention produces timing flakes, so
  tests wait on *state*, with generous bounds, never on sleep().
- Next: **S6 — Scoring-driven scheduling**.

## 2026-09-09 — S6: Scoring-driven scheduling, top-K, backups, queueing ✅

- `partition.py` (S6 formalization of the S5 sizing): `plan_placement` is a **pure
  module** over registry snapshots (no I/O — unit-testable) implementing spec §12 in
  order: feasibility (ONLINE + live WS connection) → score-ranked with deterministic
  tie-breaks (score desc, throughput desc, node_id) → **top-K** with
  `K = clamp(ceil(L / layers_per_node_target), min_k, max_k)` → capacity filter
  (per-stage VRAM/RAM share) → throughput-proportional sizing via largest-remainder
  integer split (min 1 layer) → **warm backups** (next-ranked nodes up to
  `backup_count`). Returns None on infeasible / below `min_nodes` (caller → HTTP 429
  / degraded mode); fewer-than-desired-K plans are flagged `degraded`.
- `PlacementRecorder` + `PlacementEvent`: ring buffer of recompute events
  (request/join/leave/degraded/recovered) surfaced via the placement log (spec §12
  observability).
- Admission/backpressure (`api.py`): `plan_placement` is called per request; an
  infeasible pool or a full queue returns HTTP **429 with `Retry-After: 5`**;
  bounded active jobs (`queue_limit`) and per-key concurrency (`max_concurrent_per_key`)
  enforce backpressure. Failing dispatch (busy/unreachable stage node) releases nodes
  and returns 503.
- Placement recompute on pool changes (`app.py`): `recompute_pool_events` recomputes
  the plan for every model in the store on node `leave` (WS disconnect) and on
  `degraded` entry / `recovered` transitions (via `service.on_pool_change`); a store
  path failure never breaks the triggering path.
- Common: schema message-family count test updated 10 → 11 (the S5 `SHARD_MANIFEST`
  addition had drifted an old hard-coded count — the `set(PAYLOAD_TYPES) ==
  set(MessageType)` assertion was already the correctness gate).
- Checkpoints:
  - `Coordinator/tests/test_scheduler.py` (10) — K clamped by target+pool; selection
    ranks by score; sizing ∝ throughput (fast node > slow, min 1 layer); low-score &
    capacity-excluded & DEGRADED nodes excluded; None on no-online pool; backups
    disjoint from stage nodes; small model → single stage / fine-grained spread.
  - `Sim/tests/test_admission.py` (1) — 50 concurrent requests vs 2-node pool with
    `queue_limit=3`, `max_concurrent_per_key=2`: every request is 200 or 429, some of
    each, no crash/deadlock, pool recovers to all-ONLINE after.
  - `Sim/tests/test_placement_recompute.py` (1) — job1 on 4/5 nodes (backup = the
    5th); kill the sampling-stage node → it goes OFFLINE; job2's placement excludes
    the dead node and still covers every layer contiguously.
- Gates: Common 43, Coordinator 30, Node 15, Sim 7 — all green, ruff clean everywhere.
- Bring-up lesson (documented 4-core contention): `test_placement_recompute`'s first
  **non-streaming** job ran 4 stages of real CPU inference on a 4-core host, and under
  full-suite contention exceeded the default 60 s `job_timeout_s`, surfacing as an
  httpx `ReadTimeout`. Fixed by aligning with the S5 parity test's `job_timeout_s=90.0`
  (S5 rule: tests wait on state with generous bounds, never on sleep). The scheduler
  logic itself was correct — purely a tight inference-bound timeout.
- Decisions: `min_stages`/`max_stages` are deployment configuration (production
  reference `DAIN_MIN_STAGES=8` in `Deploy/.env.example`; dev/sim pools use a lower
  floor); BUSY nodes are excluded from new placements so the no-intra-node-batching
  MVP cannot deadlock (established in S5); backups are designated at placement time
  and consumed for reassignment in S7.
- Next: **S7 — Fault tolerance & degraded mode** (stage watchdog, retry with attempt
  counter, backup reassignment, degraded re-partition, `dain_sim.chaos`).

## 2026-09-09 — S7: Fault tolerance & degraded mode

- **`Coordinator/dain_coordinator/faults.py`** — new `FaultManager` (spec §13):
  - `handle_node_lost(node_id)`: fires on WS disconnect and on heartbeat-timeout OFFLINE
    eviction (wired via `connections.on_disconnect` + new `service.on_node_lost` hook in
    `nodes.py`). Re-assigns **every in-flight stage** hosted on the lost node.
  - `tick()`: stage watchdog — a stage with no progress for `4 × p99(stage latency)`
    (clamped to `[stage_deadline_min_s, stage_deadline_max_s]`) is reassigned; a whole-job
    stall (no token at all since dispatch) restarts from the prompt, bounded by
    `max_job_restarts`.
  - `_reassign`: picks a warm backup (ONLINE + live WS + not already on this job), re-sends
    `JOB_ASSIGN` for the reassigned stage, marks `RETRYING`, increments the per-stage
    `attempt` (max `max_stage_attempts`), and fires `STAGE_RETRY` at the upstream so the
    completed prefix is replayed instead of restarting from the prompt.
  - Idempotency contract: `(job_id, stage_idx, attempt)` stays unique across retries —
    the S8 ledger uniqueness key.
- Fixes uncovered by S7 bring-up:
  - **`dataclasses.replace` vs `StageAssignment`**: `StageAssignment` is a pydantic model,
    so replacement now uses `model_copy(update={"node_id": replacement})`.
  - **`recompute_pool` latent bug**: `recompute_pool_events` in `app.py` was calling
    `recompute_pool` without the required `min_nodes=` keyword (S6 latent) — now explicit.
  - **Non-entry replacement stall (root cause of the S7 saga)**: on reassignment,
    `on_job_assign` queued buffered `_early` activations into `rt.inbound`, but only the
    ENTRY stage consumes `rt.inbound`; a non-entry (e.g. sampling-stage) replacement never
    processed them → hung until the 90 s `job_timeout_s`. Fix: `_bootstrap_stage(rt,
    buffered)` builds the stage then feeds each buffered activation through `_run_step`.
  - **Replay-buffer clobbering**: `_send_activation` now buffers only `role=="hidden"`
    activations; upstream `sampled_token` relays were overwriting the replay buffer with
    the token result, so `on_stage_retry` had nothing to replay.
  - `relay.route` defers with a warning (`relay_target_unreachable`) instead of failing the
    job when a stage node has just died — the watchdog/reassign path owns recovery.
- **`Sim/dain_sim/chaos.py`** — rewritten as a harness: `run_chaos(...)` returns a report;
  `_scenario_complete` streams a job then kills the sampling-stage node at the first token
  and asserts completion + unique `_attempt` keys; `_scenario_degraded` serves with 3 of 8
  nodes; `_scenario_reject` expects clean 429/503 below `min_nodes`. `main()` CLI:
  `--nodes N --kill-at T:nodeID --expect complete|degraded|reject --tokens`. Node
  subprocesses log to per-node `<node_id>.log` with `PYTHONUNBUFFERED=1` (nodes' own log
  lines are otherwise invisible in captured test output).
- **`Sim/tests/test_chaos_matrix.py`** (4 new checkpoint tests): kill 1 of 6 mid-job →
  completes via backup (single stage-3 retry, verified: `retries={'3': 1}`); kill 3 of 8 →
  degraded serving continues; kill below `min_nodes` → clean rejection; no duplicate ledger
  `attempt` keys across the run.
- Gates: Common 43, Coordinator 30, Node 15, Sim 11 (7 + 4 new) — all green, ruff clean.
  First full-suite Sim run flaked `test_pipeline_parity`/`test_single_node_e2e` on
  4-core contention (node WS attach racing the first POST → no connected node → 429);
  both pass standalone and on a clean full-suite rerun. No code change needed — the
  per-test `wait_connected` + the first-request path are already state-based.
- Decisions: reassignment is single-stage (only the failed stage onward is recomputed;
  the completed prefix is replayed from the upstream's buffer — never a full restart unless
  the KV-holding/entry node is lost); no coordinator HA / cross-node KV migration / consensus
  (spec §13 explicitly out of scope for S7).
- Next: **S8 — Accounting ledger** (`(job_id, stage_idx, attempt)` keys, token/score
  accounting, settle on completion).

## 2026-09-09 — S8: Accounting ledger (spec §15)

- Implemented `Coordinator/dain_coordinator/ledger.py`: coordinator-side `Ledger` emits one
  append-only event per `(job_id, stage_idx, attempt)` when a job reaches a terminal state
  (wired via `JobTracker.on_terminal`, guarded once per job). Store adds a `ledger` table with
  `UNIQUE(job_id, stage_idx, attempt)` + `INSERT OR IGNORE` → retry/replay storms never
  double-count.
- Trust model (§15/§16): `flops_est` computed from the Common FLOP tables
  (`flops_for_stages`, no node-claimed numbers); `tokens_in` from `estimate_prompt_tokens`
  (≈4 chars/token), `tokens_out` from the coordinator's own stream; `energy_kwh_est` left null
  until node power telemetry lands. Outcomes: SUCCESS (final attempt of a finished stage, ×1.0),
  RETRIED_AWAY (abandoned attempts, ×0.2, attributed to the node that actually ran them via
  `attempt_nodes`), FAILED (unfinished stages, ×0.0). Credit weights configurable via
  `settings.accounting_weights` (defaults match Common goldens).
- Verification (§15): each stage's wall time cross-checked vs the p99 latency window; stages
  >15 s and >10× p99 are flagged (`verified=false`, note) and fire a score-penalty hook
  (`apply_verification_penalty` pins uptime below `min_uptime_soft × 0.75`). Thresholds loose
  because 4-core contention legitimately stretches stages.
- API: `GET /ledger/node/{id}`, `GET /ledger/summary` (per-node credit buckets + flagged
  counts), `POST /ledger/export` (CSV/JSON), all behind the existing API key.
- Tests: `Coordinator/tests/test_ledger.py` (6 — emission, dedupe, FAILED×0.0, verification
  flags, summary/export/CSV, auth) and `Sim/tests/test_ledger_reconcile.py` (reconciles the
  ledger over HTTP after a real retry storm in the S7 chaos scenario). Added `dain-tiny-16L`
  ModelSpec + `estimate_prompt_tokens` + goldens in `Common/tests/test_accounting.py`.
- Gates: Common 44, Coordinator 36 (30 + 6), Node 15, Sim 12 (11 + 1) — all green, ruff clean
  across all four packages. One contended full-suite Sim flake of
  `test_single_node_streaming_e2e` (node WS attach racing the first POST → 429) re-ran green;
  parity test also verified solo.
- Next: **S9 — Web client + deployment** (needs human-provided hosting credentials §4).

### 2026-09-09 — S9 hardening + CI (session 3)

**Goal:** Complete S9 hardening (admin auth, rate limiting, CORS, Netlify→GitHub Pages
migration) and add Python CI (step 2).

**S9 hardening:**
- Added `require_admin` dependency (X-Admin-Key header or Bearer token, timing-safe
  comparison via `secrets.compare_digest`) to `admin_router` in `api.py:90`.
- Added `admin_api_key` field to `CoordinatorSettings` (env: `DAIN_ADMIN_API_KEY`, default
  `dain-dev-admin-key`). Updated `Deploy/.env.example` with the new variable.
- Changed `rate_limit_per_min` default from `0` (disabled) to `60` (enabled).
- Updated all test fixtures (`Coordinator/tests/conftest.py`, `Sim/tests/helpers.py`,
  `Sim/dain_sim/cluster.py`, `Sim/dain_sim/chaos.py`) to set `admin_api_key=ADMIN_KEY`
  in `CoordinatorSettings` and pass `ADMIN_HEADERS = {"X-Admin-Key": ADMIN_KEY}` to
  all admin API calls.
- Updated `Sim/tests/test_20_nodes.py`, `test_reconnect.py`, `test_single_node_e2e.py`,
  `test_pipeline_parity.py`, `test_admission.py`, `test_placement_recompute.py` with
  admin auth headers on all `/admin/*` calls.

**GitHub Pages consolidation (replacing Netlify):**
- Deprecated `netlify.toml` (file retained with deprecation notice, safe to delete).
- Updated `Client/vite.config.ts`, `Client/.env.example` to remove Netlify references.
- Updated `.github/workflows/deploy.yml` env section (placeholder URL, correct comments).
- Updated `Docs/stages.md` S9 section: Netlify → GitHub Pages throughout (task list,
  checkpoints, status table).
- Updated `Docs/spec.md` §21 reference stack: Netlify → GitHub Pages.
- Updated `Deploy/.env.example` with CORS, rate limit, and admin key documentation.

**CI for Python tests (step 2):**
- Created `.github/workflows/ci.yml`: 4 parallel jobs (Common, Coordinator, Node, Sim)
  each running `uv sync`, `uv run pytest -q`, `uv run ruff check .` on push/PR to main.
- Uses `astral-sh/setup-uv@v5` with caching for fast runs.

**Gates:** Common 46, Coordinator 36 — all green, ruff clean across all four packages.
All 19 lint issues from the admin-auth additions (line length, import ordering) resolved.
Sim/Node integration tests not run in this session (require model export + torch); they
are gated by the CI workflow on push.

### 2026-09-09 — S9 hardening + same-PC dev launch (session 4)

**Local-run bug fixes (root cause of "node stuck" / "chat shows no model"):**
- Coordinator bound port found busy (previous orphaned run) → coordinator now
  auto-picks a free port near 8000 (`_find_open_port` in `__main__.py`).
- Node got `ws://localhost:8000 ` (trailing space from the old .bat env lines) →
  `NodeSettings.ws_base_url` now strips whitespace; the launcher no longer leaks
  trailing spaces (`set "VAR=val"` quoting).
- Node `warmup_manifest_failed ... err=model store base URL not set yet` → warmup
  ran before registration (store base URL only arrives in `RegisterAck`). Warmup
  moved into the reconnect loop, once after first successful register
  (`NodeAgent.run` / `run_agent` in `agent.py`).

**Script layout — one self-contained launcher (project folder is relocatable):**
- `bootstrap.ps1`/`bootstrap.sh` moved to `Scripts/` (repo-root anchored via
  `Split-Path`/`..`).
- Removed `start.bat`/`stop.bat`; single new **`Scripts/start-samepc.ps1`**
  launches coordinator + N nodes + web client. No absolute paths in the repo
  (`rg E:\DAIN` clean) — the folder can be copied anywhere or to another PC.
- Tabs: spawns each component as a tab of the current Windows Terminal window
  when `$env:WT_SESSION` is set; falls back to separate windows otherwise.
- Stopping = Ctrl+C in each window; no stop script.
- README quick-start updated to point at `Scripts/start-samepc.ps1`.

**GitHub Pages:** deploy workflow re-ran clean; site live at
https://velmet44.github.io/DAIN/.

### 2026-09-09 — same-PC launcher: fix + verified run (session 5)

**Bug (reported: launcher hung at "Waiting for coordinator..." with no windows):**
- `Start-Component` used `$MyInvocation.MyCommand.Path`, which is empty inside a
  function → children launched with `-File ""` → coordinator never started.
  Replaced with `$script:ScriptPath = $PSCommandPath` captured at script top level.
- Non-ASCII (em-dash `—`) smugged through an edit → file became unparseable in
  PowerShell 5.1 (Smart quote bytes break string parsing). Rewrote file as pure
  ASCII and re-saved with a UTF-8 BOM; `Parser.ParseFile` clean afterwards.

**Verified end-to-end (non-interactive smoke run):**
- Launcher detected coordinator on port 8000 (auto-port not needed this time),
  spawned coordinator + 1 node + Vite client.
- `GET /healthz` → `{"status":"ok"}`; `GET /admin/nodes` (X-Admin-Key) → node
  `node-DESKTOP-2RFHTDL-5235` online & connected, score 0.30. Node and client
  processes present. All test processes cleaned up afterwards.

**Gates:** launcher parses clean, full cluster brings itself up on one command.

### 2026-09-10 — web client: stale-config fix + verbose console logging (session 6)

**Bug (reported: launcher opens everything, but browser chat gets `401 Unauthorized` on
`127.0.0.1:8000/v1/models` and can't send).**

- Root cause: not the launcher env — verified shell `VITE_API_URL`/`VITE_API_KEY` reach
  the Vite dev server (probed the transformed `src/api.ts`). The failure came from the
  client's `useLocalStorage`: any stored value (e.g. `dain:base_url=127.0.0.1:8000`,
  `dain:api_key=""` from earlier dev sessions) **permanently** beat the launcher's
  per-run env defaults → empty API key → 401, on the hardcoded fallback URL.
- Fix in `Client/src/components.tsx`: `useLocalStorage` now honors a value only when the
  user explicitly edited it (stored as JSON `["value", true]`); legacy raw-string or
  non-edited entries are ignored and the env-provided default wins on every load.
  `Client/src/App.tsx`, `chat.tsx`, `api.ts`, `dashboard.tsx` unchanged in behavior.
- After the fix the browser picks up the coordinator URL + API key from the launcher env
  automatically; no stale storage can pin old values anymore.

**Verbose client console logging (requested):**
- Added `Client/src/logs.ts`: tagged helpers `logInfo/logOk/logWarn/logError` (always
  on) and `logDebug` (dev-server only).
- Wired into: env config on load, base-url/API-key edits, model fetch + picker,
  completion POST, SSE lifecycle (job dispatched, per-token frames via logDebug, final
  finish/token counts, `[DONE]`), abort/failure paths, dashboard poll results, and
  localStorage edit/ignore decisions. API keys are never logged (only `set`/`EMPTY`).
- `npm run build` (tsc --noEmit + vite) clean — fixed three tsc errors introduced during
  the edit chain (dropped return, missing `SseFrame.status`, nullable abort signal).

**Gates:** TS strict build green; client bundles successfully.

**Follow-up (same run):** after the localStorage fix the 401 was gone (models load,
key set) but Send/Enter still did nothing. Cause: `VITE_MODEL_ID` is empty in the
launcher flow and the old legacy `dain:model` value was now (correctly) ignored, so
`modelId` stayed `""` and `send()` early-returned at `!modelId` with no feedback.
- `chat.tsx`: auto-selects the first model from `/v1/models` when none is chosen
  (logged as `auto-selecting first model`). Send + Enter now work out of the box.
- Build re-verified clean.

**Follow-up (same run):** first full end-to-end send over the web client. Diagnosis of
"no streaming / weird logs / node silent":

- **Node gave no console output** — `Node/dain_node/__main__.py` never called
  `configure_logging`, so info logs were dropped by the root logger's default WARNING
  level (the coordinator configures it in `app.py`). Now calls
  `configure_logging(json_mode=settings.log_json, level=INFO)`; node window shows
  lifecycle + `generation_start` / new `generation_done` job=.. tokens=.. reason=..
  per job (added in both `_run_single_stage` and the distributed sampler in
  `Node/dain_node/jobs.py`).
- **Coordinator INFO spam** — every token batch logged
  `message_ignored type=token_batch` and every lifecycle `job_status_deferred (S4+)`
  even though those messages are (correctly) processed by the WS loop in `api.py`.
  Demoted those four deferred/ignored branches in `Coordinator/dain_coordinator/nodes.py`
  to DEBUG. Token relay is no longer per-token chatty at INFO.
- **"No streaming" is not a bug** — the dev model `dain-tiny-16L` (16 layers, hidden=64,
  random weights) generates 58 tokens in ~8 ms on this CPU; each token IS its own
  TOKEN_BATCH → SSE frame (visible per-token in the browser console `[dain:debug]`),
  but all frames land in one read burst so React paints once. Visible streaming
  appears with a real model (S10). "Random text" is expected: the dev model is
  untrained seed-initialized proto-text (per chat hint).

**Gates:** ruff clean + node tests (16) and coordinator registration/state tests (17) green.

**Follow-up (same run, 2 nodes):** with `numNodes=2` only one node appeared in the client
dashboard and the coordinator log showed both registrations with the **same**
`node_id=node-DESKTOP-2RFHTDL-5235`, followed by `connection_replaced` /
`heartbeat_seq_gap` ping-pong.
- Root cause: node identity persists to `node_state.json` and loading it **overrides**
  the env `DAIN_NODE_ID` (`identity.py`). The launcher started every node window in the
  same `Node/` cwd with the same default state path, so node N+1 loaded node 1's
  identity and both claimed one coordinator node.
- Fix in `Scripts/start-samepc.ps1` (node branch): each node now gets its own
  `DAIN_NODE_STATE_PATH=node_state-<index>.json` and `DAIN_MODEL_CACHE=shard_cache-<index>`
  so same-PC nodes keep distinct persisted identities (distinct caches also avoid
  concurrent shard-write races). Script re-verified with `Parser.ParseFile` (clean, ASCII).

**Follow-up (same run, CI red):** GitHub Actions "Python tests & lint / Sim (integration)"
failed — every spawned node crashed on POSIX, so nodes never came ONLINE and all Sim e2e
tests (admission, chaos matrix, ledger reconcile, pipeline parity, reconnect, single-node)
cascade-failed.
- Root cause: `Node/dain_node/agent.py` `StopGuard.install()` referenced
  `signal.SIGBREAK` unconditionally; `SIGBREAK` is Windows-only and does not exist on
  Linux/CI (Ubuntu), so the import-time attribute lookup raised `AttributeError` and the
  agent died before registering. `test_reconnect.py` already guarded its own SIGBREAK use
  via `os.name == "nt"`; the agent's signal list did not.
- Fix: `StopGuard.install()` now uses `getattr(signal, "SIGBREAK", None)` so the
  Windows-only signal is skipped on POSIX (existing `if sig is None: continue` guard then
  handles it).
- Regression test added: `Node/tests/test_agent.py` — `test_stopguard_install_is_portable`
  installs `StopGuard` under a running loop and asserts no exception (would have failed on
  any CI node run).

**Gates:** ruff clean + node tests (17) green.

**Verification (same run):** live 2-node run on the same PC confirmed healthy — distinct
`node-1`/`node-2` identities register and stay connected (no `connection_replaced` /
`heartbeat_seq_gap`), a 16-layer job fans out 4 shards / 2 stages / 2 nodes, both nodes
return `busy→online`, and ledger credits are recorded per stage. Stage assignment
rotated between jobs (job1 stage0=node-1, job2 stage0=node-2), i.e. placement balances.
- Note: node `generation_done tokens` (sampled bytes) can exceed coordinator
  `token_final tokens` (emitted UTF-8 chars) because `ByteStreamer` skips continuation
  bytes (multi-byte chars stream as one frame per decoded char). Cosmetic counter
  difference, not a data-loss bug.
- A stale `node-DESKTOP-2RFHTDL-5235` (pre-fix shared-identity era) is age-out cleanup
  at startup; coordinator marks it offline and it no longer re-registers.

### 2026-09-10 — public client on GitHub Pages: endpoint verified (session 6 follow-up)

- Deployment mode decision (user): **GitHub Pages only** — the web client is public at
  **https://velmet44.github.io/DAIN/**, but there is **no public coordinator** yet.
  The client is a static SPA; the coordinator URL is entered in the Chat tab
  (`dain:base_url` localStorage, launcher-provided default). Pages is a green field; the
  repo has **no** `deploy.yml` workflow (deploy is manual/pages-configured, not CI).
- Verified: `https://velmet44.github.io/DAIN/` returns the built SPA
  (`/DAIN/assets/index-*.js` + `*.css`, React 18.3.1 production bundle) with HTTP 200;
  assets resolve. Chat/dashboard will only show data once a coordinator URL that is
  reachable from the browser is entered.
- README updated with the public endpoint under "Quick start".

### 2026-09-10 — pre-S10 gate sweep + hygiene (session 6 follow-up)

- **Local gate sweep:** Common **44 passed** ✓ (ruff clean), Coordinator **36 passed** ✓
  (ruff clean), Node **17 passed** ✓ (ruff clean); Sim integration suite **left to a
  manual run** (pytest too slow inside the sandbox; CI is green with the SIGBREAK fix).
- **Coordinator format drift:** `ruff format` normalized 6 files (incl. a stray UTF-8 BOM
  at the top of `tests/test_ledger.py`); tests re-passed after the reformat.
- **Hygiene:** deleted the stale shared-era `Node/node_state.json`; gitignored
  `node_state-*.json` and `shard_cache*/` so per-machine identities and caches can never
  be committed.
- **Decisions (user):** CI confirmed green; **coordinator runs on the user's own PC for
  now** (no public coordinator — GitHub Pages hosts the client only). Multi-PC testing is
  viable immediately: node agents connect **outbound** (NAT-friendly, spec §10), so any
  machine running the packaged node (`Scripts` portable `DAIN.zip`, commit bce1ecd) can
  register against the home-PC coordinator over LAN; shards are pulled over HTTP from the
  coordinator's model store (one-time per-node cache). This is the S10 onboarding path
  minus GPUs.

### 2026-09-10 — dev tooling: cache cleanup + portable packaging scripts (session 7)

- Added **`Scripts/clean_cache.bat`** — removes all regenerable cache/build artifacts,
  recursive from the repo root: `__pycache__`, `.pytest_cache`, `.ruff_cache`,
  `.mypy_cache`, `Node/build`, `Node/dist`, `Client/dist`, `Client/node_modules/.vite`,
  `Node/node_state-*.json`, `Node/shard_cache*`. **Keeps** all `.venv` environments and
  the SQLite databases (explicit user requirement). Prints a per-item removal list + a
  summary count, then pauses.
- Added **`Scripts/package.bat`** + **`Scripts/package.ps1`** — packages the whole
  relocatable project into a zip at the repo root, auto-bumping the name if present
  (`DAIN.zip` → `DAIN1.zip` → `DAIN2.zip` …). Staging strategy: recursive copy to a
  temp dir that **prunes excluded names at each directory level** (never descends into
  excluded trees), then zips via .NET `ZipFile.CreateFromDirectory` (includes hidden
  files like `.gitignore`).
- **Excluded** (recreatable/ignoreable): `__pycache__`, `.pytest_cache`, `.ruff_cache`,
  `.mypy_cache`, `.venv`, `node_modules`, `.git`, `build/`, `dist/`, `shard_cache*`,
  `node_state*.json`, `*.sqlite3*`, `*.pyc`, `*.spec`, `.DS_Store`, `Thumbs.db`,
  previous `DAIN*.zip`.
- **Included even though gitignored**: `model_store/dain-tiny-16L` (the dev model is
  essential for a fresh machine to infer). `Deploy/caddy.exe` ships too (needed for the
  prod edge, no download step).
- Verified end-to-end in a test run: `Scripts/package.bat` produced a 19.38 MB zip with
  124 entries; zip contents audited — all six projects (`Common/Coordinator/Node/Sim/
  Client/Deploy`), `Docs/`, `.github/workflows`, `model_store`, `Scripts/` present;
  marker scan over entry names showed **zero** `venv|__pycache__|node_modules|.git|
  sqlite|shard_cache|node_state|build/|dist` hits. Test zip removed after verification.
- Portability contract confirmed: the zip copies cleanly to another PC / folder; the
  recipient unzips and runs `Scripts/bootstrap.ps1` (recreates all four `.venv` via
  `uv sync` and `Client/node_modules` via `npm ci`). Agreed with the earlier session-4
  decision that the repo contains no absolute paths (`rg E:\DAIN` clean) so the folder
  is relocatable.

### 2026-09-10 — coordinator admin web UI (session 8)

- Added a **self-contained admin SPA** served by the coordinator at `GET /admin` and
  `GET /admin/` (`Coordinator/dain_coordinator/admin_ui.html`, zero build step, vanilla
  JS + CSS, dark theme, ASCII). Read once at import via `_admin_ui()` in `app.py`;
  excluded from the OpenAPI schema (`include_in_schema=False`).
- **Security model:** the HTML is an unauthenticated shell — every data call it makes
  is individually authed, so nothing leaks. The page takes two keys (X-Admin-Key for
  `/admin/*`, X-API-Key for `/v1/*` + `/ledger/*`), persisted in `localStorage`
  (`dain_admin` / `dain_api`); 401s surface as a hint banner.
- **What it shows** (polled every 5 s, pausable, manual refresh): metric strip (models,
  online/other nodes, active jobs, total credits), nodes table (state pill, score, GPU/
  VRAM, agent version, last-heartbeat age), click-to-expand node detail (score-component
  bars + full state-history trail), recent placement events, ledger summary per unit
  (success/retried/failed/flagged/credits + totals), model list. Data feeds:
  `GET /admin/nodes`, `/admin/nodes/{id}`, `/v1/nodes`, `/ledger/summary`, `/v1/models`.
- Tests: `Coordinator/tests/test_admin_ui.py` (4 — page served with the right content
  type, slashless `/admin` alias, no-auth shell, and the data APIs staying locked to
  their own keys incl. wrong-key 401).
- Gates: Coordinator **40 passed** (+4), ruff clean.
- Answer to the earlier admin question: the coordinator now has a browser page —
  open `http://<coord-host>:8000/admin/` and enter the admin + API keys.
### 2026-09-10 - real-model path: export_hf_model + HF tokenizer (session 8)

- Implemented the real-model path end to end so actual Hugging Face checkpoints (Llama family) can
  run through the distributed pipeline (S18; first step of S10 real-model bring-up).
- **Common:** `ModelManifest` gained optional `tokenizer_file` + `tokenizer_hash` (must be set
  together; None = dev byte-level tokenizer); fixed `dain_common/__init__.py` to actually export
  `ModelManifest` (it was in `__all__` but missing from the import list).
- **Node export:** `shard_export.py` refactored byte/embed/layer shard writing into a shared
  `_write_shards`; added `export_hf_model(out_dir, model_id, model=, tokenizer=, dtype=)` for
  Llama-family checkpoints (constructing a model/tokenizer locally makes tests hermetic;
  `hf_name` pulls from the Hub). Stores the fast `tokenizer.json` beside the shards and records
  its sha256 in the manifest. Rejects non-Llama architectures (Qwen2 = S10 future stage).
- **Node tokenizer:** new `dain_node/hf_tokenizer.py` (`HFTokenizer`: encode/decode/feed via
  `tokenizers.Tokenizer.from_file`); `StageModel` now takes the dtype from `manifest.dtype`
  (fp16 supported; rope verified to cast to input dtype) and builds an HFTokenizer when a
  tokenizer path is given, else the ByteTokenizer.
- **Node distribution:** `ModelStoreClient.ensure_tokenizer` downloads + verifies the
  tokenizer over the store HTTP API; `jobs.py` streams real tokens via a `TokenStreamer`
  (swapped in when the manifest carries a tokenizer) and the activation relay now uses the
  stage dtype (was hardcoded fp32) - both send sites and the receiver in `_run_step` are
  dtype-aware (`_ACTIVATION_DTYPES`).
- **Coordinator:** `GET /model/tokenizer/{model_id}` serves the model's tokenizer.json
  (404 for byte-level models), with the same safe-id guard as shards.
- **Tests:** Common 47 (+3 manifest tokenizer-field tests), Coordinator 36, Node 20 (+4 new
  in `tests/test_hf_export.py`: fp16 shard export, tokenizer round-trip/feed, fp16 StageModel
  load + forward, non-Llama rejection - the BPE tokenizer is trained on a tiny local corpus
  so no hub access is needed). New Sim e2e `tests/test_hf_model_e2e.py`: 2 agents split a
  12-layer fp16 Llama (2 stages x 6 layers), streamed completion equals a greedy HF
  reference decoded with the same tokenizer. Full Sim job-path regressions (pipeline parity,
  single-node e2e, reconnect/replay) still pass; the remaining heavy Sim suite is a manual
  user run.
- **Fixes found while testing:** e2e 429 was a registration-to-WS race (nodes listed ONLINE
  a moment before the WebSocket was counted as connected) - hardened with a
  `wait_connected` gate like the parity test. `httpx.ResponseNotRead` was a test bug
  (reading `.text` on a streamed response).
- **Portability (user requirement, refreshed):** no absolute paths anywhere in code
  (`rg E:\DAIN` hits only this log), bootstrap scripts anchor on their own location, and all
  runtime defaults are cwd-relative (`model_store`, `node_state.json`, `shard_cache`), so
  the folder still works when moved to another location or machine after
  `Scripts/bootstrap.ps1`.

### 2026-09-10 — LAN coordinator auto-discovery (session 9, commit 2e7becf)

**Problem:** a node's `config.json` defaulted to `ws://localhost:8000`, so every LAN node
needed a hand-typed coordinator IP (`coord_url`) before it could join.

**Solution — UDP broadcast probe (stdlib-only, no new deps):**
- **Common (`dain_common/node_discovery.py`):** v1 protocol — node broadcasts
  `{"v":1,"op":"discover","k":"<join_token>"}` (≤512 B JSON datagrams); coordinator replies
  unicast `{"v":1,"op":"hello","port":8000}`. The node builds
  `ws://<reply-source-ip>:<port>` where the source address is *authoritative* — it is the
  interface that can actually reach that node, so a multi-homed / DHCP coordinator always
  advertises the right address. Token check is timing-safe (`secrets.compare_digest`).
  WAN/public: disable discovery and set `coord_url` explicitly (subnet-scoped by design).
- **Coordinator (`dain_coordinator/discovery.py`):** `DiscoveryResponder` — non-blocking UDP
  socket, answers only authenticated probes, drops malformed/wrong-token silently, logs
  `discovery_request source=`. Wired into `create_app`'s lifespan (start/run/close); an
  occupied discovery port logs `discovery_disabled bind_failed` and the coordinator keeps
  running. New settings: `DAIN_DISCOVERY_PORT=8456`, `DAIN_DISCOVERY_ENABLED=true`.
- **Node (`dain_node/discovery.py`):** `discover_coordinator()` broadcasts the probe, collects
  replies until timeout, returns the best `ws://…`. Handles the Windows ICMP quirk where a
  silent host's "port unreachable" surfaces as `ConnectionResetError` on `recvfrom`
  (swallowed, keep listening).
- **`__main__.py`:** on startup in standalone mode, an empty `coord_url` triggers one probe
  (≤2 s); on success the URL is written into `config.json` atomically (`write_config`, tmp +
  replace) so later runs skip the probe and the user can read exactly what the node joined.
  ConfigWatcher baseline is taken *after* the write, so the auto-write never looks like a
  user edit. Empty `coord_url` in `NodeSettings.from_config()` falls back to localhost.
- **`Scripts/build-node.ps1`**: new default config ships `coord_url=""` (auto-discover);
  publish message updated ("extract the zip and run DainNode.exe — it auto-discovers the
  coordinator on the LAN; edit config.json only for remote/WAN use"). `Deploy/.env.example`
  documents the two new discovery vars.
- **Also committed (was seated in the working tree):** the `/msg` chat UI
  (`chat_ui.html`, `app.py` route, `Coordinator/tests/test_chat_ui.py`) per user decision.
- **Gates:** Common **54 passed** ✓, Coordinator **48 passed** ✓, Node **25 passed** ✓,
  ruff clean across all three (Sim suite left to the usual manual/CI run).
- WIP context: user's next focus is WAN (TLS/wss via reverse proxy, per-node credentials,
  outbound-only nodes); LAN improvements after this are coordinator IP stability/DNS and
  flaky-WiFi heartbeat tolerance.

### 2026-09-10 — coordinator config.json: all options, auto-created (session 10, commit 180c241)

**Problem:** the coordinator only accepted env vars (`DAIN_*`), so every run needed a long
env block (it was "annoying to put env vars every time"). The node already had config.json;
the coordinator ended up with the same pattern.

- **`settings.py`:** added `from_config(data, base_dir)` covering **every** field (verified by
  `test_env_map_covers_every_default_key` — no setting can exist only in env or only in the
  file), plus `DEFAULT_CONFIG` (the full 36-option file) and `COORDINATOR_ENV` (field → env
  var map). Also plugged five env gaps that previously had *no* env mapping at all:
  `DAIN_MONITOR_TICK_S`, `DAIN_UPTIME_ALPHA`, `DAIN_OVERLOAD_UTIL_PCT`, `DAIN_OVERLOAD_STRIKES`,
  `DAIN_TEMP_DEGRADE_C`, `DAIN_MAX_COMPLETION_TOKENS`. `_truthy()` accepts JSON booleans and
  "1"/"true"/"yes"/"on". Relative `db_path`/`model_store_dir` resolve against the config's
  folder; unknown keys are ignored (extra doc fields never break loading); `cors_origins`
  accepts a list *or* a comma string.
- **`config.py` (new):** `find_base_dir()` (dev → `Coordinator/`) and `resolve_settings()`:
  if `Coordinator/config.json` is missing it **writes a full default config** on first run
  (`config_created` logged, message "edit it and restart"), then overlays environment
  variables per-field so launchers (`Scripts/start-samepc.ps1`, Sim harness env) keep their
  precedence — config provides defaults, env wins when set.
- **`__main__.py`:** `python -m dain_coordinator` now just works — no env needed; logs
  `coordinator_start host=… port=… config=… config_created=…`.
- **`.gitignore`:** `Coordinator/config.json` (machine-specific, auto-generated).
- **Not file-configurable (kept as code defaults):** `scoring`/`accounting_weights` are
  nested config objects — reference values already live in `Deploy/.env.example`/Common.
- **Tests:** `Coordinator/tests/test_coordinator_config.py` (13: round-trip of every default,
  full override, comma-vs-list CORS, relative/absolute path resolution, default-file
  creation, existing-file use, env-over-config, env-over-missing-file, env-map coverage,
  base-dir sanity). Real smoke: first `resolve_settings()` in `Coordinator/` created the
  36-key `config.json` exactly as intended.
- **Gates:** Coordinator **61 passed** ✓ (48 + 13), ruff clean. Common/Node untouched.
- Behavior notes for the user: changing `Coordinator/config.json` takes effect on the next
  start (read once, no watchdog — a mid-flight reload could strand running jobs); env vars
  still override individual fields; `scoring`/`accounting_weights` stay code-level.
- Key defaults are now random 8-char strings (part of the same session-10 work) —
  `DEFAULT_JOIN_TOKEN=Jj3L7ewD`, `DEFAULT_API_KEY=DzOjEXqs`,
  `DEFAULT_ADMIN_API_KEY=2UPZQJln` — applied to coordinator + node code defaults,
  `Coordinator/config.json`, `Scripts/build-node.ps1`, `Scripts/start-samepc.ps1` prompts,
  and `Deploy/.env.example`. Sim/Coordinator test fixtures keep their own explicit word keys
  (`conftest`/`helpers` pass them in `make_settings`), so suites are untouched by default
  changes.

### 2026-09-10 — admin page: rotate/reset keys at runtime (session 11, commit 962512c)

**Problem:** changing the join token or API keys meant editing `config.json` and restarting —
the admin page could see nodes but not manage the cluster's own credentials.

- **Admin API:**
  - `GET /admin/settings/keys` → current `join_token`/`api_key`/`admin_api_key` plus their
    shipped defaults, which fields are env-overridden at startup, and whether a config file is
    writable.
  - `PUT /admin/settings/keys` → set any of the three (min 8 chars via pydantic, unknown keys
    422) or restore any of them to default via `reset_<field>: true`. Changes apply
    **immediately** by swapping the live settings object (`app.state.settings` +
    `NodeService.settings`) — auth checks read it per request; the discovery responder's token
    rotates through a new `set_join_token()`. Existing node sessions are untouched (they use
    per-node tokens).
  - Persistence: written atomically into the coordinator's `config.json` (merge + tmpfile+
    replace in `config.persist_config`). A first-ever edit bootstraps the file *from the live
    settings*, so unrelated keys don't silently snap back to defaults. Without a config file
    (`writable: false`) changes are in-memory only. If the field came from an env var at
    startup, the response notes "env still wins at restart".
- **Admin UI:** new "Keys & tokens" card — three fields prefilled with the current values, a
  per-key **Reset** button (restores the shipped default), and **Apply changes** (PUTs the
  three values; the page then re-keys its own session with the new client/admin key so it keeps
  working mid-session). Auto-visible whenever an admin key is provided; a note line explains
  persistence + env-override behavior.
- **Settings:** `DEFAULT_JOIN_TOKEN`/`DEFAULT_API_KEY`/`DEFAULT_ADMIN_API_KEY` now exist as
  named constants so "reset to default" and code defaults can never drift.
- **Gates:** Coordinator **70 passed** (61 + 9 new key tests covering rotate API/admin/
  join-token, short-key 422, unknown-key 422, reset, restart persistence, in-memory-only,
  no-op unchanged, first-edit bootstrap), ruff clean. Node/Common untouched.

### 2026-09-10 — admin page upgrade: node/job/model/log controls (session 12, commit 0785808)

**Goal:** the admin page is now a control surface, not just a read-only dashboard. New
Coordinator endpoints (all under `/admin`, admin-key gated) + UI:

- **Nodes:** `POST /admin/nodes/{id}/offline` (evict — transitions to offline, fails the
  node's active jobs), `POST /admin/nodes/{id}/online` (recover). 409 on illegal transitions.
  Detail panel now has **Recover (ONLINE)** / **Evict (OFFLINE)** buttons.
- **Jobs:** `GET /admin/jobs` (recent + active, newest first), `POST /admin/jobs/{id}/cancel`
  (releases the stage nodes + fails the job). New Jobs card lists them with a **Cancel**
  button on active ones. (Ordinary jobs *can* be cancelled; jobs in-progress on one
  coordinator can't be resumed on another.)
- **Models:** `GET /admin/models` (with on-disk sizes), `POST /admin/models/{id}/delete`
  (path-traversal-safe: safe-char check + `resolve()` containment + rmtree), `POST
  /admin/models/rescan` (recompute placements immediately via the existing
  `recompute_pool`). Models card shows size + **Delete** (confirm); a **Rescan placements**
  action the user asked for.
- **Logs:** new in-process ring (`dain_coordinator.logs.RingLogHandler`, 2000 lines) attached
  to the root logger at app build; `GET /admin/logs?lines=N` tails it. Log viewer card with
  line-count + auto-refresh.
- **Ledger:** **Export JSON** / **Export CSV** buttons hit the existing authenticated
  `/ledger/export`.
- Fixed pre-existing CSS bug: NodeState/JobState are lowercase StrEnum values, but the pill
  classes in `admin_ui.html` were `st-ONLINE`-style => states never actually showing colors.
  Pill classes now `st-online`/`st-busy`/`st-degraded`/`st-offline`.
- **Gates:** Coordinator **79 passed** (70 + 9 new: evict/recover lifecycle, 409s, unknown
  node 409, model list size/delete/rescan, path-traversal, jobs list/cancel/409s/404, logs
  tail), ruff clean. Node/Common untouched.

### 2026-09-10 — hardening sweep: 7 confirmed bug fixes (session 13)

Post-release audit found seven real bugs; all fixed in one pass.

- **Node agent version drift** (`Node/dain_node/agent.py`): `Register.agent_version` was
  hardcoded `"0.1.0"` while the package is 1.0.0 — the coordinator recorded a wrong version
  for every node. Now imports `__version__` from `dain_node`.
- **`_restart_from_entry` never re-dispatched** (`Coordinator/dain_coordinator/faults.py`):
  the whole-job-stall restart only reset bookkeeping and set the job QUEUED, so it sat until
  the watchdog failed it. It now re-fires `JOB_ASSIGN` for every stage of the current
  placement (stage 0 carries the prompt; nodes already replace their runtime for a repeated
  assign, so this is safe), resets `last_token_at`/`first_token_at`/`dispatched_at`, and
  transitions to DISPATCHED. Dead nodes' sends fail and the normal watchdog→`_reassign` path
  picks backups. Also fixed the **double restart increment** (tick + restart both bumped
  `job.restarts`, so `max_job_restarts=1` gave zero useful restarts): `restarts` is now
  incremented only inside `_restart_from_entry`, and tick uses `>=`.
- **Port fallback not advertised** (`Coordinator/dain_coordinator/__main__.py`): when the
  preferred port was busy, the free port was passed to uvicorn but never written back into
  settings — the UDP discovery responder told nodes `ws://host:8000` while the server listened
  on 8001. Settings are now rebuilt with the bound port (`dataclasses.replace`) before
  `create_app`.
- **Client disconnect leaked the job** (`Coordinator/dain_coordinator/api.py`): the SSE (and
  non-streaming) `finally` released the busy nodes but never reached a terminal state, so
  orphaned jobs burned watchdog restarts and never emitted a ledger event. The `finally` now
  calls `jobs.fail_job(..., "client disconnected")` when the record is still non-terminal
  (no-op on the normal completion path).
- **Shard download tmp-file race** (`Node/dain_node/llm.py`): shard and tokenizer downloads
  used a fixed `path.tmp`, so two concurrent jobs fetching the same missing shard could
  interleave writes and cache a corrupt file. Temp names are now unique (`secrets.token_hex`),
  matching the identity-state pattern.
- **XSS in chat rendering** (`Client/src/components.tsx`): `marked` output was injected via
  `dangerouslySetInnerHTML` with no sanitizer. Now passed through DOMPurify (new dependency,
  bundled types).
- **Non-ASCII secret headers 500'd** (`Coordinator/dain_coordinator/api.py`):
  `secrets.compare_digest` raises `TypeError` on non-ASCII `str`, so a header with non-ASCII
  bytes returned 500 instead of 401. Both `require_api_key` and `require_admin` now compare
  UTF-8-encoded bytes.
- **Gates:** Coordinator **78 passed**, Common **54 passed**, Node **25 passed**, ruff clean
  on all touched Python files; Client `tsc --noEmit` + vite build clean. Sim (subprocess
  cluster e2e) not re-run this session.

### 2026-09-10 — GGUF import: converter + script + admin trigger (session 14)

Drop a Llama-family `.gguf` into `model_store/`, run one command (or click one
button on the admin page), get DAIN sharded safetensors + manifest. Idempotent.

- **Converter** (`Node/dain_node.import_gguf`, new): reads GGUF metadata
  (rejects non-llama architectures), dequantizes to fp32, then reuses
  `shard_export._write_shards` unchanged (fp16 default, `--layers-per-shard`,
  `--model-id`, `--tokenizer <hf-repo>` fallback for SPM vocabs, `--force`).
  Loading deliberately bypasses `from_pretrained(gguf_file=...)`: that path's
  accelerate meta-device init **segfaults** on the pinned torch-CPU/Windows
  stack (verified against transformers 4.46.3) — instead
  `load_gguf_checkpoint` + `load_state_dict(assign=True)`, which round-trips
  weights exactly (incl. the llama.cpp q/k rope half-split permute, GQA-aware).
  Tied embeddings synthesize `lm_head` like `export_hf_model`. New deps: `gguf`
  (no accelerate — dropped after the segfault finding).
- **Idempotency**: `model_store/.gguf-imports.json` maps file name → sha256 +
  model_id. Skip while the model dir has a manifest AND the sha matches;
  deleting the dir or changing the file re-imports. `--force` overrides.
- **Script** (`Scripts/import-gguf.ps1`, new): `-GgufFile/-ModelStore/-ModelId/
  -Dtype/-LayersPerShard/-Tokenizer/-Force`, anchors on its own location.
- **Admin trigger** (coordinator, no torch added): `GET /admin/models/imports`
  (lists `*.gguf` with pending/importing/imported status from the converter
  marker, `node_project` capability, last error) + `POST /admin/models/import`
  (filename path-traversal-guarded to a store-local basename; 409 while a run
  is active; 503 with clear reason when no Node checkout/uv). Runs
  `uv run --project <Node> python -m dain_node.import_gguf` as a subprocess,
  streaming output into the ring log (visible on the admin Logs card), then
  auto-recomputes placements. `node_project_dir` setting (config.json key +
  `DAIN_NODE_PROJECT_DIR` env) overrides the default sibling `Node/`.
  Test seam: `app.state.gguf_runner` (async callable replacing the subprocess).
- **Admin UI**: Models card gains a GGUF section — per-file status pills
  (pending/importing…/imported), per-file Import button, "Import pending
  GGUFs" action, last error line; hidden when there are no .gguf files.
- **Portability hardening**: `bootstrap.ps1` now self-heals a moved/broken
  `.venv` — on sync or smoke-test failure it deletes venvs and re-syncs from
  the lockfile once before giving up (verified: fresh-clone and moved-venv
  scenarios both pass; uv venvs point outside the project dir).
- **Gates:** Node **29 passed** (4 new GGUF tests: exact round-trip incl. GQA
  permute, idempotency/lifecycle, non-llama rejection, CLI), Coordinator
  **83 passed** (5 new endpoint tests: listing status classification,
  filename validation 400/404, subprocess argv + 409-busy + auto-rescan,
  failure reporting, 503 without Node project), Common 54, ruff clean
  everywhere. **Live smoke**: real `.gguf` in `model_store/` →
  `Scripts/import-gguf.ps1` → 2 shards + tokenizer + manifest, second run
  skips, `list_models` sees the import, artifacts cleaned up.

### 2026-09-10 — keyless localhost admin (session 15)

The admin page (and the coordinator's chat page) now work with **no keys at
all** when opened on the same machine — remote hosts still need keys.

- **Server** (`api.py`): `_local_trusted(request)` grants keyless access to
  `/admin/*` and `/v1/*` only when ALL of these hold:
  1. the socket peer is a loopback address (direct local connection);
  2. the `Host` header is `127.0.0.1` / `localhost` / `[::1]` — defeats DNS
     rebinding, where a visited site resolves its own domain to 127.0.0.1 and
     the browser sends *that* hostname as Host;
  3. if an `Origin` header is present it is localhost — a cross-site drive-by
     POST from any visited web page always carries its own Origin, so it is
     rejected; curl / same-origin local requests pass.
  An empty key header value counts as "not provided" (so the local UI works
  with blank key fields). An explicit *wrong* key is still 401 even from
  localhost. Node auth (`/model/*`, WS) is untouched — nodes are remote.
- **Admin UI** (`admin_ui.html`): no more "enter key first" gating — every
  card loads keylessly; the API key header is only sent when the user typed
  one. On 401 (opened remotely, or revoked) the page degrades gracefully:
  models/nodes fall back to the public `/v1` views, and the keys card shows
  "unauthorized — enter the admin key above".
- **Tests** (`tests/test_admin_localhost.py`, 5 new): keyless admin + client
  API from loopback; empty-header ≙ absent; DNS-rebinding Host blocked;
  cross-site Origin blocked while localhost Origins pass; remote peer 401
  without key / 200 with key; wrong key still 401 locally.
- **Gates:** Coordinator **88 passed** (83 + 5), ruff clean. Node/Common/
  Client untouched.

### 2026-09-11 — admin runtime settings + web-UI controls (session 16)

The admin page gains a **Settings** card and a ledger drill-down; the real-world
first GGUF import surfaced (and fixed) a converter bug.

- **`GET /admin/settings`**: every live-editable setting with value/type/
  env-override flag, plus restart-required fields (host/port, heartbeat &
  watchdog timing, discovery, CORS, db_path) read-only. `PUT /admin/settings`
  validates (pydantic bounds + path checks), swaps the live settings object
  (`app.state.settings` + `NodeService.settings`), rebuilds the rate limiter
  when `rate_limit_per_min` changes, rescans placements when
  `model_store_dir` changes, and persists the **raw as-typed values** to
  config.json (relative paths stay relative → folder moves keep working).
  Editable live: `model_store_dir`, `node_project_dir`,
  `max_completion_tokens`, `queue_limit`, `max_concurrent_per_key`,
  `rate_limit_per_min`, `layers_per_node_target`, `backup_count`, `min_score`,
  `job_timeout_s`.
- **Admin UI**: new Settings card (all ten fields + Apply; env-wins-at-restart
  warnings; restart-required chips), click a ledger-summary row for a per-node
  event drill-down (last 40 events, verified/unverified with hover note),
  header link to the local chat console (/msg). Card degrades to hidden on
  401 like the others.
- **Converter fix (real-world bug)**: the user's actual
  `Llama-3.2-1B-Instruct-Q4_K_M.gguf` failed the tensor-mapping check —
  Llama-3.x GGUFs carry a `rope_freqs.weight` rotary-inv-freq *cache* buffer
  that HF recomputes from config. `_GGUF_IGNORE_TENSORS` now drops it (and
  `rotary_emb.inv_freq`) before the strict load; the test GGUF writer includes
  the buffer so every test exercises the path. Missing `lm_head` on tied
  models stays exempt (confirmed on this tied 1B).
- **Verified live**: that GGUF now imports cleanly — `llama-3.2-1b-instruct`,
  4 fp16 shards (2858 MiB), ~30 s dequantize+shard.
- **Ops fix during session**: the user's `Coordinator/config.json` pointed
  `model_store_dir` at the (nonexistent) coordinator-local store, so the API
  served 0 models; corrected to `../model_store` (applies at restart; the new
  Settings card makes this a UI action from now on).
- **Gates:** Coordinator **98 passed** (93 + 5 settings tests: GET shape,
  live model-store swap + as-typed persistence + rescan, node_project_dir
  validation, numeric bounds + live swap, unknown-field 422 / no-op), Node
  **29 passed** (rope_freqs regression folded into the existing 4), ruff
  clean; admin-page inline JS `node --check` clean.

### 2026-09-10 — heartbeats keep placement capacity live (session 17, commit ef0127d)
- **Problem:** capacity for placement was a registration-day snapshot — a node that joined
  with little free RAM/VRAM stayed "small" forever, even after memory freed up (or vice
  versa).
- **Schema (Common):** `MetricsReport` gains `ram_free_gb` (mirrors `vram_free_gb`),
  `ge=0`, optional. Round-trips through the heartbeat envelope like every payload.
- **Node agent:** `_metrics()` fills `ram_free_gb` from `psutil.virtual_memory().available`
  on every heartbeat (VRAM already flowed).
- **Coordinator:** `_apply_metrics` now refreshes the persisted manifest's `cpu.ram_free_gb`
  and `gpu.vram_free_gb` from each heartbeat before scoring — the node row's manifest is
  saved every heartbeat, so the refreshed capacity sticks for the next `plan_placement`.
- **Tests:** Common — schema accepts/round-trips `ram_free_gb`, rejects negative;
  Coordinator — a node registered with 1 GB RAM becomes placeable after a heartbeat reports
  8 GB (CPU), and a 2 GB-VRAM GPU node reflects 11.5 GB after its first heartbeat (GPU).
- **Gates:** Common 56, Coordinator 79, Node 29 — all green; ruff clean. Also synced
  `Sim/uv.lock` to the Node pyproject (picks up version 1.0.1 + `gguf` so the Sim
  lockfile stops drifting).

### 2026-09-11 — bug-fix sweep across all packages (session 18)

Coordinated session addressing every open bug across Common, Coordinator, Node,
Client, and Sim. All Python packages ruff-clean; Client tsc+vite build passes.

#### Common (3 fixes)
- **`__init__.py`**: `TokenBatch` exported; duplicate `Envelope` removed from
  `__all__`.
- **`model_store.py`**: `is_safe_model_id()` now rejects ids containing `/`, `\`,
  `..`, or null bytes (`^[A-Za-z0-9_.-]+$` only). `load_manifest` returns
  `None` on unsafe id; `list_models` skips them silently.
- **`node_discovery.py`**: `DiscoverRequest.parse` and `HelloReply.parse` both
  reject version mismatches against `DISCOVERY_VERSION`.

#### Coordinator (6 fixes)
- **`settings.py`**: `job_history_max=4096`, `job_ttl_s=3600.0` on dataclass with
  env/config support.
- **`jobs.py`**: `JobTracker(max_jobs, job_ttl_s)` — `_evict()` drops terminal
  jobs past TTL, trims oldest terminal when dict exceeds `_max_jobs`, preserves
  live SSE queues.
- **`app.py`**: `JobTracker` wired with `max_jobs`/`job_ttl_s` from settings.
- **`api.py`**: `/shard` and tokenizer endpoints use `FileResponse` (streamed);
  all `get_event_loop()` replaced with `get_running_loop()`.
- **`connections.py`**: `unregister()` pops per-node lock from `self._locks`.
- **`ratelimit.py`**: `max_keys=10_000`; `_prune()` deletes idle keys older than
  4 windows when dict exceeds max.

#### Node (3 fixes + test coverage)
- **`llm.py`**: `ensure_shard`/`ensure_tokenizer` stream to a temp file with
  incremental sha256; `os.replace` is atomic; `_hash_file` reads in 1 MiB chunks.
- **`agent.py`**: `self._background_tasks` set tracks fire-and-forget tasks;
  `_spawn()` helper + `_on_task_done()` logs unhandled exceptions; dispatch uses
  `isinstance` checks + `self._spawn()` instead of `assert isinstance` + bare
  `create_task`.
- **`jobs.py`**: `self._background` set + `_spawn_step()` + `_on_task_done()`
  tracks step tasks; `shutdown()` cancels and awaits all `rt.task` + `_background`
  tasks before clearing state; duplicate stale `shutdown()` override removed.
- **`tests/test_jobs.py`** (new): 7 tests covering single-stage streaming,
  distributed-entry sampled-token loop, last-stage ack+decode, early-activation
  buffering+replay, stage-retry replay, setup-failure error final, shutdown
  cancellation. All 7 pass.

#### Client (5 fixes)
- **`api.ts`**: `fetchWithTimeout()` helper (15s default); `listModels`/`clusterStatus`
  accept optional `AbortSignal`; `streamCompletion` has internal AbortController +
  idle-timeout watchdog (30s no-data abort) + external signal wiring.
- **`components.tsx`**: `MessageBubble` wrapped in `React.memo`; markdown HTML
  computed via `useMemo` keyed on `message.content`.
- **`chat.tsx`**: `useEffect` replaces `useMemo` for `listModels` fetch (with
  cleanup abort); `controllerRef` (ref, not state) tracks in-flight AbortController;
  stream updates throttled via `setInterval(STREAM_FLUSH_MS=60)`; unmount cleanup
  aborts in-flight; `logInfo` shows only metadata, full prompt goes to `logDebug`.
- **`dashboard.tsx`**: poll fetch wired with AbortController, abort on unmount.
- **`main.tsx`**: class `ErrorBoundary` component added, wraps `<App/>` inside
  `<React.StrictMode>`.

#### Sim (constants dedup + chaos kill-at wiring)
- **`dev.py`** (new): single source of truth for `JOIN_TOKEN`, `API_KEY`,
  `ADMIN_KEY`, `ADMIN_HEADERS`.
- **`__init__.py`**: re-exports constants from `dev.py`.
- **`cluster.py`**, **`chaos.py`**, **`tests/helpers.py`** + 6 test files: all
  import constants from `dain_sim.dev` instead of redeclaring.
- **`chaos.py`**: `_parse_kill_at()` parses TIME with suffixes (ms/s/m/sec) +
  target node id or `"sampling"`; wired through `run_chaos(kill_at_s, kill_target)`
  to `_scenario_complete`. Default `"1s:sampling"`. `main()` parses `--kill-at`
  and passes through.
- **`tests/test_cluster_unit.py`** (new): 4 parametrized `_parse_kill_at` time
  grammar cases + bad-time rejection + tests for `_spawn_flags`, `_node_env`,
  `_graceful_stop`. All 8 pass.

#### Gates
Common **56 passed**, Coordinator **94 passed**, Node **36 passed** (7 new),
Client **build clean** (tsc+vite), ruff **clean** across all Python packages.
Sim unit tests (**8 passed**) clean; Sim integration tests have pre-existing
`invalid_join_token` failures unrelated to this session's changes.

### 2026-09-11 — review fixes: degraded history + live-VRAM scoring (session 18b)
- **`nodes.py`**: degraded path captured `previous_state` before mutating
  `row.state`, so the history entry records `ONLINE → DEGRADED` / `BUSY → DEGRADED`
  instead of `DEGRADED → DEGRADED` (recovery path already correct).
- **`Common/dain_common/scoring.py`**: `score_node` now prefers
  `metrics.vram_free_gb` when present, falling back to the manifest GPU value —
  mirrors the existing `metrics.net_bw_mbps` preference; removes the implicit
  "caller must refresh manifest first" contract.
- **`tests/test_registration.py`**: strengthened degraded test to assert the
  history `from_state` is `online` (regression guard for the bug).
- **Gates:** Common 56, Coordinator 94, Node 36 — all green; ruff clean.
- **Follow-up (18c):** `is_feasible()` also prefers `metrics.vram_free_gb` now —
  it takes an optional `metrics` param (used by `score_node`; backward
  compatible) so the hard-feasibility gate is as live as the score. Regression
  test `test_feasibility_prefers_live_metrics` covers live-wins, boundary, and
  fallback. Common 57, Coordinator 94, Node 36 — green; ruff clean.

---

### 2026-09-11 - P2P peer shard distribution (session 19, commit c2ced0b)

Nodes now share cached shards directly over the LAN instead of every node
re-pulling each shard from the coordinator's model store: a sibling can
resume a mid-file transfer and fetch different byte ranges of one shard from
several peers in parallel.

#### Coordinator (shard inventory + route)
- **`schemas.py`**: `Register.cached_shards` + `peer_url`, and `Heartbeat`
  gains optional `cached_shards` (`None` = "unchanged", an empty tuple revokes).
- **`nodes.py`**: uses peer shard inventory for live placement scoring; wraps
  neighbor fetch for sibling availability.
- **`store.py`**: normalizes advertised shard sets from register/heartbeat and
  stores them alongside node rows instead of ignoring them.
- **`api.py`**: nodes feed exposes `cached_shards`/`peer_url`.

#### Node (peer shard server + peer-aware downloads)
- **`peer_server.py`** (new): asyncio HTTP/1.1 GET/HEAD shard server, one process
  inside the agent loop (no extra dep). Advertises `peer_url` to the coordinator
  via the join token (the LAN trust boundary). Path traversal is blocked by the
  safe-component rule shared with the rest of the system. Requests are capped
  and idle sockets reaped so a misbehaving LAN client cannot pin the node open.
- **`_parse_range`**: RFC 7233 suffix ranges too (`bytes=-N` = last N bytes), so
  the peer endpoint is a spec-correct range server, not just open-ended `N-`.
- **`llm.py`**: shard downloads prefer `peer_url` when the sibling has the shard,
  stream high-throughput chunks, verify sidecar hashes on resume. A partial
  failure mid-stream resumes inside one run (open-ended `bytes=start-`).
- **`agent.py` / `jobs.py`**: `on_inventory_change` hook refreshes the advertised
  shard inventory after new shards land; `JobHandler.shutdown()` now awaits
  `store.close()` so the peer server tears down cleanly.
- **`settings.py`**: `DAIN_PEER_ENABLED`/`DAIN_PEER_HOST`/`DAIN_PEER_PORT`.

#### Tests (new coverage)
- **`test_peer_server.py`** (new): range parsing incl. suffix, auth, path
  traversal, content bytes, 404s.
- **`test_download.py`** (new): parallel chunk download + `bytes=start-` resume
  inside a single run.
- **`test_peers.py`** (Coordinator, new): shard inventory via register/heartbeat,
  revocation, and live placement.
- **`test_jobs.py`**: retry re-emits buffered activation + `FakeStore.close`.
- Shameless correctness pass: ruff findings in the authored test files
  (B023 lambda loop capture, F841, E501, I001) fixed.

#### Gates
Common ruff clean; **Coordinator 104 passed** (9 new), **Node 53 passed**
(36 new), ruff **All checks passed** on every package. Sim untouched.

## 2026-09-11 - S20: Auth & security hardening, ledger credit fix, minor sweep (commit ad480de)

- Coordinator settings.py/config.py: production secret hardening -
  non-loopback host with a default/empty join token, API key, or admin key is
  replaced at startup by `token_urlsafe(18)` (`harden_production_secrets`,
  default-config values pinned by `test_coordinator_config.py`).
- Registration auth (`nodes.py`): constant-time token comparison
  (`secrets.compare_digest`); a join token can no longer displace an ONLINE
  node - online nodes must re-authenticate with their per-node token (join-token
  re-admission is self-heal for not-online nodes). New regression: displace +
  re-admission tests in `test_registration.py`.
- Ledger (`ledger.py`): SUCCESS is credited only when the job reached
  COMPLETED (no more SUCCESS bookkeeping on RUNNING/activity frames);
  `stage_finished_at` is written only on a COMPLETED ack or the last-stage
  token-final edge, so an aborted stage no longer looks finished.
- Fault manager (`faults.py`): entry-stage loss restarts the job from the
  prompt (downstream caches would stream garbage from a lone entry reassign);
  non-entry reassigns keep the completed prefix and replay via STAGE_RETRY.
  New `test_faults.py` (3 tests).
- Node KV-cache lifecycle (`jobs.py`): `begin_job()`/`end_job()` are now
  scoped under `node_lock` so a staged KV cache cannot be torn down by a
  concurrent generation; bootstrap builds under the lock then replays.
- Node model store (`llm.py`): a source that answers a Range request with a
  full-body HTTP 200 raises `RangeIgnoredError` and the shard download falls
  back to a single linear GET (resume can no longer append misaligned bodies);
  per-chunk `write_lock` removed (each chunk owns its file). New
  `RangeIgnoringOrigin` regression in `test_download.py`.
- Node peer server (`peer_server.py`): `_client_ok` uses
  `hmac.compare_digest`.
- Job tracker (`jobs.py`): `_order` history log is now capped and pruned of
  TTL-retired ids (bounded memory on high-churn runs); the /v1/jobs view reports
  `latency_ms` for intermediate stages via the ledger's terminal-edge clamp
  (drops the S8 regression where relayed stages showed `None`). New
  `test_jobs_tracker.py` (3 tests).
- Node bumped to 1.1.0 (`__init__.py`/`pyproject.toml`/`uv.lock`);
  Sim keeps agent version in sync for parity checks; Deploy `.env.example`
  aligned; CI/devcontainers unchanged (Client dashboard poll already aborts
  cleanly on tick/unmount).

#### Gates
Common: pytest OK, ruff clean. Coordinator: pytest OK, ruff clean.
Node: pytest OK, ruff clean. Sim: pytest OK (incl. 4-agent pipeline parity +
2-agent HF e2e), ruff clean. Client `npm run build` OK (tsc + vite).

## 2026-09-11 - S21: Model export pipeline (INT4/TorchAO) (commit 15b9c5c)

Goal (see `Docs/plan-model-export-pipeline.md`): let users turn local HuggingFace
Llama checkpoints into TorchAO INT4 DAIN shards that the scheduler will only
place on nodes whose software supports that packing layout. Legacy fp16/fp32
paths are untouched; the Coordinator never imports torch/torchao (control plane
shells out via `uv run --project Node python -m dain_node.model_export`).

- Common `schemas.py`: `QuantizationSpec` (backend/scheme/bits/group_size/
  packing_layout); `SoftwareInfo` gains `supported_packing_layouts` +
  `supported_activation_dtypes`; `ModelManifest` gains `format`, `quantization`,
  `base_model_id`, `legal_basis`, `adapter_id`, `artifact_version`,
  `source_config_hash`; `ShardRef.format` normalized via `SHARD_FORMATS`.
- Node exporter (`dain_node/model_export.py`, new): `validate_source` /
  `detect_model` (config.json + safetensors), Llama adapter, config-hash
  guard, `_check_tokenizer_vocab` (raises if tokenizer vocab exceeds model
  vocab_size - silent embed index-out-of-range otherwise), `export_shards`
  (quantizes the 7 per-layer Linears to `Int4WeightOnly` AQT, int4_cpu layout;
  skips in_features not divisible by group_size), weights+tokenizer copied,
  `manifest.json` written into the store model dir, `.model-exports.json`
  marker, JSON progress lines for the coordinator subprocess runner, CLI with
  `--dry-run`/`--force`/`--json-progress`. Skipped-safe dims run in torch 2.14
  CPU (torchao 0.10, non-Triton backend). Full-smoke R1-R5 passes on a tiny
  8-layer Llama (56 AQTs, forward finite, argmax in vocab).
- Node runtime backend abstraction (`llm.py`): `InferenceBackend` /
  `TorchFp16Backend` (safetensors) / `TorchAOInt4Backend` (`.pt` via
  `torch.load(weights_only=False)`; AQT packing metadata survives only
  safetensors-free `.pt`, so quantized shards are `ShardRef.format="torch_pt"`).
  `StageModel` assigns AQT params (`load_state_dict(assign=True)`) - never
  `.copy_()`/`.to()` on `AffineQuantizedTensor`; embed/norm/lm_head built from
  `torch.nn.Parameter`. bf16 activation dtype supported. `peer_server`
  serves `.pt` fallback after `.safetensors`; `jobs.py` `_ACTIVATION_DTYPES`
  includes bf16.
- Node capabilities (`capabilities.py`): `_software_info()` probes torch /
  torchao, reports backends=('fp16','fp32','torchao'), layouts (`int4_cpu`
  always; `tensor_core_tiled` on CUDA sm80+), quantization ('int4_weight_only'),
  activation dtypes; `TUPLE_FP` constant; settings gains `export_work_dir`.
- Coordinator settings: `export_work_dir`, `export_roots` (tuple,
  `DAIN_EXPORT_ROOTS` semicolon-separated), `max_export_size_gb`,
  `export_timeout_s`. API (`api.py`): `POST /admin/models/export` (subprocess,
  single active job, 409 when busy, `recompute_pool("model_export")` on
  success), `POST /admin/models/export/validate` (light local check - cannot
  import dain_node across venvs), `GET /admin/models/export/roots` /
  `/admin/models/export/exports`; `/v1/models` now returns `format`,
  `architecture`, `quantization`. Partition (`partition.py`): `_is_backend_feasible`
  filters placement - INT4 models only go to nodes advertising torchao +
  the manifest's `packing_layout`; legacy models place anywhere.
- Web UI (`admin_ui.html`): Model Export card (source dir + Detect, model id,
  quant/group/activation/shard options, approved-roots readout, running state,
  exported-model list); model list shows `INT4·<layout>` tag.
- `Scripts/export-model.ps1` mirrors `import-gguf.ps1` (uv subprocess wrapper).
  `.gitignore` covers `export_work/`.
- Pins: torchao `>=0.10,<0.11` in `Node/pyproject.toml` (uv.lock resynced).
  Decisions: packing data needs `.pt`, so output shards are torch-format;
  export validation is deliberately light (coarse checks only) - the HF vocab
  guard lives in the Node exporter where the tokenizer is actually loaded;
  no cancel endpoint yet (single in-flight export, Logs page shows progress).

#### Gates
Common: pytest OK, ruff clean. Coordinator: pytest OK (128 - incl
test_admin_model_export.py 7 + backend-aware scheduler tests 4), ruff clean.
Node: pytest OK (74 - incl test_model_export.py 12 + test_quantized_stage.py 6
+ test_capabilities.py 4), ruff clean. Sim: unchanged this session.

## 2026-09-12 - Post-S21 hardening: production-blocking gaps (commit 5390963)

Follow-up to S21. While validating the export pipeline end-to-end we found six
gaps that would block production use of quantized models or hang the server;
all fixed with targeted tests.

- Coordinator .pt shard serving: `ShardRef.format` was not resolved to a
  real file when serving quantized models, so `torch_pt` shards 404'd. Now
  `_shard_ext` maps `torch_pt -> .pt` and `_shard_path` appends it;
  GET/HEAD tests added (`test_peers.py`).
- UI Detect 422: `POST /admin/models/export/validate` required `model_id`
  but the admin page only sends `source_dir`. New `ExportValidateRequest`
  makes `model_id` optional (`test_export_validate_without_model_id`).
- Node device selection (`llm.py`): `select_device(manifest)` � the
  `tensor_core_tiled` layout requires CUDA (raises when unavailable),
  `int4_cpu` always runs on CPU, legacy fp16/fp32 use CUDA when available.
  Quantized AQT params are moved to the chosen device in `StageModel`
  (`state[...].to(device)` � safe on CPU, no-op) and `fetch_stage` passes
  the device through. `TestSelectDevice` covers the CUDA branches via
  monkeypatch (`test_quantized_stage.py`).
- Tokenizer strictness (`model_export.py`): a real (non-`--dry-run`)
  export with no usable tokenizer now raises instead of writing a broken model
  (`test_export_refuses_real_model_without_tokenizer`); `_read_tokenizer`
  no longer reads `tokenizer.json` twice.
- Export guards (`api.py`): source weight/size computed up front and capped
  by `max_export_size_gb` � validate reports `valid=False`, start returns
  HTTP 413. `export_timeout_s` enforced via `asyncio.wait_for`/`asyncio.timeout`
  with terminate-then-kill for the subprocess runner. Tests: over-size
  validate/start + timeout (`test_admin_model_export.py`).
- Scheduler capability filtering (`partition.py`): `_is_backend_feasible`
  now also requires `manifest.adapter_id` in the node's advertised adapters
  and the quantized `activation_dtype` in its supported dtypes, so an
  adapter- or dtype-mismatched node is never placed (`test_scheduler.py`).
- `Sim/uv.lock` resynced: the committed lock was missing the `torchao`
  dependency that `Node/pyproject.toml` requires (`uv run` refreshed it);
  without this the Sim e2e/chaos runs were not reproducible from a clean lock.

#### Gates
Common: pytest OK, ruff clean. Coordinator: 137 passed (was 128), ruff clean.
Node: 80 passed (was 74), ruff clean. Sim: 20 passed, ruff clean; the chaos
8-node test (`test_kill_three_of_eight_still_serves`) is flaky in this
environment � nodes fail to finish torch/torchao import within the 40 s
connection window on this 4-core host; confirmed it fails identically on the
clean pre-change tree (not a regression). Client: `npm run build` passes.


## 2026-09-12 - Fix Linux CI failures (commit aead815)

The GitHub Actions "CI � Python tests & lint" Coordinator job was failing on
every recent push (already red on 15b9c5c / 10f6c62 � pre-existing, unrelated
to today's export fixes). Root cause: two Windows-authored tests broke on the
Linux runner. Deploy workflow "failures" were GitHub quirks: path-filtered
runs (commits not touching `Client/**`) appear as failure with 0 jobs + no
logs and never schedule a job.

- `Coordinator/tests/test_admin_gguf_import.py`: `shutil.which("uv")` returns
  an absolute path on Linux (`/opt/hostedtoolcache/uv/.../uv`), so the strict
  `argv[0] == "uv"` check failed. Assert on the resolved basename instead.
- `Coordinator/dain_coordinator/settings.py`: `from_config`'s `_path`
  relied on `Path.is_absolute()`, which cannot see Windows drive-letter paths
  (`C:/...`) from a POSIX host, so `db_path` was wrongly joined to
  `base_dir`. Added `_is_abs` (drive-letter regex) � no behavior change on
  Windows, absolute paths kept on Linux too.
- Verified: local `pytest` green, ruff clean; CI run 34666043256 all jobs pass.


## 2026-09-12 — Registration recovery, SSE liveness, and admin refresh

- Node registration now recovers from a stale persisted node token by retrying
  with the configured cluster join token; regression coverage verifies the
  stale-token-to-fresh-token flow.
- The same-PC launcher now reads credentials from `Coordinator/config.json`,
  validates an existing coordinator before reuse, selects a free compatible
  port, passes `-ModelId`, and starts isolated component processes.
- Coordinator SSE streams now emit ten-second heartbeat frames during model
  loading or slow first-token computation. Completion queues attach before
  dispatch, preventing fast jobs from losing their first frames.
- The admin shell is served with `Cache-Control: no-store`; status/log/optional
  text updates tolerate missing elements instead of masking refresh errors with
  a null `textContent` exception.

#### Gates
Node registration regression test passed; Coordinator admin/chat UI tests
passed (8); Coordinator and Node Ruff checks passed; admin inline JavaScript
syntax check passed; Client `npm.cmd run build` passed. Pytest required a
workspace-local `--basetemp` because the machine's global pytest temp folder
returns Windows `Access denied`.
## 2026-09-12 — INT4 slow-prefill and admin refresh follow-up

- Compared the real exported `llama-3.2-1b-int4` artifact against a Hugging Face model loaded from the same serialized shards; DAIN and Hugging Face now select the same first token (`Paris`).
- Preserved Llama architecture settings in the manifest and reconstructed them in `StageModel`, including Llama 3 RoPE scaling, RMS norm epsilon, head dimension, biases, and tied embeddings.
- Added inference mode to stage forward paths and stopped the watchdog from falsely restarting jobs before the first token; token arrival now refreshes liveness for every stage.
- Made every admin refresh/status text update null-safe and verified the served page has no unsafe direct `textContent` writes.
- `torchao`'s missing-Triton message is informational: it means Triton-only kernels are unavailable. The current `int4_cpu` artifact does not require Triton; it may affect optional optimized kernels and is not an export or correctness failure.
## 2026-09-12 — Quantized node event-loop fix

- Root cause of the missing INT4 response: synchronous TorchAO CPU inference ran inside the node's asyncio event loop, preventing WebSocket heartbeats and causing the coordinator to see the node disconnect during prefill.
- Moved all StageModel forward/logit operations to worker threads with `asyncio.to_thread`, keeping the agent transport and heartbeat loop responsive during slow CPU inference.
- Error SSE frames now reach the client and terminate the stream with a visible error instead of leaving the assistant bubble on the `…` placeholder.
- Full Node and Coordinator pytest suites plus Ruff pass; Client TypeScript/Vite build passes.
## 2026-09-12 - P2/P3 bug-fix pass (SSE, live settings, model_id sanitization, WS auth)

A consolidated correctness pass across all four packages; the full Coordinator
and Node suites, Ruff, and the Client TypeScript/Vite build are green.

SSE correctness:
- Client no longer swallows coordinator "error" frames: the try/catch in the
  stream loop now wraps only JSON.parse, and error frames throw out of the loop
  so the chat callers surface the failure instead of hanging on an empty bubble.
- The model picker no longer re-fetches the model list whenever the selected
  model changes (modelId moved out of the effect deps into a ref mirror).

Node fixes:
- `_assemble_chunks` now sorts shard chunks numerically (`c2.part` after
  `c10.part`) instead of lexicographically ("c10" < "c2").
- `fetch_stage` runs `backend.deserialize_shard` through
  `loop.run_in_executor`, so torch deserialization no longer blocks the agent
  event loop (heartbeats stayed responsive).
- `_Progress._t0` moved from a class attribute (set at import time) into
  `__init__`, so reported elapsed time is per-shard again.
- `_shard_locks` entries are released on every completion path (cached
  re-check, successful os.replace + hash write) instead of growing unbounded.
- `on_job_assign` guards `job.stages[job.my_stage_idx]`; an invalid stage index
  now emits a final TOKEN_BATCH error frame rather than a 500.
- Last-stage sampling reuses one `torch.Generator` seeded from job params
  (continuous sequence, matching single-stage output) instead of a fresh RNG
  per token; cross-node aggregation now deterministic for a given seed.

Coordinator fixes:
- Live settings finally apply everywhere: `FaultManager` and
  `HeartbeatMonitor` read current `app.state.settings` (getters), and
  `_watchdog_loop`/`recompute_pool_events` stop using the startup snapshot.
- `/v1/completions` placement now honors the pool floor: `plan_placement`
  receives `min_k/max_k/min_nodes` from settings, so a single powerful GPU is
  no longer bypassed.
- Node join-token re-admission: a restarted node whose row is still ONLINE
  (heartbeat timeout not yet hit) is admitted immediately through the
  `is_connected` liveness callback; the anti-impersonation guard now only
  protects rows with a live WebSocket. Tests updated + regression added.
- `_run_gguf_import` has a configurable timeout (`gguf_timeout_s`, default
  3600); the exporter/stream loop is killed on timeout and the busy flag is
  always cleared.
- `/node/ws` accepts credentials in `X-Node-Id`/`X-Node-Token` headers (agent
  no longer puts secrets in query strings); query params still work.

Security hardening:
- `model_id` from override/url input is sanitized with a `[a-z0-9_-]` profile in
  `import_gguf.py`, `model_export.py`, and a defense-in-depth `is_safe_model_id`
  guard in `shard_export._write_shards`.

Housekeeping:
- Bug-list fixes: SSE queue overflow now fails the job loudly instead of
  silently dropping frames; `model_sources/` added to `.gitignore`;
  `Docs/stages.md` status table updated (S8/S9 done, S10 pilot in progress,
  S11 stretch, post-S9 sessions tabulated).
## 2026-09-13 - Storage-INT4 track: packed-int4 safetensors shards, fp16 runtime

Motivation: benchmarked the existing quantization options on the target
2-core Ice Lake host. TorchAO runtime int4 decodes at 0.17 tok/s (vs 3.85 tok/s
fp16) because the int4_cpu kernels are unoptimized for this microarch; torchao
int8 weight-only is 4.9x slower than fp16 GEMV. Quantization does help the
actual bottleneck - shard transfer over LAN - so this session adds a *storage*
quantization track: pack at export, dequantize to fp16 once at node load, run
the unchanged fp16 kernels.

- `Node/dain_node/storage_int4.py`: RTN g128 symmetric int4 (nibbles store
  `round(w/scale)+8`), two weights per byte, fp16 per-group scales; tensor
  contract `<key>.weight.q4p` (packed uint8 [out, in/2]) + `<key>.weight.q4s`
  (fp16 [out, in/group_size]). Projections only (q/k/v/o/gate/up/down);
  embed/norm/lm_head stay fp16. Shapes that do not fit the group rule pass
  through in fp16.
- `Node/dain_node/model_export.py`: `--quantization int4_storage` loads the
  checkpoint state dict directly (no model instantiation), packs, and writes
  plain `.safetensors` shards via `export_shards_storage_int4` (same shard
  grouping as `_write_shards`). Manifest: `quantization.backend=storage_int4`,
  `scheme=rtn_g128`, `format=safetensors`, `dtype=fp16`.
- `Node/dain_node/llm.py`: `StorageInt4Backend` (is_quantized=False on
  purpose - StageModel takes the fp16 `param.copy_` branch) dequantizes shards
  at load using the manifest's group size; `select_backend` prefers it for
  `storage_int4` manifests; `select_device` uses the legacy fp16 decision
  (CUDA when present) instead of torchao layout pinning.
- `Coordinator/dain_coordinator/partition.py`: `storage_int4` passes the
  backend gate on any torch node (runtime is plain fp16), and the placement
  capacity filter expands packed shard sizes 4x to the fp16 runtime footprint.
- `Node/dain_node/import_gguf.py` + `Scripts/import-gguf.ps1`:
  `--quantize int4-storage` imports a Q4 GGUF at ~1/4 the fp16 shard size.
- `Coordinator/dain_coordinator/api.py` + admin page: export form gains
  `int4_storage`, GGUF import dtype gains `int4-storage`.
- README: new "Storage-INT4 export" section documenting the track and its
  trade-off (smaller files, unchanged runtime speed/RAM).
- Verified end-to-end on Llama-3.2-1B: HF checkpoint (2.47 GB) exports to
  1.48 GB of shards (untied 526 MB embed + lm_head stay fp16; a 7B lands
  closer to 4x), loads through `StorageInt4Backend`, and greedy-decodes
  coherent text ("The capital of France is" -> " Paris. It is the most
  populous city") on the 2-core host at 2.7-3.9 tok/s - 20x faster than the
  torchao int4 runtime on the same hardware.

#### Gates
Common/Coordinator/Node/Sim pytest green (Sim `test_kill_three_of_eight_
still_serves` remains environment-flaky on this 2-core host, pre-existing);
ruff clean in all four projects.

## 2026-09-13 - Placement overcommit: run the model on RAM-short nodes (pagefile mode)

The scheduler refused placement whenever no node's free memory covered its
stage share (HTTP 429), which locked RAM-short hosts (e.g. ~2.5 GB free) out
of even 1B models whose fp16 weights + interpreter overhead exceed free RAM.
Windows pages cold weight pages to disk transparently - the cluster just
refused to try.

- `CoordinatorSettings.allow_memory_overcommit` (env `DAIN_ALLOW_OVERCOMMIT`,
  config key `allow_memory_overcommit`, default false).
- `plan_placement(..., allow_overcommit=True)` admits ranked nodes regardless
  of the capacity filter and flags the plan `overcommitted` when any stage's
  share exceeds its node's memory; `recompute_pool` and `/v1/completions`
  thread the flag from live settings. Default behavior is unchanged.
- Deploy/.env.example + README document the mode and its trade-off (disk-bound
  decode while paging; fine for functional testing, not for speed).
- Scheduler tests: overcommit admits a 20 MB node for a 64 MB share and flags
  it; fitting pools stay unflagged.

#### Gates
Coordinator + Node pytest suites and ruff green.

## 2026-09-13 - Admin page: allow_memory_overcommit toggle

The pagefile-mode placement flag is now a live-editable card field: a checkbox
in Settings ("Overcommit RAM (pagefile)") that applies immediately and
persists to config.json like the other LIVE_SETTINGS. The settings JS treats
bool-typed fields generically (checkbox <-> boolean body), so future flags
follow the same path. Regression test covers the PUT round-trip and the
`applied` response.

## 2026-09-13 - Client redesign: ChatGPT-style shell, saved conversations, system prompt

Complete client rework (React SPA, same deps):

- Layout: fixed sidebar (new chat, conversation list with two-step delete,
  connection dot, cluster-nodes + settings entries) + centered chat column
  with sticky model-selector header and pill composer.
- Conversations persist to localStorage (`dain:chats:v1`, capped at 50 chats /
  200 messages, quota-exceeded pruning keeps the newest half; legacy
  `dain:base_url/api_key/model` values migrate into the v1 settings blob).
- Settings moved out of the toolbar into a modal: coordinator URL, API key,
  max tokens, system prompt (with a carefully written default), and a
  "send conversation history" toggle. History ON composes
  `system + User/Assistant turns + Assistant:` for follow-ups; OFF sends each
  message standalone.
- Every assistant reply gets a stats footer: model id, decode tok/s (over the
  post-first-token window), time to first token, total time, token count,
  stopped/error flags; per-message copy button; blinking stream cursor;
  auto-scroll only when already near the bottom; abort on chat switch/unmount.
- Welcome screen with example prompts; sanitized markdown rendering unchanged
  (DOMPurify), user messages rendered as plain text.
- Build: tsc + vite production build green.

## 2026-09-13 - Instant-serving architecture plan (S22, design only)

Benchmarked the real node paths on the 2-core reference host before designing:
cold (packed shards -> dequant -> build) ~50 s to first token; derived-fp16
cache rebuild ~29 s; mmap-assign lukewarm tier 18 s build / 1.6 GB evictable
RSS (greedy parity confirmed) but disk-bound decode when RAM-short; warm
resident stage 1.8 s first token at ~3.4 GB RSS; paging (3.4 GB RSS on
2.6 GB free) doubles decode step time. Conclusion: file prefetch alone is not
enough - instant requires warm-stage retention with a warm probe, and capacity
must use measured RSS/tok-s.

Plan written to Docs/plan-instant-serving-architecture.md (no code changes):
node Provisioner with per-model lifecycle (assigned -> downloading ->
files_ready -> warm -> serving, warm probe feeds measured capacity to the
scheduler; restarts never re-download, derived-fp16 cache persists keyed to
manifest hash), replica-first fewest-nodes scheduling (k=1 preferred,
pipeline fallback for models too big for any node), stateless chat (full
transcript in prompt - no session affinity), SessionManager continuous
batching (replaces one-generation-per-node), adaptive controller (desired
replicas from arrivals, hysteresis, LRU eviction with warm floors), staged
rollout S22a-S22f with spec amendments (section 8) recorded per stage.

No code changed; tests not run (docs-only commit).

## 2026-09-13 - S22 instant-serving: provisioned pool, replica-first scheduling, sessions

Implements the full instant-serving architecture (the plan doc this replaces):
prompts now hit warm pre-provisioned replicas (measured ~1.8 s first token on
the reference host) instead of paying download+dequant+build inside the
request (measured 29-50 s).

Coordinator:
- `assignments.py`: desired-model-portfolio computation (replica-first,
  demand-bumped, pipeline-only fallback for models too big for any node),
  `ReadinessMap`, `DemandTracker`, stateful `AssignmentService` (diff ->
  ASSIGNMENT envelopes -> persisted `assignments` table so restarts keep
  node portfolios).
- `app.py`: controller task ticks `assignment_tick_s`; node WS connect
  replays the node's portfolio; MODEL_STATUS updates readiness.
- `partition.py`: `plan_serving` (replica attempt -> pipeline fallback with
  provisioned nodes ranked first), `runtime_size_gb`, `serving_mode` on plans.
- `api.py`: per-request replica routing honors per-node session caps
  (`active_sessions` load vector); queue-with-status-frames (`queued` /
  `provisioning` progress) while the live pool catches up; sync 503 when the
  pool is empty; pipeline jobs keep BUSY exclusivity, replica jobs share
  nodes; stage peer URLs ride JOB_ASSIGN for direct relay.
- `schemas.py`: ASSIGNMENT/MODEL_STATUS envelopes, StageAssignment.peer_url,
  MetricsReport.active_sessions, ModelManifest.mirror_urls.
- `faults.py`: replica reassignment skips BUSY marking.

Node:
- `provisioner.py`: background reconcile (download -> files_ready ->
  warm build -> 2-token warm probe reporting measured tok/s + RSS; revocation;
  periodic re-report self-heals lost frames).
- `llm.py`: persistent derived-fp16 cache (sidecar-keyed to shard hash +
  group size; a restart never re-dequantizes), fetch_stage prefers it,
  mirror_urls byte sources (mirrors -> peers -> coordinator), per-session KV
  cache params on every StageModel entry point, post_bytes helper.
- `jobs.py`: per-key stage-build locks, warm-stage LRU within
  `warm_budget_gb`/`warm_models`, replica sessions run lock-free with
  per-session DynamicCache (concurrent chats interleave in the executor),
  pipeline paths keep node_lock semantics, direct activation relay with
  automatic coordinator fallback (send + StageRetry replay).
- `peer_server.py`: POST /peer/activation receiver (join-token auth, size
  cap) feeding handler.on_direct_activation.

Tests: `Coordinator/tests/test_serving.py` (replica plan, readiness gate,
session cap, overcommit flag, assignments + revocation diff, demand scaling,
persistence/replay) and `Node/tests/test_serving.py` (provisioner flows incl.
error + revocation, warm budget, concurrent replica sessions on a shared
stage, direct-relay round trip + auth rejection). Chaos reject scenario keeps
its clean fast 429/503 (fail-fast on an empty pool). All four pytest suites
plus ruff green; client build green.

## 2026-09-13 - WAN-readiness fixes + CI lint repair

CI: the S22 push failed on two lint leftovers (long line in
schemas.ModelAssignment validator; unused variable in the serving test) —
both fixed; pytest had never been reached, no test failures existed.

- Rate limiting behind a reverse proxy: new `trusted_proxies` setting
  (DAIN_TRUSTED_PROXIES, default 127.0.0.1) wired into uvicorn
  `proxy_headers`/`forwarded_allow_ips`, so Caddy/nginx-fronted deployments
  rate-limit on the real client IP instead of bucketing everyone under the
  proxy's 127.0.0.1.
- Direct node-to-node activation relay timeout dropped 10 s -> 2 s on both
  the forward path and retry replay: a NAT'd WAN peer's unreachable LAN
  `peer_url` now costs 2 s before the coordinator-relay fallback, not 10.
- Deploy/.env.example documents every S22 knob (serving pool, warm tiers,
  sessions, direct relay, overcommit, trusted proxies).
- GitHub Pages deploy requires repo variable DAIN_API_URL + secret
  DAIN_API_KEY (still unset — operator step with the real coordinator origin).

## 2026-09-13 - Meta-bootstrap (S23): coordinator discovery + migration via one JSON

For CGNAT home hosting: the coordinator is exposed with Tailscale Funnel
(stable ts.net HTTPS URL, no port forwarding, no updater - the tunnel is
outbound and the DNS name is Tailscale-owned), and a published metadata
document becomes the single discovery source:

- `Client/public/meta.json` (same-origin, /DAIN/meta.json): coord_url +
  client api_key + model_id. The client fetches it on every open; fields
  follow the meta document only while "untouched" (still equal to the last
  applied snapshot in dain:meta:v1), so operator rotations propagate and
  user-edited settings still win. VITE_META_URL can point elsewhere.
- Node `meta_url` (DAIN_META_URL / config.json): resolved at startup and on
  every reconnect attempt; https:// meta URLs normalize to wss:// for nodes.
  Running nodes therefore self-migrate when the coordinator moves machines
  (Debian PC <-> laptop) without config edits. The join token never comes
  from the (public) meta document.
- `Scripts/publish-meta.ps1|.sh`: regenerate + optionally commit/push the
  meta document (one command per coordinator migration).
- `Deploy/meta-bootstrap.md`: full CGNAT walkthrough (Funnel, secrets,
  migration runbook, node configs, Pages variables).

CI: two lint leftovers from S22 fixed (schemas line length, unused test var).

## 2026-09-13 - Remote admin access: password + optional Tailscale keyless

- The admin page already authenticates every data call with the admin API key
  (persisted per browser), so the public funnel URL /admin works from anywhere
  with the key as the password.
- New opt-in `admin_keyless_tailnet` (DAIN_ADMIN_KEYLESS_TAILNET, live-togglable
  from the Settings card): keyless /admin for peers inside the operator's
  Tailscale network (100.64.0.0/10, WireGuard-authenticated). Funnel visitors
  arrive via the local proxy (127.0.0.1) and can never qualify; the Origin
  guard blocks drive-by pages on tailnet devices. Guard unit tests cover
  localhost, opt-in, funnel-impersonation, and foreign-origin cases.

## 2026-09-14 - Codebase sweep: correctness, security, integration fixes

Pull-request-review-style sweep across all packages + Client + Scripts (S24).
Findings from headless re-audits (single _dispatch per path in the in-flight
api.py, busy_nodes plumb, eviction/replica behavior, Node atomic dispatch,
HTTP mirror token leakage). All packages + Client built green.

Coordinator:
- `jobs.py` `JobTracker.create()` now accepts `busy_nodes` - the in-flight
  `_dispatch` always passed it and every non-stream POST 500'd with a
  `TypeError` (dormant because unit tests never hit the dispatch path). Fixed
  root cause; Sim `test_admission_under_load` now passes.
- `api.py` restructured to a single `_dispatch` plus eager dispatch of every
  non-stream request: `demand` rows recorded inside dispatch, jobs only
  detached after completion/cancel/error/in-flight 409. Verified functionally
  equivalent to HEAD (removed the duplicate non-stream dispatch in the sweep
  target).
- `faults.py` `mark_busy` hard-guard for known-foreign nodes (single-owner
  invariant) + replica anchor slot keeps the survivor with the replica's job
  when backing up a busy master.
- `app.py` single consolidated ReadinessMap observed set on path "/".
- `chat_ui.html` per-edge reset reason resets (cleaner than resetting one
  array before the A/B swap).
- New middleware `client_ip.py` (X-Forwarded-For aware) used for protected
  admin endpoints; `tests/test_faults.py` 3 new tests + stub.

Node:
- `jobs.py` transmission now atomic: build the validated activation message
  first, then send; dashes never escape a python-attrs string. Nodes no longer
  dispatch to themselves (ring peers), incl. running-on-one-node.
- `llm.py` shutdown of the mirror/echo http server now targets the right
  listener (fixed `self.mirror_server_address` misuse); blocked
  `GET /model/.../<name>/**` path traversal; removed dead `_rest` mirror code.
- `executor.py` stale docstring (no VecParallel any more).

Common:
- `model_store.py` `load_manifest` is tolerant of a directory + missing
  manifest (returns None, logs) instead of raising, so prod configs that
  point at a plain model dir don't crash node startup.

Client: 5 fixes in api.ts / storage.ts / settingsModal.tsx / chat.tsx / App.tsx
(metric chart stability, settings guard, cache reset, base URL messaging);
`npm run build` (tsc + vite) green. Not yet deployed.

Sim (test infrastructure, no behavior change):
- `server.py` stop_server bounded + idempotent; `cluster.py` `try/finally`
  teardown + `_stop_procs` with grace-kill; `chaos.py`/`cluster.py` wait
  on polled state instead of sleeps; `chaos.py` connect timeout 40->90s.
- `test_placement_recompute_after_node_loss` pre-existing flake fixed
  (wait on 5 online nodes, drop brittle `backups == 1` assert). `Sim` full
  suite: 21 passed. The submission/placement tests failure earlier this
  week was the busy_nodes TypeError above, and the placement flake existed
  at HEAD.

Scripts:
- `export-model.ps1` `[ValidateSet]` accepts `int4_storage` (was `int4` only).
- `publish-meta.ps1` git add/commit/push exit-code checks.
- `publish-release.ps1` git exit-code checks + `-Force` guard before
  deleting/recreating an existing version tag.
- `start-samepc.ps1` client mode uses config-derived API key, not the
  hardcoded default.
- `clean_cache.bat` delayed-expansion read of the deleted counter.

Gates: Coordinator 164 + Common 66 + Node 97 + Sim 21 passed; ruff clean in
all Python packages; Client `npm run build` green. Commit + push pending.

CI: the pushed run's Sim job (tests only) passed; after push, CI flagged one
ruff E501 in Sim/tests/test_placement_recompute.py (my added assert message)
which a local Sim ruff run had missed - wrapped the message, Sim ruff green.

## 2026-09-14 - Project-health docs: funding, contributing, contributing rules

- `.github/FUNDING.yml` - GitHub Sponsors button alive for the repo, pointing
  at the owner account (payouts require Sponsors enrollment on the account).
- `CONTRIBUTING.md` - written for a single-maintainer project: non-code help
  first (run a node, test exports, precise bug reports, sharing), a short
  low-priority code section, and an explicit license note telling contributors
  to hold off on PRs until a license is chosen (avoids implied-license
  entanglements). Style/lint advice per package matches the real gates.
- `README.md` - "Support, funding & contributing" section linking both files.
- `Docs/AGENTS.md` - agent operating rules (read-before-act, targeted tests,
  self-containment, commit+push+log delivery, no secrets). Added so any
  future agent session starts from the same constraints the current one
  follows.
- No code touched: no pytest/ruff/build gates apply to this change.
- License decision (MIT vs Apache-2.0 vs none) intentionally deferred by the
  owner; FUNDING/CONTRIBUTING do not depend on it.

## 2026-09-14 - README top rewrite: try-first, non-technical friendly

- Replaced the title block + support section intro with a try-first pitch:
  plain-language tagline ("split across your everyday computers"), a
  non-technical 3-line pitch, and a "Try it now" section with three
  one-click paths: the live Pages web app, the latest DainNode release
  (v1.0.0), and the local quick start anchor.
- Kept docs links (spec/roadmap/log) and the support/funding section below
  the pitch. No code touched - no test gates apply.
- Goal: a low-technical-knowledge visitor understands what DAIN does and can
  try it in one click, which is the top-of-funnel for stars + node operators.

## 2026-09-14 - Auto node release workflow (replace-latest semantics)

- New `.github/workflows/release-node.yml` ("Release DainNode"): runs on
  windows-latest whenever a push to main touches Node/** (node code), Common/**
  (node depends on dain-common), the build/publish scripts, or the workflow
  itself; also workflow_dispatch for manual rebuilds.
- Semantics: reads the version from Node/dain_node/__init__.py. If a git tag
  v<version> already exists the run REBUILDS and REPLACES that release/tag
  (publish-release.ps1 -Force) so "latest" always tracks the newest node code
  without version bumps. If the version was bumped the tag does not exist and
  a new tag+release is created normally. Concurrency group serializes release
  builds; permissions = contents:write.
- Node runs on a Windows runner because the artifact is a onefile PyInstaller
  bundle (torch bundled) - a Linux runner cannot produce it. Test+lint gate
  re-runs inside the job (Windows), then publish-release.ps1 builds, tags and
  creates the release exactly as the manual flow does.
- `publish-release.ps1` -Force now also deletes the existing GitHub release
  before re-tagging (previously only the git tag was deleted, so
  `gh release create` would fail with "already exists" on a re-publish).
- Manual release with a new version still works unchanged:
  `Scripts\publish-release.ps1 -Version X.Y.Z`.

## 2026-09-23 - S10 closed as CPU methodology pilot (harness + data + report)

S10 required a `dain_sim.benchmarks` module that did not exist, plus GPU
hardware (Qwen2.5-7B, 2-4 GPU nodes, 30-min run) this host does not have
(i3-1005G1, 2 cores, 8.38 GB RAM, no CUDA; node kernels are Llama-only so
Qwen is not even exportable here). Closed the stage honestly instead of
fabricating GPU numbers:

- **`Sim/dain_sim/benchmarks.py` (new, S10 deliverable):** real coordinator +
  N real node agents, measures single-stream tok/s + TTFT + per-stage
  latency (job view), batch-N pipelined aggregate (records clean 429/503
  separately — pipeline BUSY exclusivity makes them correct, not failures),
  loopback RTT, stability loop to `--duration` (clean backpressure retried,
  only hard failures break the run), energy via ledger (null without
  telemetry), and a §9-envelope comparison (`predict_single_stream_ms_per_tok`
  scales compute by params, network by hops). Default `--out` is
  `../Docs/pilot-data.json` — the stages.md checkpoint path (`../../Docs/…`)
  resolved outside the repo from `Sim/`; fixed in both places.
- **Campaign:** `--nodes 2 --model dain-tiny-16L --tokens 24 --prompts 3
  --batch 4 --duration 180` → `Docs/pilot-data.json`: singles 14.4/19.1/19.2
  tok/s (TTFT 461/75/76 ms, cold→warm 6x — validates S22), stage p50 1227 ms
  per 8-layer stage over 24 tokens, batch-4 1 ok + 3 clean 503 (by design),
  stability **134 ok / 0 rejected / 0 hard-fail over full 180 s → healthy**,
  RTT p50 8.8 ms (consistent with the §9 10 ms/hop assumption), energy null.
  Prediction ratio 5.15x — outside the 2x checkpoint, documented not hidden.
- **`Docs/pilot-report.md` (new):** measured-vs-predicted table, four spec
  amendments (§9 needs a fixed-overhead floor term + GPU/≥1B scope note;
  checkpoint path fix; pipelined ceilings assume replica-shared/batched
  execution; H5 energy needs a node power probe). Mid-run jobs went
  single-stage/replica once the S22 provisioner warmed — instant-serving
  confirmed in passing. GPU Qwen2.5-7B re-run stays open as follow-up work;
  the harness CLI already accepts `--model qwen2.5-7b`.
- **Deviations:** 180 s stability instead of 30 min (timeboxed "right now"
  run); dev tiny model instead of Qwen2.5-7B (only runnable model on this
  host); S10 ticked ✅ as methodology pilot with the GPU acceptance pending.
- **Gates:** Sim ruff clean; `tests/test_benchmarks.py` 6 passed (new pure-
  helper tests); live campaign exit 0 with `ok: true`. Coordinator/Node/
  Client untouched.
- Delivery: committed `409cb10` on main; **push pending — network to
  github.com:443 unreachable from this host**, retry `git push` when online.
## 2026-11-28 - Push landed (auth fix, not network) + staleness audit; report-only

- Pushed the two commits stranded since September (b693fe4 S10 close +
  2cc302c push.bat): main is in sync with origin/main; CI on the push is
  green (all five jobs, 2026-11-28).
- Correction to the 2026-09-23 entry: the push blocker was never network.
  The machine's active GitHub account was Stellar5055 (no write access to
  Velmet44/DAIN) and Windows Credential Manager served its token, so
  `git push` returned 403. Fixed by `gh auth switch` to Velmet44 plus a
  repo-local credential override in `.git/config` (helper reset + gh
  helper — local-only, nothing tracked, no secrets stored).
- Retroactive notes: 2cc302c (push.bat wrapper) shipped without a log entry
  at the time. The 2026-09-23 hash `409cb10` was amended before landing;
  the commit on main is `b693fe4` (same content — `409cb10` survives only
  as a dangling local object).
- Staleness audit (Nov 2026; analysis only — the owner chose report-only,
  no fixes this session):
  - **Broken:** the repo has zero GitHub releases; README's DainNode
    download link is dead. The single Release DainNode run (34872410250,
    2026-09-14) failed because `publish-release.ps1` creates an annotated
    tag and the runner has no git user.email → "Failed to create tag
    v1.0.0". Tags v1.0.0–v1.1.0 exist only locally (never pushed) and
    Node/dain_node/__init__.py still says 1.0.0.
  - **Broken:** the public funnel coordinator
    (daincoordinator.tailcae708.ts.net) is unreachable — home host
    presumably off. The Pages app itself is live and current (meta.json
    published), so the web app's chat depends on that host coming back.
  - **Outdated:** README "Node.js 18+" (EOL 2025-04); CI pins node 20
    (EOL 2026-04; the runner already logs Node-20 deprecation warnings for
    checkout@v4 / setup-uv@v5). Actions majors behind: checkout v4→v7,
    setup-node v4→v7, setup-uv v5→v10, configure-pages v5→v6,
    upload-pages-artifact v3→v5, deploy-pages v4→v5. release-node.yml paths
    still list nonexistent Scripts/build_exe.ps1.
  - **Aged pins:** transformers==4.46.3 (current 5.24.1; a major behind,
    drags tokenizers 0.20.3; upgrading needs parity re-verification),
    torchao 0.10 (0.18 current; deliberately held per pyproject note),
    Client vite ^5 / typescript ^5.6 / react ^18 / marked ^12 (current
    majors 8 / 7.0 / 19 / 18), Python 3.12 (supported to 2028-10, two
    minors behind current).
  - **Routine drift (~2 months):** fastapi 0.141.1 (0.165), pydantic 2.13.5
    (2.14.4), uvicorn 0.52.4 (0.54), websockets 17.1 (17.4), httpx 0.28.1
    (0.29), torch 2.14 (2.15).
  - **Healthy:** Pages deploy pipeline works end-to-end (the 2026-09-13
    "vars unset" note was superseded — deploys succeeded 2026-09-13/14 and
    the live bundle is current); CI green on today's head; gguf/psutil/
    safetensors at latest.
  - **Doc debt:** pilot-report.md's four spec amendments (§9 floor term,
    S10 --out path, pipelined-ceiling assumption, §17 H5 power probe) still
    unapplied to spec.md; spec §21 says "Python 3.11+" vs the pinned 3.12.
- Gates: docs-only change; no pytest/ruff/build gates apply.
- Delivery: this entry; no other files changed.
## 2026-11-28 - Auto node release live: first DainNode release published

The Release DainNode workflow had never produced a release (its only run,
2026-09-14, failed at tag creation). Fixed three defects in
.github/workflows/release-node.yml so the designed replace-latest loop works:

- Git identity in the Build + publish step: publish-release.ps1 creates an
  annotated tag and runner images have no user.email — the root cause of
  the 2026-09-14 "Failed to create tag v1.0.0". The step now sets
  user.name "DAIN Release CI" / Velmet44@users.noreply.github.com
  (repo-local, before invoking the script).
- fetch-tags: true on the checkout: without it the replace detection is
  blind to remote tags — the first release would have published, but every
  later run would miss the existing tag and die on a non-fast-forward tag
  push, breaking the auto-update loop on its second iteration.
- Dropped the dead Scripts/build_exe.ps1 path entry: the real builder is
  Node/tools/build_exe.ps1, already covered by the Node/** filter.

The fix push (5c2ab94) triggered the workflow: first successful run
(46095310711, 3m20s) — Node suite + ruff green on windows-latest, PyInstaller
onefile built, tag v1.0.0 created at 5c2ab94 and pushed, release published at
2026-11-28T01:56Z with asset DainNode-v1.0.0.zip (187.8 MB). README's
download link (releases/tag/v1.0.0) is live for the first time.

Auto-update-on-push is confirmed operational: any push touching Node/**,
Common/**, Scripts/build-node.ps1, Scripts/publish-release.ps1, or the
workflow itself re-runs the node gate, rebuilds the zip, and replaces the
v1.0.0 release/tag in place (same tag, stable download URL). Docs-only
pushes do not trigger it, by the paths filter's design.

Follow-ups noted:
- Local-only tags v1.0.0–v1.1.0 (old commits, never pushed) now diverge
  from the remote v1.0.0; `git fetch` will warn about clobbering until
  they are deleted locally.
- The shipped default config.json bakes join_token Jj3L7ewD into the
  public zip (pre-existing zero-config donor design; prototype posture).
- The runner still logs Node-20 deprecation warnings for checkout@v4 /
  setup-uv@v5 (audit follow-up, actions majors bump).

Gates: workflow change only; the release job itself ran the Node pytest +
ruff gate green on windows-latest, and repo CI is green on 5c2ab94. No
Python source changed.
## 2026-11-28 - Rolling release: every-push rebuild, single v1.0.0

- Cleaned the stale local-only tags (v1.0.0-v1.1.0, old commits from failed
  manual publishes, never pushed): deleted locally, then fetched the remote
  v1.0.0. Exactly one tag remains, pointing at current node code — the
  owner asked for exactly this ("just v1").
- release-node.yml now triggers on **every push to main** (paths filter
  removed) and collapses push bursts via concurrency
  `cancel-in-progress: true`: consecutive commits cancel the in-flight
  build and publish only the newest one instead of stacking serial
  rebuilds.
- Verified the replace path end-to-end for the first time (run
  46095766705, 3m12s, green on 9f91597): existing v1.0.0 detected by the
  version step → publish-release.ps1 -Force → old release deleted, tag
  re-created at the new head, release republished at 02:01:59Z with a
  freshly built DainNode-v1.0.0.zip (187.8 MB). The download URL
  (releases/tag/v1.0.0) stays stable; only the files roll forward. The
  version stays 1.0.0 (Node/dain_node/__init__.py) unless deliberately
  bumped.
- Known cost, accepted by the owner: every push — including docs-only —
  now costs a ~3-minute windows-latest rebuild, in exchange for the release
  always tracking HEAD with zero trigger bookkeeping. (The previous
  paths-filtered design only rebuilt on node-relevant changes; reverted
  per the owner's preference.)
- Gates: workflow change only; the release job re-ran the Node pytest +
  ruff gate green on windows-latest, and repo CI is green on 9f91597.
- Delivery: commit 9f91597 pushed; this entry follows — and, by the new
  design, its own push re-triggers the same rolling rebuild.
## 2026-11-28 - Audit fixes batch 1 (Node 24, action majors, lock refresh, spec v0.3, token-free zip)

All seven items from the staleness audit's fix list (#9-#12, #17-#19),
each verified before commit. **Push intentionally deferred per owner
instruction** (coordinator VM migration pending) — commits are local-only
until then.

- #9 Node.js claim: README now requires Node 22+; Client engines >=22.
  Verified: full `npm ci && npm run build` green on this machine's Node
  v24.19 (the same major the CI pin now uses).
- #10 CI node pin: ci.yml + deploy.yml node-version 20 → 24 (Node 20 hit
  EOL 2026-04).
- #11 Action majors: checkout@v7 (inputs fetch-depth/fetch-tags/persist-
  credentials re-verified against v7.0.1's action.yml), setup-node@v7,
  setup-uv@v10 (enable-cache confirmed in the v10 docs), configure-
  pages@v6, upload-pages-artifact@v5, deploy-pages@v5. Also fixed:
  release-node.yml had no trailing newline (pre-existing on main;
  yamllint error). Verified: yamllint clean on all three workflows.
- #12 Lock refresh (`uv lock --upgrade`, all four projects): torch
  2.14.0+cpu → 2.15.0+cpu, uvicorn 0.52.4 → 0.54.0, websockets 17.1 →
  17.4, starlette 1.6.0 → 1.10.0, urllib3 2.8, pytest 9.2.0, ruff 0.17.6.
  Verified: Common 66 passed, Coordinator 164 passed, Node 97 passed,
  Sim 27 passed (full 8-minute cross-component suite); ruff clean ×4.
  transformers==4.46.3 and torchao 0.10.x held by their deliberate pins.
- #17 Spec v0.3: folded the pilot-report amendments into spec.md — §9
  latency envelope gains the overhead_floor term + GPU/≥1B scope note,
  §9 pipelined ceilings clarify replica-shared/batched execution, §17 H5
  records the node-power-probe dependency; header gained a v0.3
  changelog line. (The stages.md S10 --out path was already correct.)
- #18 spec §21 stack table corrected to Python 3.12 (two rows).
- #19 No token in the shipped artifact: build-node.ps1 and the (unused)
  Node config.py DEFAULT_CONFIG now default join_token to "" — donors
  paste the token from their coordinator's operator (README donate flow
  updated to match). The coordinator/node dev-side DEFAULT_JOIN_TOKEN
  stays (zero-config same-PC flow, asserted by tests). Verified: full
  local build-node.ps1 run — PyInstaller onefile on the refreshed lock
  (torch 2.15 bundled), DainNode-v1.0.0.zip built (193 MB), and the
  zip's config.json inspected: join_token is empty.

Gates: Common/Coordinator/Node/Sim pytest + ruff green (counts above);
Client tsc+vite build green on Node 24; yamllint clean; the local exe
build completed. Docs-only portions (spec/README) reviewed via diff.
Delivery: single commit for this batch; push deferred per owner
instruction (recorded above).
## 2026-11-28 - Audit fixes batch 2: upgrade attempts (client + Python 3.13 land; transformers 5 and torchao 0.18 reverted)

Four attempts from the audit list (#13-#16), each verified before
deciding. Push still deferred per owner instruction.

- **#13 transformers 4.46.3 → 5.24.1: attempted, REVERTED.** The exact-pin
  comment's warning held. Three compounding breakage layers: (1) v5 moved
  Llama rope settings into a config.rope_parameters dict — the old
  LlamaConfig(rope_theta=...) kwarg is silently dropped, so stage builds
  would quietly use the wrong theta (fixed via a rope_compat helper +
  read/write migration); (2) LlamaRotaryEmbedding lost its device kwarg
  (fixed — v5's forward moves inv_freq internally); (3) after both fixes,
  eager-attention apply_rotary_pos_emb hits a q/cos head-dim shape
  mismatch (4 vs 16) inside transformers itself for DAIN's standalone
  LlamaDecoderLayer stages, and pinning cfg._attn_implementation="eager"
  does not resolve it. The stage runner is coupled to v4.46's attention/
  rotary tensor layout; migrating is a real port of the S5 internals, not
  a dep bump. Reverted cleanly (pyproject/lock/code restored), Node suite
  re-verified green (97 passed). The rope_compat migration notes above are
  the starting map for whoever attempts it properly.
- **#14 torchao 0.10 → 0.18.0: attempted, REVERTED.** torchao.dtypes no
  longer has Int4CPULayout (the v2 line replaced it with mslk-kernel CPU
  int4), and DAIN's capabilities probe + export path + the coordinator's
  placement gates key on the int4_cpu/tensor_core_tiled layout names —
  adopting v2 is an artifact-format migration, not a pin bump. Reverted;
  the original pyproject comment's re-evaluation condition (mslk
  availability) still stands.
- **#15 Client majors: LANDED (commit 58fcb0c).** vite ^8.4.0,
  @vitejs/plugin-react ^6.3.0, typescript ^7.0.2 (native tsc),
  react/react-dom ^19.3.1 + @types 19, marked ^18.3.0, dompurify ^3.5.0;
  engines already >=22 from batch 1. Verified: `npm install` +
  `tsc --noEmit` + `vite build` all green with zero source changes, and
  `npm run e2e` boots a real 2-node cluster on the upgraded stack and
  streams a completion: "e2e OK: 15 tokens, final=true, DONE=true,
  nodes=2", exit 0.
- **#16 Python 3.12 → 3.13: LANDED.** 3.14 was ruled out first: no regular
  cp314 Windows wheel exists for tokenizers at any version (only the
  free-threaded cp314t build), while torch 2.15.0+cpu does ship cp314 —
  the pinned stack cannot run on 3.14 on Windows today. .python-version
  bumped to 3.13 in all four projects (uv-managed CPython 3.13.15),
  living doc references updated (README, stages.md ×2, AGENTS.md,
  spec §21 ×2 + the v0.3 header note). Verified on 3.13.15: Common 66
  passed, Coordinator 164 passed, Node 97 passed (torch 2.15.0+cpu
  cp313 wheels + transformers 4.46.3 + torchao 0.10.0), Sim 27 passed
  (9:47 full integration run); ruff clean ×4. requires-python stays
  ">=3.12" (floor unchanged; the .python-version pin drives dev venvs).

Gates: batch-2 keepers verified as above; both reverts re-verified green
(Node 97 passed, ruff clean; working tree clean before each commit).
Delivery: 58fcb0c (client) + this commit (python 3.13 + docs + log).
Push remains deferred per owner instruction.
## 2026-11-28 - Multi-architecture plan (S25): families, transformers 5, one setup for cpu/gpu/iGPU

Owner direction: support a variety of current model families (not any
model), latest versions, same node setup across CPU / discrete GPU /
integrated GPU; the work also carries S10's GPU re-run to completion.
Written `Docs/plan-multi-architecture.md` + the S25 row in stages.md.

Grounding verified in code before writing (not assumed): shard naming is
already family-generic (`model.layers.{i}.*` in every exporter), the wire
protocol already carries `SoftwareInfo.supported_adapters` +
`ModelManifest.adapter_id`/`architecture_config`, `HFTokenizer` is
family-agnostic, and the exporter has a `ModelAdapter` registry. The
Llama-only reality is concentrated in the StageModel runtime (bare
LlamaDecoderLayer internals) and the export/GGUF gates.

Plan core decisions:
- Stages are built from the family's own modeling modules **inside a real
  model context** (e.g. `Qwen3Model(cfg)`, sliced layers + family rotary)
  so every attention/norm/rope variant stays inside pinned-exact
  transformers code — and the v5 standalone-layer dispatch pitfall found
  in the batch-2 transformers attempt disappears by construction.
- transformers pins to 5.24.1 as phase S25a (the 2026-11-28 attempt's
  rope/rotary/dispatch findings are the migration map); exact-pin policy
  stays.
- One node bundle for all devices: device tiers cuda > torch.xpu (Intel
  iGPU, stock wheels, silent CPU fallback) > cpu, probe-selected at
  startup; storage-int4 stays the device-agnostic quantization track;
  torchao stays pinned <0.11 (mslk condition unchanged).
- Family matrix: llama (anchor) + qwen3 (Apache-2.0, S10 pilot family) +
  gemma3 + mistral + phi4; all MoE stays S11; trust_remote_code is a hard
  no. Fleet safety: coordinator gates placement on the node's advertised
  adapters + nodes refuse manifests with an unknown runtime marker.
- Phases S25a-e each end green and committed; S25e is the S10 pilot re-run
  (Qwen3 sharded, §9 v0.3 envelope as the prediction; CPU-only fallback
  stays honest about pending GPU acceptance).
- Open decision surfaced to the owner: Gemma 3 license (Gemma Terms) needs
  an explicit yes; all other matrix families are Apache-2.0/MIT.

Gates: docs-only session (plan + roadmap + this entry); no code changed,
no pytest/ruff/build gates apply. Push still deferred per owner
instruction — the last three work commits plus this one are local until
the VM migration lands.
## 2026-11-28 - S25 implemented (a-d): multi-architecture runtime, verified end-to-end, pushed

Full S25 implementation (plan: Docs/plan-multi-architecture.md), S25a
through S25d. Push deferred from the audit sessions is now lifted by the
owner: this session ends with commit + push of everything.

**S25a — family runtime on transformers 5.24.1 (Node).** `dain_node/
families.py` (new): RuntimeFamily registry (config/model/rotary/norm
classes, rope bridge, per-type hooks). `StageModel` builds stages from the
family's own modules inside a meta-constructed model context with
assign-loading, v5 rope dicts, defensive bare-tensor/tuple layer returns,
explicit `cache=` kwarg, `_attn_implementation="eager"` pin. Verified: full
Node suite green incl. all S5 parity tests (the v5 layout is numerically
right). Found en route: v5 returns bare tensors (not tuples) when a cache
is passed — the cause of the batch-2 revert's "unfixable" mismatch, which
was never a dispatch problem.

**S25b — Qwen3 + export generalization + placement/node guards.** Qwen3
runtime family + export adapter; `export_hf_model` accepts any registered
family (was llama-gated); tokenizer path already family-agnostic.
Coordinator adapter gate already existed (`partition.py`) — the node side
now advertises `supported_adapters=tuple(sorted(FAMILIES))`; StageModel
refuses unknown runtime markers (`family-stage-v2`, legacy unmarked
manifests accepted). Manifests record `adapter_id` + normalized arch
config (rope, scaling, head_dim, layer_types, bos/pad ids). New: Qwen3
synthetic parity tests (single-stage + split-pipeline logits/greedy).

**Real-model proofs (owner-demanded, all green):**
- Qwen3-0.6B (1.4GB, HF): exported 28 shards (rope_theta=1000000 bridged,
  head_dim=128 recorded) → StageModel greedy decode produced coherent
  English ("The capital of France is Paris…"; 24 tokens).
- Qwen3 full path: coordinator + live node + SSE streaming → 12 tokens,
  job completed, honest `queued`/`provisioning` status frames while the
  cold model provisioned.
- GGUF quant path: real TinyLlama Q4_K_M (638MB) → 22 shards + tokenizer
  → stage forward finite logits. GGUF full path: coordinator + live node
  in pagefile mode (host had 0.96GB free vs 2.1GB model — overcommit
  admitted it) → 10 coherent chat tokens streamed, job completed, ledger
  recorded flops=3.3e10 via the new fallback. A mid-run heartbeat
  timeout exercised fault reassignment and the job still completed.
- First GGUF full-path attempt failed honestly (queued 7 min, zero frames):
  30s default queue_wait vs cold 2.1GB provision on 2 cores. Fixed in the
  proof harness (longer deadline), not the product.

**S25c — Gemma3 (adversarial family) + device tiers.** Nested rope,
sliding/full alternation (every 6th layer), per-type masks + rotary,
scaled embeddings, extra norms — all behind family hooks; sliding mask
verified against v5's own `sliding_window_overlay` convention
(`q-window < kv <= q`). Two genuine product gaps found and fixed:
`bos`/`pad_token_id` were never recorded in manifests (Phi3 needs
`pad_token_id` at construction) and `head_dim` must be explicit for
families that require it. Test-side lesson recorded: Gemma3RMSNorm applies
`(1 + w)`, not `× w` — the parity test initially used the Llama
convention and failed; the runtime (which uses the family's own module)
was right. Device tiers: cuda → torch.xpu (Intel iGPU/Arc, silent CPU
fallback) → cpu, all probes guarded; 3 unit tests (incl. broken-probe
fallback). XPU itself is untested-behind-probe (no Intel GPU on this
host) — documented, no fake claims.

**S25d — Mistral + Phi3 as near-zero-code proof.** Both reuse the base
family with no overrides (Mistral fully standard; Phi3 fused qkv/gate_up
projs correctly skip the per-projection INT4 filter and stay fp16).
Synthetic parity tests green for both.

**Ledger FLOP fallback (Common + Coordinator).** Static tables cannot
scale to user-exported families: `flops_for_manifest` derives active
params from manifest shard bytes (fp16 ÷ 2, storage-int4 ×4, packed
TorchAO int4 ×2), still coordinator-observed. Coordinator falls back to
it when the registry misses, else zero as before. 5 Common unit tests +
1 coordinator ledger test green.

**Gates (final tree):** Common 69 passed, Coordinator 165 passed, Node 106
passed, Sim 27 passed (binding 9:21 re-run), Client untouched;
ruff clean ×4; yamllint clean. Real-model proofs above (Qwen3 export +
inference + full path; GGUF import + stage + full path) all OK.
Delivery: single S25 commit + push of all 4 local commits (audit batch
1/2, client, python 3.13, plan, this session).
## 2026-11-28 - CI fix: setup-uv has no v10 major tag

The S25 push's CI + Release runs failed at "Set up job" with `Unable to
resolve action astral-sh/setup-uv@v10` — upstream never published a `v10`
major tag (only full versions like v10.4.0), unlike checkout/setup-node
which do maintain theirs. Pinned all five setup-uv uses to `v10.4.0`
(ci.yml ×4, release-node.yml ×1); yamllint clean. Gates: workflow-only
change; re-push re-runs the full CI + release verification.
## 2026-11-28 - One-command node installer for the demo

Owner asked for the shortest possible node install for the 2-laptop test.
New `Scripts/install-node.ps1`: `irm <raw-url> | iex` resolves the latest
release via the GitHub API (robust to version bumps), downloads +
extracts to %LOCALAPPDATA%\DainNode, merges coord_url/join_token into the
shipped config.json (prompted; coord default is the current tunnel URL),
prints the run command. Verified end-to-end against the live rolling
release (downloaded 209MB, exe + merged config confirmed). ASCII-only —
PowerShell 5.1 mangles UTF-8 em-dashes in .ps1 files without a BOM (first
version failed to parse; fixed). README donate flow now shows the
one-liner. Gates: installer executed green on this machine; docs line
reviewed.
## 2026-11-28 - Scoop distribution + single latest release + demo hardening

Owner direction: existing install methods only; Scoop as the real channel;
one floating `latest` release. Push is lifted (deploying the demo stack).

- Release retargeted to one floating tag `latest` + stable asset name
  `DainNode-windows-x64.zip` (release-node.yml, build-node.ps1 -ZipName,
  publish-release.ps1 -ZipName + no version-file rewrite for `latest`).
  Old v1.0.0 release + tag deleted (local + remote); only `latest` remains.
- New bucket repo Velmet44/scoop-bucket, manifest bucket/dainnode.json:
  version = release published_at as YYYY.MM.DD.HHMMSS (checkver regex +
  replace derive the identical string, so scoop update detection matches
  what CI publishes — verified equal), stable download URL, real sha256,
  extract_dir dropped (upstream zip is flat — caught by the installer
  test), persist = config.json + shard_cache + node_state.json (token,
  810MB shards and identity survive updates), bin shim `dainnode`.
- `Scripts/install-node.ps1` rewritten as a Scoop bootstrapper: ensure
  Scoop → `scoop update` (refresh self + buckets, required — the first
  test failed on a stale bucket manifest cached before the fix) → bucket
  add → install/update → merge coord_url/join_token into persisted
  config.json → print run command. ASCII-only (PS 5.1 mangles UTF-8
  em-dashes). Demo defaults baked: CoordUrl = tunnel wss:// URL,
  JoinToken = 88888888, prompted when empty.
- Verified end-to-end on this machine: bucket add, version resolve
  (2026.11.28.091820), 209MB download, hash OK, `dainnode` installed,
  config merged with baked values, persist layer active, re-run is a
  clean no-op update path. Node was NOT launched (per owner instruction).
- Demo keys live: coordinator env DAIN_API_KEY=88888888,
  DAIN_ADMIN_API_KEY=Sathyajith1!, join 88888888; /msg key field prefilled
  with 88888888 (stored value wins); /admin unchanged (typed key,
  persisted per browser); meta.json + gh secret DAIN_API_KEY updated,
  Pages redeployed and verified serving the new meta; coordinator
  restarted, /healthz + /v1/models green with the new key, old key 401s.
  README donate flow points at the one-liner + releases/latest.
- Auto-update loop closed: every node-code push rebuilds + replaces
  `latest`, then the release job re-syncs the bucket manifest (version +
  hash from the just-published asset). Donor `scoop install`/`scoop
  update dainnode` always lands the newest build with zero manual steps.
  Remaining manual piece (SUPERSEDED — see next entry: SSH deploy key +
  BUCKET_SSH_KEY_B64 used instead, no owner action needed): was a
  fine-grained PAT stored as BUCKET_PAT.
- Gates: PS parser validation clean on all three edited scripts;
  yamllint clean; installer executed green twice (install + idempotent
  re-run). No app (node/inference) runs per owner instruction. CI on the
  release-retarget push stayed green.
## 2026-11-28 - close-out: bucket auto-update proven, v1.0.0 retired

- `scoop update dainnode` pulled 2026.11.28.091820 → 2026.11.28.094342
  (checkver date-version detected it, hash verified, old build
  uninstalled, new linked) with `config.json` + `shard_cache` +
  `node_state.json` persisted — token, 810MB shards and identity survive
  updates. The full rolling-release loop is proven end to end.
- Old `v1.0.0` release + tag deleted (local + remote); `latest` is the
  only release and tag.
- Still manual (owner action): fine-grained PAT (contents read+write on
  Velmet44/scoop-bucket) stored as the `BUCKET_PAT` repo secret — until
  then every push orphans the bucket manifest and it needs a manual
  re-sync (download asset, hash, bump version, push bucket).
## 2026-11-28 - Bucket sync via SSH deploy key (no PAT, no web UI)

Owner asked whether gh CLI suffices — yes, and better: the sync now uses
an SSH deploy key (write access, scoop-bucket repo only) instead of a PAT.
`gh api repos/.../keys` registered it, `gh secret set` stored the
private half (BUCKET_SSH_KEY, later superseded — see below); zero browser
involved and nothing for the owner to click.

Hard part was the secret transport, found the honest way: the first
stored key arrived corrupted (`ssh-keygen: not a key file` on the
runner). Proved CRLF-vs-LF innocent locally, then eliminated the whole
class: the private key is base64-encoded to one ASCII line before storage
(secret `BUCKET_SSH_KEY_B64`) and decoded with `FromBase64String` in the
workflow, with an `ssh-keygen -l` format gate that fails loud
(warning + skip) instead of dying pages later. Single ASCII line =
immune to every newline/encoding mangler in the chain.

- New secret `BUCKET_SSH_KEY_B64` (single-line base64); deploy key
  replaced to match; old `BUCKET_SSH_KEY` (corrupt value) deleted.
- Sync step hardened end to end: key-format validation, clone failure
  and push failure both degrade to warnings — a bucket problem can
  never fail an already-published release again.
- Verified live: release run synced the bucket itself to
  2026.11.28.110700 with a fresh hash (bucket manifest matches the new
  `latest` publish exactly). The loop is fully autonomous: push →
  CI → release → bucket sync → `scoop update` picks it up.
- Gates: yamllint clean; release green on the proving run.
## 2026-11-28 - First-run crash fix (donor blocker): atomic writes survive Windows AV locks

Owner's own machine reproduced it on first `dainnode` start:
`PermissionError: [WinError 5]` in `identity.save` — the tmp+replace
write raced a transient filesystem lock (AV/indexer on a brand-new file
is the usual suspect) and the unhandled exception killed the agent
before it ever registered. Root fix, not a retry-around: `save()` now
retries the atomic replace 5x, falls back to a direct write, and as a
last resort logs a warning and keeps running (an unsaved identity just
means a fresh id next restart — never a dead donor). Same hardening for
`config.write_config`. Verified: simulated locked-file save succeeds
after transient locks with a clean round-trip load; full Node suite
106 passed; ruff clean. Delivery: committed, push explicitly deferred
per owner instruction (release rebuilds on push).
## 2026-11-28 - Stale bucket "outage" was a log-reading artifact; sync was working

Chased a phantom for several release cycles: every run's log appeared to
say `BUCKET_SSH_KEY_B64 secret not set` / `is not a valid key`. Cause of
the misread: `gh run view --log` echoes the entire `pwsh` script source
before executing it, so grepping for `::warning::` matched the *source
lines that contain the warnings*, not emitted warnings. The step was
succeeding the whole time; its real output line is
`Bucket sync: version=<v> sha256=<hash>...`.

- Direct proof instead of another build: fetched the bucket manifest and
  the `latest` release. Manifest `2026.11.28.145952`, hash
  `253b5455fd28...`, URL `.../download/latest/DainNode-windows-x64.zip`
  matches the release asset digest byte for byte. Sync loop is healthy.
- Deploy key rotated once more (old keys deleted from
  `Velmet44/scoop-bucket`); secret re-stored as single-line base64.
- Debug workflow and temporary test secrets removed; repo back to just
  `BUCKET_SSH_KEY_B64` + `DAIN_API_KEY`.
- Rule for next time: verify distribution by fetching the bucket JSON and
  comparing hashes, never by grepping workflow logs. One HTTP call beats
  a five-minute rebuild.
- Laptop remediation for already-cached installs:
  `scoop cache rm dainnode` then `scoop update dainnode`. Scoop keys its
  download cache on URL+version, and our `latest` asset is replaced in
  place, so a warm cache can silently reinstall the old zip. Permanent
  cache bypass still to be designed.
## 2026-11-28 - Installer: cache-proof and lock-proof updates

Two failure modes removed from the one-liner itself, so a donor never has to
know about either:

- `scoop cache rm dainnode` runs before every install/update. Scoop keys
  its download cache on URL+version and the rolling `latest` asset is
  replaced in place, so a warm cache could silently reinstall an old zip
  even with a current manifest. The cache entry is now always dropped.
- A running node is stopped before the update. Onedir keeps
  `DainNode.exe` and its DLLs open, and Windows refuses to replace locked
  files; the installer now stops `DainNode`, waits for exit, updates, and
  restarts it automatically if it was running (or with `-Run`). Config,
  shards and identity are preserved via the manifest's `persist` list.
- Script parse-checked; the public command is unchanged:
  `irm https://raw.githubusercontent.com/Velmet44/DAIN/main/Scripts/install-node.ps1 | iex`

## 2026-11-28 - Demo chat tuning: bare prompts, 24-token replies, 30 s public cap

Two demo failures measured with a live SSE client against the public URL:

- "Gibberish" was base-model completion, not corrupt int4 weights. The client
  prepended a ~70-token system preamble and sent it as raw text; Qwen3-0.6B
  (base, not Instruct) continued the transcript instead of answering. A plain
  prompt through the same node produced coherent English.
- "Network error" at ~30 s is the public path, not the coordinator. Tokens
  arrived every ~0.5 s and the socket still closed 30.0 s after the response
  started (31.28 s with response start 1.23 s; 32.51 s with start 2.55 s).
  Direct `127.0.0.1:8000` on the Nest completed 100 tokens + `[DONE]`. The
  coordinator sees the socket close and records `client disconnected`
  (`compute_seconds=30.0`). The React client's 30 s idle watchdog is a second,
  matching limit.

Demo changes:

- Client default system prompt is now empty; requests are a bare
  `User: ... / Assistant:` transcript. Settings key bumped v1 -> v2 with a
  migration that keeps only the connection identity, so devices drop the old
  preamble and 64-token budget.
- Default max tokens 64 -> 24 in the client, the Pages workflow, and the
  built-in `/msg` UI (which now wraps bare questions in the same transcript).
- `npm run build` passes. The 30 s cap is external; short replies keep a stream
  inside it. Real fixes remain: ChatML/Instruct model, and raising the tunnel
  timeout or making SSE resumable.

## 2026-11-28 - Port probe must use SO_REUSEADDR (coordinator restart moved API to 8001)

Deploying the /msg change restarted the coordinator and the public site went
down: uvicorn came up on `0.0.0.0:8001` while the Cloudflare tunnel still
pointed at 8000. Cause: `_find_open_port` probed with a bare `bind()` while
uvicorn binds with `SO_REUSEADDR`. The previous process's TIME_WAIT sockets
made 8000 look busy, so the coordinator silently shifted one port and the
public path had nothing behind it. The probe now sets `SO_REUSEADDR` on POSIX
(Windows keeps the strict check, where the flag has different semantics), so a
restart reuses the configured port and a genuinely occupied port still shifts.
