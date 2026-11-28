# DAIN — One big model, split across your everyday computers

Ask it anything, and the answer comes from a model too large for any single
machine — because DAIN chains your laptop, old PC, home server, and spare GPUs
into one private inference cluster. **8–16 ordinary machines** (Windows and
Linux, mixed speeds, even behind NAT or on Wi-Fi) pool their memory and
compute to run the model together.

**No data center. No big cloud. No per-token fees. Just your own hardware.**

## Try it now

- **Chat in your browser, instantly** — open the
  [DAIN Web App](https://velmet44.github.io/DAIN/), no install and no signup.
  Enter a coordinator's address in the chat tab and start typing.
- **Donate your machine as a node** — one command (Windows PowerShell),
  then paste the join token from your coordinator's operator:
  `irm https://raw.githubusercontent.com/Velmet44/DAIN/main/Scripts/install-node.ps1 | iex`
  (or download the latest
  [DainNode](https://github.com/Velmet44/DAIN/releases/tag/v1.0.0) manually).
  Your idle PC helps serve the model alongside everyone else's. That's the
  whole idea: every machine makes the network smarter.
- **Run an entire cluster on one PC** — gone in one script:
  [Quick start](#quick-start-same-pc-web-interface).

- Docs: [specification](Docs/spec.md) · [roadmap](Docs/stages.md) · [work log](Docs/log.md)

## Support, funding & contributing

DAIN is a small pre-1.0 project. The best ways to help:

- **Run a node** — real-world hardware is the only thing that matures it.
  See [CONTRIBUTING.md](CONTRIBUTING.md) for guidance and what to report.
- **Sponsor** — funds the coordinator VPS and CI that keep the public
  network + repo healthy. Use the **Sponsor** button above (see
  [FUNDING.yml](.github/FUNDING.yml)).
- **Report bugs** — a precise issue (component, exact command, log tail)
  is worth more than a PR right now.

## Quick start (same PC, web interface)

Requires [uv](https://docs.astral.sh/uv/) and [Node.js 22+](https://nodejs.org).

### Option A: One script

Run **`Scripts\start-samepc.ps1`**:

```powershell
powershell -ExecutionPolicy Bypass -File Scripts\start-samepc.ps1
```

It opens the coordinator, N node agents, and the web client in separate PowerShell
windows and prompts for API keys when asked (Enter accepts the values from
`Coordinator/config.json`). It validates credentials before reusing an existing
coordinator and selects a specific free port when one is already occupied.
Stop everything with **Ctrl+C** in each window.

To start a specific model on the nodes, pass its model ID:

```powershell
powershell -ExecutionPolicy Bypass -File Scripts\start-samepc.ps1 `
  -ModelId llama-3.2-1b-int4
```

### Option B: Manual (3 terminals)

```bash
# 1. Bootstrap everything (one-time)
powershell -ExecutionPolicy Bypass -File Scripts\bootstrap.ps1

# 2. Export the dev model (one-time)
cd Node && uv run python -c "from dain_node.shard_export import export_tiny_llama; export_tiny_llama('../model_store')"

# 3. Start coordinator (terminal 1)
cd Coordinator
$env:DAIN_MODEL_STORE_DIR="../model_store"
uv run python -m dain_coordinator

# 4. Start node agent (terminal 2)
cd Node
$env:DAIN_MODEL_STORE_DIR="../model_store"
uv run python -m dain_node

# 5. Start web client (terminal 3)
cd Client
npm run dev
```

Open **http://localhost:5173/DAIN/** — type a message in the Chat tab.

### Public client (GitHub Pages)

**https://velmet44.github.io/DAIN/** — static build of the same SPA. Enter a
coordinator URL in the Chat tab to connect (default `http://127.0.0.1:8000`; with no
public coordinator, point it at a reachable home/VPS coordinator).

The `deploy` workflow bakes the coordinator origin into the bundle and **fails
the build** when it isn't configured — it never deploys a site pointing at
`127.0.0.1`. Before delivery, set (repo Settings → Secrets and variables → Actions):

- **Variable `DAIN_API_URL`** — public coordinator origin, must be `https://` for Pages;
- **Secret `DAIN_API_KEY`** — the `DAIN_API_KEY` that coordinator runs with
  (a static site exposes it; prototype posture);
- optionally **`DAIN_MODEL_ID`** (default `dain-tiny-16L`) and **`DAIN_DEFAULT_MAX_TOKENS`**.

Or for a one-command cluster (no browser, chat REPL):

```bash
cd Sim && uv run python -m dain_sim.cluster --nodes 4 --chat
```

### Importing GGUF models

Drop any **Llama-architecture** `.gguf` file into `model_store/` and convert it to
DAIN's sharded safetensors + manifest format:

```powershell
powershell -ExecutionPolicy Bypass -File Scripts\import-gguf.ps1
```

That imports every pending `.gguf` in the store (pass `-GgufFile <file>`,
`-ModelId`, `-Dtype fp16|fp32`, `-Tokenizer <hf-repo>` to customize). It is
idempotent — already-imported files are skipped (`-Force` re-imports). The same
converter is available from the coordinator's admin page (**Models → GGUF files**),
which shells out to the Node converter without pulling torch into the
coordinator. Note that DAIN executes fp16/fp32, not GGUF quants: a Q4 7B
(~4 GB) becomes ~14 GB of fp16 shards.

### Storage-INT4 export (recommended): ~4x smaller shards, fp16 runtime

Quantization here shrinks the *transfer and storage* footprint, not the compute
kernels: the exporter round-to-nearest quantizes the linear projections to 4-bit
groups (group size 128), packs two nibbles per byte, and writes plain
`.safetensors` shards. Nodes dequantize back to fp16 once while loading a shard
and run the normal fp16 kernels — so shards download ~4x faster (and a Q4 GGUF
import lands at ~1/4 the fp16 size) with **unchanged runtime speed** on any CPU
or GPU node. No torchao and no special hardware requirements.

```powershell
powershell -ExecutionPolicy Bypass -File Scripts\export-model.ps1 `
  -SourceDir C:\models\Llama-3.2-1B -ModelId llama-3.2-1b-int4s -Quantization int4_storage
```

GGUF imports support the same track (`Scripts/import-gguf.ps1 -Quantize
int4-storage`, or **Models → GGUF dtype → int4 storage** on the admin page).
Note the trade-off the other way: int4 storage does not reduce *runtime* RAM
(weights are materialized fp16) and does not speed up decode — that is what the
TorchAO track below is for.

**RAM-short hosts (pagefile mode):** by default the scheduler refuses placement
when no node's free memory covers its stage share (HTTP 429). Set
`DAIN_ALLOW_OVERCOMMIT=true` (or `"allow_memory_overcommit": true` in
`Coordinator/config.json`) to admit such nodes anyway — the OS pages the
excess weight pages to disk, so a 1B model runs on ~2.5 GB free RAM at roughly
disk-bound speed instead of being refused. Overcommitted placements are flagged
in the placement plan/events.

### Exporting INT4 models (TorchAO runtime)

Point DAIN at a **local HuggingFace Llama checkpoint** to export TorchAO INT4 shards.
Quantized shards are `.pt` files with an `int4_cpu` packing layout; the scheduler
only places them on nodes whose software advertises torchao + that layout, so a
node without torchao never reaches a packed model's shards:

```powershell
powershell -ExecutionPolicy Bypass -File Scripts\export-model.ps1 `
  -SourceDir C:\models\Llama-3.1-8B -ModelId llama-3.1-8b-int4
```

Pass `-ActivationDtype bf16`, `-GroupSize`, `-LayersPerShard` to customize
(`-DryRun` validates without writing). The same exporter is available from the
admin page (**Model Export** card) — `source_dir` must resolve under an
approved `export_roots` (or `DAIN_EXPORT_ROOTS`, semicolon-separated). The
exporter writes `manifest.json` + `tokenizer.json` into the store model dir and
runs as a subprocess so the coordinator never imports torch/torchao.
`int4_cpu` shards always execute on CPU; the optional `tensor_core_tiled`
layout requirement: CUDA-only packing, placed only on nodes that advertise
CUDA (device selection falls back to CPU for un-quantized models). Exports are
guarded by `max_export_size_gb` (rejected with HTTP 413 when the source is too
large) and `export_timeout_s` (the subprocess is terminated when it overruns).

## Serving architecture (S22)

DAIN provisions a **model portfolio** on every node ahead of requests. The
coordinator's controller assigns each connected node the models it should hold
(`replicas_per_model`, bumped adaptively with demand); the node downloads and
verifies shards in the background, materializes a local dequantized-fp16 cache
for storage-INT4 models, builds a **warm in-RAM stage** when it fits the node's
warm budget, and runs a tiny **warm probe** whose measured tok/s + RSS are
reported back. A node is only scheduled for a model once it reports
`files_ready`/`warm` — and a node restart never re-downloads or re-dequantizes
what it already verified.

Requests are **replica-first**: a prompt goes to one node holding the whole
model whenever an unsaturated one exists (fewest nodes); classic pipeline
placement remains the fallback for models too big for any single node. One warm
node serves multiple concurrent chats (per-session KV caches, round-robin
execution); when every replica is saturated a request queues with honest
status frames (`queued` / `provisioning` progress) instead of failing.
Chat is stateless: the client sends the transcript, so any replica can serve
any turn and nodes can come and go freely.

Node knobs: `DAIN_WARM_BUDGET_GB` (resident stage memory cap, default 3),
`DAIN_WARM_MODELS` (max warm stages, default 2), `DAIN_WARM_MODE`
(`resident` | `mmap` | `files`), `DAIN_MAX_SESSIONS` (default 4),
`DAIN_DIRECT_RELAY` (node-to-node activation transfer, on by default with
automatic coordinator-relay fallback). Coordinator knobs: `DAIN_ASSIGNMENT_TICK_S`,
`DAIN_REPLICAS_PER_MODEL`, `DAIN_MAX_REPLICAS`, `DAIN_MAX_SESSIONS`,
`DAIN_QUEUE_WAIT_S`, `DAIN_DEMAND_SCALE_THRESHOLD`.

## Admin access from anywhere

The admin page (`/admin`) is served by the coordinator and authenticates every
data call with the **admin API key** — type it once in the page's "Admin key"
field (persisted in that browser). Two paths:

- **Public (password required):** the funnel/proxy URL
  (`https://<machine>.ts.net/admin`) from any browser. Visitors without the
  key see only the shell; every data call 401s.
- **Passwordless via Tailscale** (opt-in): devices inside your tailnet
  authenticate by WireGuard identity — enable `admin_keyless_tailnet`
  (`DAIN_ADMIN_KEYLESS_TAILNET=1`, or the Settings card toggle) and open the
  coordinator's ts.net address from any Tailscale-logged-in device. Funnel
  visitors can never qualify (they arrive via the local proxy), so the public
  path keeps requiring the key.

## Repository layout

The **root holds no buildable code** — only shared docs, config, and the project
directories. Each Python project is fully self-contained: its own `pyproject.toml`,
`uv.lock`, `.venv` (local, gitignored), `.python-version` (3.13), lint/test config,
and `tests/`.

| Path | What it is |
|---|---|
| `Docs/` | `spec.md` · `stages.md` · `log.md` · pilot reports |
| `Common/` | `dain-common` — wire-protocol schemas, node scoring, FLOP/credit math (no I/O) |
| `Coordinator/` | `dain-coordinator` — control-plane API (FastAPI): registry, scheduling, relay, ledger |
| `Node/` | `dain-node` — compute-node agent: registration, heartbeats, executors |
| `Sim/` | `dain-sim` — local multi-process cluster, chaos harness, benchmarks |
| `Client/` | React + Vite + TypeScript web client (S9) |
| `Deploy/` | env templates (`.env.example`), Caddyfile, caddy binary |
| `Builds/` | local build artifacts (gitignored) |

`Coordinator`, `Node`, and `Sim` depend on `dain-common` through an **editable path
dependency** (`../Common`) — one source of truth for the protocol, no root workspace.
Cross-component integration tests live in `Sim/tests/`; unit tests live with their owner.

## Working with the projects

Requires [uv](https://docs.astral.sh/uv/). All commands run **inside the project
directory**:

```bash
cd Coordinator
uv sync                            # create/update .venv from uv.lock
uv run pytest                      # this project's tests
uv run ruff check .                # lint
uv run python -m dain_coordinator  # serve the API on :8000
curl -s localhost:8000/healthz     # {"status":"ok"}
```

The same pattern works in `Common`, `Node`, and `Sim`. To drive a full local cluster
(coordinator + N node agents on one machine, CPU model):

```bash
cd Sim && uv run python -m dain_sim.cluster --nodes 4 --duration 60
```

Nodes connect **outbound** to the coordinator (spec §10) — nodes need no inbound
ports, so home/NAT machines work unmodified.
