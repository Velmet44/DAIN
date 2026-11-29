"""Node agent runtime settings (S3).

Supports two construction paths:

* ``from_env()`` — reads ``DAIN_*`` environment variables (dev mode).
* ``from_config(data, base_dir)`` — reads a ``config.json`` dict with relative
  paths resolved against *base_dir* (standalone distribution mode).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_JOIN_TOKEN = "Jj3L7ewD"


def _default_state_path() -> str:
    """Writable per-user location for node identity/state.

    Scoop/packaged installs live in a versioned, often non-writable app dir;
    persisting state there causes PermissionError and identity churn on restart.
    """
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return str(Path(base) / "dainnode" / "node_state.json")
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return str(Path(base) / "dainnode" / "node_state.json")


@dataclass(frozen=True)
class NodeSettings:
    coord_url: str = "ws://localhost:8000"
    # S23 meta-bootstrap: an URL serving small JSON {coord_url, api_key,
    # model_id}. Consulted at agent startup and on every reconnect so the
    # coordinator can migrate machines without touching node configs. Only
    # `coord_url` is read here — the join token NEVER comes from the (public)
    # meta document. https:// URLs are normalized to wss:// for nodes.
    meta_url: str | None = None
    join_token: str = DEFAULT_JOIN_TOKEN
    node_id: str | None = None
    heartbeat_interval_s: float = 5.0
    state_path: str = field(default_factory=_default_state_path)
    model_id: str | None = None
    model_cache_dir: str = "shard_cache"
    job_timeout_s: float = 120.0
    # Peer-to-peer shard sharing (S11 extension): this node serves its cached
    # shards to siblings over the LAN (port 0 = OS-assigned) and downloads from
    # peers instead of always pulling from the coordinator's model store.
    peer_enabled: bool = True
    peer_bind_host: str = "0.0.0.0"
    peer_port: int = 0
    # Stub network figures until the S10 measurement work (spec §6 notes they are
    # reported values; the coordinator's scoring treats all claims as unverified).
    net_bw_mbps: float = 100.0
    net_lat_ms_p95: float = 50.0
    reconnect_min_s: float = 0.5
    reconnect_max_s: float = 8.0
    log_json: bool = False
    # Staging dir for model exports (plan §3). Used only by the exporter
    # subprocess, not the agent runtime; must stay under the node's writable area.
    export_work_dir: str = "export_work"
    # S22 instant-serving: warm-tier policy. `warm_budget_gb` caps resident
    # stage memory (the node clamps it against actual RAM at startup);
    # `warm_mode` picks how far provisioning goes: "resident" keeps built
    # stages in RAM, "mmap" builds against file-backed weights (evictable,
    # slower when RAM-starved), "files" only verifies + caches shard bytes.
    warm_budget_gb: float = 3.0
    warm_models: int = 2
    warm_mode: str = "resident"
    # Concurrent replica sessions this node accepts (round-robin interleaved;
    # per-session KV caches). Coordinator also routes by this.
    max_sessions: int = 4
    # Direct node-to-node activation relay via the peer server (S22e); the
    # coordinator relay stays as automatic fallback.
    direct_relay: bool = True

    @property
    def http_base_url(self) -> str:
        return self.coord_url.replace("wss://", "https://").replace("ws://", "http://").rstrip("/")

    @property
    def ws_base_url(self) -> str:
        return self.coord_url.strip().rstrip("/")

    @classmethod
    def from_env(cls) -> NodeSettings:
        env = os.environ
        return cls(
            coord_url=env.get("DAIN_COORD_URL", "ws://localhost:8000"),
            meta_url=env.get("DAIN_META_URL") or None,
            join_token=env.get("DAIN_JOIN_TOKEN", DEFAULT_JOIN_TOKEN),
            node_id=env.get("DAIN_NODE_ID"),
            heartbeat_interval_s=float(env.get("DAIN_HEARTBEAT_S", "5.0")),
            state_path=env.get("DAIN_NODE_STATE_PATH") or _default_state_path(),
            model_id=env.get("DAIN_MODEL"),
            model_cache_dir=env.get("DAIN_MODEL_CACHE", "shard_cache"),
            job_timeout_s=float(env.get("DAIN_JOB_TIMEOUT_S", "120")),
            peer_enabled=env.get("DAIN_PEER_ENABLED", "").lower() not in ("0", "false", "no"),
            peer_bind_host=env.get("DAIN_PEER_HOST", "0.0.0.0"),
            peer_port=int(env.get("DAIN_PEER_PORT", "0")),
            net_bw_mbps=float(env.get("DAIN_NET_BW_MBPS", "100")),
            net_lat_ms_p95=float(env.get("DAIN_NET_LAT_MS", "50")),
            log_json=env.get("DAIN_LOG_JSON", "").lower() in ("1", "true", "yes"),
            export_work_dir=env.get("DAIN_EXPORT_WORK_DIR", "export_work"),
            warm_budget_gb=float(env.get("DAIN_WARM_BUDGET_GB", "3")),
            warm_models=int(env.get("DAIN_WARM_MODELS", "2")),
            warm_mode=env.get("DAIN_WARM_MODE", "resident").lower(),
            max_sessions=int(env.get("DAIN_MAX_SESSIONS", "4")),
            direct_relay=env.get("DAIN_DIRECT_RELAY", "").lower() not in ("0", "false", "no"),
        )

    @classmethod
    def from_config(cls, config: dict, base_dir: Path) -> NodeSettings:
        """Build settings from a ``config.json`` dict.

        Relative paths in the config are resolved against *base_dir* (the
        directory that contains the exe or the project root).
        """

        def _resolve(val: str | None, default: str) -> str:
            if not val:
                return default
            p = Path(val)
            return str(p if p.is_absolute() else base_dir / p)

        default_state = _default_state_path()
        legacy = base_dir / "node_state.json"
        explicit_state = config.get("state_path")
        if explicit_state:
            candidate = Path(_resolve(str(explicit_state), str(legacy)))
        else:
            candidate = legacy

        # Backward compat: keep an existing real legacy file unless the new
        # default already exists. Never use a directory/junction (Scoop persist
        # can leave node_state.json as a dir/junction, causing PermissionError).
        if candidate.is_file():
            state_path = str(candidate) if candidate != Path(default_state) else str(candidate)
            # Prefer new default if it already exists (migrated install).
            if candidate == legacy and Path(default_state).is_file():
                state_path = default_state
        elif candidate.exists() and not candidate.is_file():
            # Directory/junction/broken target — never writable as state file.
            state_path = default_state
        elif candidate == legacy:
            # Legacy default path, not an existing regular file: use writable default.
            state_path = default_state
        else:
            # Explicit custom path that doesn't exist yet — respect it.
            state_path = str(candidate)

        return cls(
            coord_url=config.get("coord_url") or "ws://localhost:8000",
            meta_url=config.get("meta_url") or None,
            join_token=config.get("join_token", DEFAULT_JOIN_TOKEN),
            node_id=config.get("node_id") or None,
            heartbeat_interval_s=float(config.get("heartbeat_s", 5.0)),
            state_path=state_path,
            model_id=config.get("model") or None,
            model_cache_dir=_resolve(config.get("cache_dir"), str(base_dir / "shard_cache")),
            job_timeout_s=float(config.get("job_timeout_s", 120.0)),
            peer_enabled=bool(config.get("peer_enabled", True)),
            peer_bind_host=str(config.get("peer_host", "0.0.0.0")),
            peer_port=int(config.get("peer_port", 0)),
            net_bw_mbps=float(config.get("net_bw_mbps", 100.0)),
            net_lat_ms_p95=float(config.get("net_lat_ms", 50.0)),
            reconnect_min_s=float(config.get("reconnect_min_s", 0.5)),
            reconnect_max_s=float(config.get("reconnect_max_s", 8.0)),
            log_json=bool(config.get("log_json", False)),
            export_work_dir=config.get("export_work_dir") or "export_work",
            warm_budget_gb=float(config.get("warm_budget_gb", 3.0)),
            warm_models=int(config.get("warm_models", 2)),
            warm_mode=str(config.get("warm_mode", "resident")).lower(),
            max_sessions=int(config.get("max_sessions", 4)),
            direct_relay=bool(config.get("direct_relay", True)),
        )
