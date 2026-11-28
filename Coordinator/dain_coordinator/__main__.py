"""Entry point: ``python -m dain_coordinator`` starts the coordinator API.

Settings come from ``Coordinator/config.json`` (a full default is written on
first run) with environment variables winning per-field; see
``dain_coordinator.config.resolve_settings``.
"""

import logging
import os
import socket
from dataclasses import replace

import uvicorn

from dain_coordinator.app import create_app
from dain_coordinator.config import resolve_settings


def _find_open_port(host: str, preferred: int) -> int:
    """Return *preferred* if free, else scan nearby ports."""
    for port in [preferred, preferred + 1, preferred + 2, 8080, 8888, 9000]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            # Uvicorn binds with SO_REUSEADDR, so the probe must too: otherwise
            # a restart sees the previous process's TIME_WAIT connections as
            # "port busy" and silently moves the API to 8001, breaking whatever
            # reverse proxy points at the configured port. SO_REUSEADDR does
            # not let us steal a port that still has an active listener.
            if os.name != "nt":
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No free port found near {preferred}")


def main() -> None:
    settings, path, created = resolve_settings()
    log = logging.getLogger("dain.coordinator")
    log.info(
        "coordinator_start host=%s port=%d config=%s config_created=%s",
        settings.host,
        settings.port,
        path,
        created,
    )
    port = _find_open_port(settings.host, settings.port)
    if port != settings.port:
        print(f"[DAIN] Port {settings.port} busy — using {port}")
        # Write the port back so the discovery responder and any other
        # settings consumers advertise the port uvicorn actually binds.
        settings = replace(settings, port=port)
    # Client-IP resolution (X-Forwarded-For, rightmost trusted hop) happens in
    # ClientIPMiddleware — uvicorn's own proxy_headers rewriting must stay OFF
    # so the raw socket peer remains available for security decisions (e.g.
    # the tailnet keyless-admin range can never be spoofed via XFF).
    uvicorn.run(create_app(settings, settings_path=str(path)), host=settings.host, port=port)


if __name__ == "__main__":
    main()
