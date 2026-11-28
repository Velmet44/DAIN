"""Persistent node identity (spec §11): stable node_id + issued node_token.

The token issued at first registration is stored locally so the agent can
re-register after restarts/OFFLINE without re-joining; history stays keyed to
the stable node_id.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import socket
import time
from dataclasses import dataclass

log = logging.getLogger("dain.node.identity")


def generate_node_id() -> str:
    host = socket.gethostname().split(".")[0] or "host"
    return f"node-{host}-{secrets.token_hex(2)}"


@dataclass
class IdentityState:
    node_id: str
    node_token: str | None = None

    @classmethod
    def load(cls, path: str) -> IdentityState | None:
        """Load persisted identity; missing or corrupt files yield None (fresh join)."""
        try:
            with open(path, encoding="utf-8-sig") as fh:
                data = json.load(fh)
            node_id, token = data["node_id"], data.get("node_token")
            if not isinstance(node_id, str) or not node_id:
                return None
            return cls(node_id=node_id, node_token=token)
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError):
            log.warning("identity_state_unreadable path=%s (starting fresh)", path)
            return None

    @classmethod
    def create(cls, path: str, node_id: str | None = None) -> IdentityState:
        state = cls(node_id=node_id or generate_node_id())
        state.save(path)
        return state

    def save(self, path: str) -> None:
        """Atomic write (tmp + replace) so a crash never truncates the identity.

        On Windows a fresh AV/indexer scan can briefly lock the brand-new tmp
        file and `os.replace` then fails with access-denied — retry a few
        times, then fall back to a direct (non-atomic) write and finally to
        logging, so a transient filesystem hiccup can never kill first-ever
        startup (S25 donor flow runs on stock home PCs).
        """
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        payload = json.dumps({"node_id": self.node_id, "node_token": self.node_token})
        tmp = f"{path}.tmp-{secrets.token_hex(4)}"
        for _ in range(5):
            try:
                with open(tmp, "w", encoding="utf-8") as fh:
                    fh.write(payload)
                os.replace(tmp, path)
                return
            except OSError:
                time.sleep(0.5)
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(payload)
        except OSError as exc:
            log.warning("identity_save_failed path=%s err=%s (continuing unsaved)", path, exc)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
