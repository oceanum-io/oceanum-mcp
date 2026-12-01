"""Audit logging for tools that change user data (oceanum-mcp#42).

Every write or delete records who asked (the verified caller), what path it
touched and the MCP request ID, on the ``oceanum_mcp.audit`` logger. The
record is emitted *before* the operation runs, with the outcome logged after,
so a call that crashes midway still leaves a trace.
"""

from __future__ import annotations

import logging
from typing import Any

audit_logger = logging.getLogger("oceanum_mcp.audit")


def caller_identity() -> str:
    """The verified identity behind the current tool call.

    Network transports carry an AccessToken (its subject, else client_id);
    stdio runs as the local user's own token, recorded as ``local``. Never
    the credential itself.
    """
    try:
        from fastmcp.server.dependencies import get_access_token

        access = get_access_token()
    except Exception:  # no request context
        access = None
    if access is None:
        return "local"
    return str(getattr(access, "subject", None) or access.client_id or "unknown")


def request_id() -> str | None:
    """The MCP request ID of the current tool call, if there is one."""
    try:
        from fastmcp.server.dependencies import get_context

        rid = get_context().request_id
    except Exception:  # called outside a request (direct call, tests)
        return None
    return None if rid is None else str(rid)


def audit(action: str, path: str, outcome: str, **extra: Any) -> None:
    """Log one audit record for a write/delete tool call."""
    fields = {
        "action": action,
        "caller": caller_identity(),
        "path": path,
        "request_id": request_id(),
        "outcome": outcome,
        **extra,
    }
    audit_logger.info(
        "storage %s %s caller=%s path=%s request_id=%s",
        action,
        outcome,
        fields["caller"],
        path,
        fields["request_id"],
        extra={"audit": fields},
    )
