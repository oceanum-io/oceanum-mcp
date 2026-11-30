"""Result handles with provenance (#45).

`stage_query` returns a `result_id`: a handle the next step -- `query_data`,
`export_query`, `describe_result`, sandbox code or an EIDOS view -- passes
instead of re-stating the query, and under which any number derived from it
can be cited.

INTERIM DESIGN, behind the `ResultStore` interface below. Datamesh cannot yet
cache a result by ID (the backend request is docs/backend-request-result-cache.md),
so `SelfContainedStore` puts everything the handle needs IN the handle: the
query's parameters, the datasource, its forecast cycle when known, the tool
version, the time, an expiry and a digest of the caller's credential. That
works across stateless hosted instances with no server-side state.

What it is NOT: signed. Signing needs a server secret, a token change outside
this issue's scope. So:

* a handle is bound to its caller (another credential's handle is refused),
  and replaying one always runs as the caller, so a forged handle grants
  nothing the caller could not query directly;
* its expiry and provenance are only as trustworthy as the client holding
  it. A backend store will make both authoritative without changing the
  tools.
"""

from __future__ import annotations

import base64
import hashlib
import json
import zlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol

PREFIX = "rh1."
TTL = timedelta(hours=24)
MAX_HANDLE_CHARS = 8192


class HandleError(ValueError):
    """A result_id that is malformed, expired or another caller's."""


@dataclass(frozen=True)
class Handle:
    result_id: str
    params: dict[str, Any]  # stage_query's query parameters, as called
    datasource_id: str
    created_at: str
    expires_at: str
    tool_version: str
    cycle_time: str | None
    size_bytes: int | None
    container: str | None


def caller_digest(credential: str) -> str:
    return hashlib.sha256(credential.encode()).hexdigest()[:16]


class ResultStore(Protocol):
    def mint(
        self,
        params: dict[str, Any],
        *,
        credential: str,
        tool_version: str,
        cycle_time: str | None,
        size_bytes: int | None,
        container: str | None,
    ) -> Handle: ...

    def open(self, result_id: str, *, credential: str) -> Handle: ...


def _encode(payload: dict[str, Any]) -> str:
    raw = zlib.compress(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode())
    return PREFIX + base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode(result_id: str) -> dict[str, Any]:
    if not isinstance(result_id, str) or not result_id.startswith(PREFIX):
        raise HandleError("Not a result_id from stage_query.")
    if len(result_id) > MAX_HANDLE_CHARS:
        raise HandleError("result_id is too long to be one this server issued.")
    body = result_id[len(PREFIX) :]
    try:
        raw = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
        payload = json.loads(zlib.decompress(raw))
    except Exception:
        raise HandleError("result_id is malformed.") from None
    if not isinstance(payload, dict) or payload.get("v") != 1:
        raise HandleError("result_id is malformed.")
    return payload


class SelfContainedStore:
    """Everything in the handle; no server-side state (see module docstring)."""

    def mint(
        self,
        params: dict[str, Any],
        *,
        credential: str,
        tool_version: str,
        cycle_time: str | None,
        size_bytes: int | None,
        container: str | None,
    ) -> Handle:
        now = datetime.now(timezone.utc).replace(microsecond=0)
        payload = {
            "v": 1,
            "p": params,
            "c": caller_digest(credential),
            "t": now.isoformat(),
            "x": (now + TTL).isoformat(),
            "tv": tool_version,
            "cy": cycle_time,
            "sz": size_bytes,
            "ct": container,
        }
        return self._handle(_encode(payload), payload)

    def open(self, result_id: str, *, credential: str) -> Handle:
        payload = _decode(result_id)
        if payload.get("c") != caller_digest(credential):
            raise HandleError(
                "This result_id belongs to another caller: stage the query again."
            )
        try:
            expires = datetime.fromisoformat(payload["x"])
        except (KeyError, TypeError, ValueError):
            raise HandleError("result_id is malformed.") from None
        if datetime.now(timezone.utc) > expires:
            raise HandleError("This result_id has expired: stage the query again.")
        if not isinstance(payload.get("p"), dict) or not payload["p"].get("datasource_id"):
            raise HandleError("result_id is malformed.")
        return self._handle(result_id, payload)

    @staticmethod
    def _handle(result_id: str, payload: dict[str, Any]) -> Handle:
        return Handle(
            result_id=result_id,
            params=dict(payload["p"]),
            datasource_id=str(payload["p"]["datasource_id"]),
            created_at=payload["t"],
            expires_at=payload["x"],
            tool_version=payload.get("tv") or "unknown",
            cycle_time=payload.get("cy"),
            size_bytes=payload.get("sz"),
            container=payload.get("ct"),
        )


store: ResultStore = SelfContainedStore()


def provenance(handle: Handle, query: dict[str, Any]) -> dict[str, Any]:
    """A W3C PROV-shaped record of how the result was defined.

    entity (the result) wasGeneratedBy an activity (the Datamesh query, by
    this tool version, at a time) that used an entity (the datasource, at a
    cycle when known) and wasAssociatedWith an agent (the caller, by digest:
    never the credential).
    """
    digest = _decode(handle.result_id).get("c")
    return {
        "@context": "https://www.w3.org/ns/prov.jsonld",
        "entity": {
            "id": f"oceanum:result/{hashlib.sha256(handle.result_id.encode()).hexdigest()[:24]}",
            "type": "prov:Entity",
            "prov:wasGeneratedBy": "activity",
            "size_bytes": handle.size_bytes,
            "container": handle.container,
            "expires_at": handle.expires_at,
        },
        "activity": {
            "type": "prov:Activity",
            "prov:startedAtTime": handle.created_at,
            "prov:used": "datasource",
            "prov:wasAssociatedWith": "agent",
            "query": query,
            "tool": {"name": "oceanum-mcp", "version": handle.tool_version},
        },
        "datasource": {
            "type": "prov:Entity",
            "id": f"datamesh:{handle.datasource_id}",
            "datasource_id": handle.datasource_id,
            "cycle_time": handle.cycle_time,
        },
        "agent": {"type": "prov:Agent", "caller_digest": digest},
        "signed": False,
    }
