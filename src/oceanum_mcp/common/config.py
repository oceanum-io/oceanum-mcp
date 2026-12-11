"""Shared configuration for Oceanum MCP servers."""

import os
import re
from pathlib import Path
from urllib.parse import urlsplit

# Default ceiling on bytes downloaded into the server process for inline
# results (query_data / load_datasource). Larger results must go through
# export_query or be narrowed with filters.
DEFAULT_MAX_INLINE_BYTES = 50_000_000

# Default number of rows/records previewed inline before a result is
# truncated. The byte ceiling above bounds total volume; this bounds how much
# of a within-budget tabular result is shown at once.
DEFAULT_MAX_INLINE_ROWS = 100

# Default cap, in seconds, on how long a Datamesh staging/query request may sit
# waiting for the gateway (OCE-294). The oceanum SDK waits up to 900 s per
# attempt and retries a timed-out request up to 8 times, holding a server
# worker thread throughout. Normal stages answer in seconds; 120 s leaves wide
# headroom for heavy but legitimate stages while freeing the thread 7.5x
# sooner than one SDK attempt would. Raise it for unusually heavy queries.
DEFAULT_STAGE_TIMEOUT_S = 120.0

# Transport the current process was started with. Set by the CLI before the
# server modules are imported (they are imported lazily), so import-time
# decisions like disabling local-filesystem tools in http mode can key off it.
_transport = "stdio"


def set_transport(transport: str) -> None:
    """Record the transport the server is about to run with."""
    global _transport
    _transport = transport


def is_network_transport() -> bool:
    """Whether the server runs over a network transport (http/sse).

    Network transports imply a shared, multi-tenant server: credentials come
    from the request's auth context and tools must not touch the server-local
    filesystem.
    """
    return _transport in ("http", "sse")


# Accepted env_flag values, for error messages. Those messages never echo the
# value itself: a token pasted into the wrong variable would reach the LLM.
FLAG_VALUES = "1/true/yes/on or 0/false/no/off"


def env_flag(name: str) -> bool | None:
    """A boolean environment variable: True for 1/true/yes/on, False for
    0/false/no/off or unset/empty, None for any other value (case-insensitive,
    surrounding whitespace ignored)."""
    raw = os.environ.get(name, "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("", "0", "false", "no", "off"):
        return False
    return None


def is_read_only() -> bool:
    """Whether write tools (update_metadata) should be disabled.

    Read at server start from OCEANUM_MCP_READ_ONLY; does not require a token.
    Fails fast on an unrecognised value: a misspelled flag silently leaving
    write tools enabled would fail open.
    """
    read_only = env_flag("OCEANUM_MCP_READ_ONLY")
    if read_only is None:
        raise ValueError(f"OCEANUM_MCP_READ_ONLY must be {FLAG_VALUES}")
    return read_only


def max_inline_bytes() -> int:
    """Byte threshold above which results are not downloaded inline.

    Fails fast on an unparsable value — a silently ignored limit is worse
    than a loud misconfiguration.
    """
    raw = os.environ.get("OCEANUM_MCP_MAX_INLINE_BYTES")
    if not raw:
        return DEFAULT_MAX_INLINE_BYTES
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(
            f"OCEANUM_MCP_MAX_INLINE_BYTES must be an integer byte count, got {raw!r}"
        ) from exc


def max_inline_rows() -> int:
    """Row/record count previewed inline before truncation.

    Must be a positive integer: max_rows <= 0 is the internal structure-only
    signal (used after exports), so a 0 or negative env value would silently
    suppress every preview. Fails fast rather than misbehave quietly.
    """
    raw = os.environ.get("OCEANUM_MCP_MAX_INLINE_ROWS")
    if not raw:
        return DEFAULT_MAX_INLINE_ROWS
    try:
        rows = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"OCEANUM_MCP_MAX_INLINE_ROWS must be an integer row count, got {raw!r}"
        ) from exc
    if rows < 1:
        raise ValueError(f"OCEANUM_MCP_MAX_INLINE_ROWS must be at least 1, got {rows}")
    return rows


def stage_timeout() -> float:
    """Seconds a Datamesh staging/query request may wait on the gateway.

    From OCEANUM_MCP_STAGE_TIMEOUT. It is a read timeout: the longest the
    gateway may stay silent on the socket, not a cap on total transfer time.
    Must be a positive number; fails fast on anything else.
    """
    raw = os.environ.get("OCEANUM_MCP_STAGE_TIMEOUT")
    if not raw:
        return DEFAULT_STAGE_TIMEOUT_S
    try:
        seconds = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"OCEANUM_MCP_STAGE_TIMEOUT must be a number of seconds, got {raw!r}"
        ) from exc
    if not 0 < seconds < float("inf"):
        raise ValueError(
            f"OCEANUM_MCP_STAGE_TIMEOUT must be a positive number of seconds, "
            f"got {raw!r}"
        )
    return seconds


def export_dir() -> Path | None:
    """Optional directory that export_query writes are confined to.

    Unset means exports may write to any path the process can reach.
    """
    raw = os.environ.get("OCEANUM_MCP_EXPORT_DIR")
    return Path(raw).expanduser().resolve() if raw else None


def datamesh_service() -> str:
    """Datamesh service URL from the environment (no token required)."""
    domain = os.environ.get("OCEANUM_DOMAIN", "oceanum.io")
    return os.environ.get("DATAMESH_SERVICE", f"https://datamesh.{domain}")


def storage_service() -> str:
    """Storage service URL from the environment (no token required)."""
    domain = os.environ.get("OCEANUM_DOMAIN", "oceanum.io")
    return os.environ.get("STORAGE_SERVICE", f"https://storage.{domain}")


# The Oceanum deployments whose admin service serves notices, by Datamesh
# host. Notices requests carry the caller's credential, so they only go to a
# known admin service: any other Datamesh host gets no lookup unless
# OCEANUM_ADMIN_SERVICE names one explicitly.
ADMIN_SERVICES = {
    "datamesh.oceanum.io": "https://admin.oceanum.io",
    "datamesh.oceanum.tech": "https://admin.oceanum.tech",
}
_LOCAL_HOSTS = ("localhost", "127.0.0.1")


def admin_service() -> str | None:
    """Admin service URL, which serves datasource notices; None if there is
    none to use (no token required).

    From OCEANUM_ADMIN_SERVICE, which must be an https origin (or http on
    localhost/127.0.0.1): no userinfo, path, query or fragment; anything else
    is None, not a guess. Unset, the Datamesh service's host must be one of
    ADMIN_SERVICES (datamesh.oceanum.io -> admin.oceanum.io,
    datamesh.oceanum.tech -> admin.oceanum.tech, OCEANUM_DOMAIN included,
    since it sets the Datamesh URL); any other host, e.g. a staging or local
    Datamesh, is None.
    """
    raw = os.environ.get("OCEANUM_ADMIN_SERVICE", "").strip()
    if raw:
        try:
            parts = urlsplit(raw)
            host = parts.hostname
            parts.port  # noqa: B018 - raises ValueError on a malformed port
        except ValueError:
            return None
        secure = parts.scheme == "https" or (
            parts.scheme == "http" and host in _LOCAL_HOSTS
        )
        if (
            not host
            or not secure
            or "@" in parts.netloc  # userinfo: https://admin.oceanum.io@evil
            or parts.path not in ("", "/")
            or parts.query
            or parts.fragment
            or "?" in raw
            or "#" in raw
        ):
            return None
        return f"{parts.scheme}://{parts.netloc}"
    try:
        parts = urlsplit(datamesh_service().strip())
        port = parts.port
    except ValueError:
        return None
    if parts.scheme != "https" or port not in (None, 443):
        return None
    return ADMIN_SERVICES.get(parts.hostname or "")


# Where an over-quota tool result sends the user to raise their egress quota.
# A contact form for now; OCEANUM_MCP_UPGRADE_URL replaces it when a plan
# page exists.
DEFAULT_UPGRADE_URL = "https://oceanum.io/contact/"


def upgrade_url() -> str:
    """Link an over-quota tool result offers the user, from
    OCEANUM_MCP_UPGRADE_URL (default DEFAULT_UPGRADE_URL)."""
    return os.environ.get("OCEANUM_MCP_UPGRADE_URL", "").strip() or DEFAULT_UPGRADE_URL


def notices_in_info() -> bool:
    """Whether get_datasource_info looks up the datasource's active notices.

    On unless OCEANUM_MCP_DISABLE_NOTICES is set to anything other than
    0/false/no/off: an opt-out mistyped as e.g. "ture" still opts out, which
    is the harmless direction. The get_datasource_notices tool is not
    affected: calling it is an explicit request.
    """
    return env_flag("OCEANUM_MCP_DISABLE_NOTICES") is False


def auth_mode() -> str:
    """Auth scheme for network transports, from OCEANUM_MCP_AUTH.

    - "auto" (default): accept either credential, detected per request — a
      JWT-shaped bearer is validated against the Auth0 tenant's JWKS, an
      opaque bearer against the Datamesh gateway.
    - "datamesh": the presented bearer must be a Datamesh token, validated
      against the gateway.
    - "auth0": the presented bearer must be an Auth0-issued JWT, validated
      against the tenant's JWKS and forwarded to the gateway as-is.
    - "none": no authentication — every request uses DATAMESH_TOKEN from the
      server's environment. Only for trusted-network deployments.
    """
    mode = os.environ.get("OCEANUM_MCP_AUTH", "auto").strip().lower()
    if mode not in ("auto", "datamesh", "auth0", "none"):
        raise ValueError(
            f"OCEANUM_MCP_AUTH must be one of auto, datamesh, auth0, none; got {mode!r}"
        )
    return mode


def auth0_domain() -> str:
    return os.environ.get("OCEANUM_MCP_AUTH0_DOMAIN", "auth.oceanum.io")


def auth0_audience() -> str:
    return os.environ.get("OCEANUM_MCP_AUTH0_AUDIENCE", "https://api.oceanum.io")


def public_url() -> str | None:
    """Externally visible base URL of this server, from OCEANUM_MCP_PUBLIC_URL.

    e.g. "https://mcp.oceanum.io". When set, network transports serve OAuth
    Protected Resource Metadata (RFC 9728) so OAuth clients — claude.ai
    custom connectors in particular — can discover the Auth0 authorization
    server. Unset means no discovery routes (header/bearer auth still works).
    """
    raw = os.environ.get("OCEANUM_MCP_PUBLIC_URL", "").strip().rstrip("/")
    return raw or None


# Browser origins allowed to call the hosted server cross-origin by default.
# A leading "*." matches exactly one subdomain label (not the apex).
DEFAULT_CORS_ORIGINS = (
    "https://*.oceanum.io",
    "https://*.oceanum.tech",
    "https://vscode.dev",
)

# scheme://host[:port]. Labels may not start or end with "-". A wildcard
# host is "*." followed by at least two labels, so a bare "*" or "*.io" is
# rejected. (Public suffixes such as "*.co.uk" or "*.github.io" cannot be
# told apart without a suffix list — don't configure them.)
DNS_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_CORS_ORIGIN_RE = re.compile(
    rf"(?P<scheme>https?)://"
    rf"(?P<host>\*\.{DNS_LABEL}(?:\.{DNS_LABEL})+|{DNS_LABEL}(?:\.{DNS_LABEL})*)"
    r"(?::(?P<port>[0-9]{1,5}))?"
)
_DEFAULT_PORTS = {"http": "80", "https": "443"}


def cors_origins() -> list[str]:
    """Browser origins allowed by CORS on network transports.

    From OCEANUM_MCP_CORS_ORIGINS, comma-separated. Unset means the defaults
    above; set to an empty string to disable CORS entirely. Each entry is an
    exact origin (scheme://host[:port]) optionally starting its host with
    "*." to match any single subdomain label. A scheme-default port is
    dropped, since browsers omit it from the Origin header. Fails fast on
    anything else — a malformed entry silently dropped (or widened) is worse
    than a loud misconfiguration.
    """
    raw = os.environ.get("OCEANUM_MCP_CORS_ORIGINS")
    if raw is None:
        return list(DEFAULT_CORS_ORIGINS)
    origins = []
    for entry in (o.strip().lower() for o in raw.split(",")):
        if not entry:
            continue
        match = _CORS_ORIGIN_RE.fullmatch(entry)
        port = match["port"] if match else None
        if match is None or (port is not None and not 0 < int(port) < 65536):
            raise ValueError(
                "OCEANUM_MCP_CORS_ORIGINS entries must be origins like "
                "https://app.example.com or https://*.example.com "
                f"(no paths, no bare '*'); got {entry!r}"
            )
        if port == _DEFAULT_PORTS[match["scheme"]]:
            entry = f"{match['scheme']}://{match['host']}"
        origins.append(entry)
    return origins
