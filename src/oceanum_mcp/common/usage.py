"""Datamesh egress usage of the caller's organisation (free tier, #60).

Usage comes from GET {DATAMESH_SERVICE}/egress/me, the egress-monitoring
service's answer for the organisation the credential belongs to. It is the
service the gateway consults when it refuses a session as over quota, so its
numbers agree with the refusal. (The metadata server's /user/{name}/quota/
also carries an egress_used field, but nothing updates it: it reads 0.)
The request carries the tool call's own credential, as the oceanum client
does: a Datamesh token as X-DATAMESH-TOKEN, an Auth0 JWT ("Bearer <jwt>")
as Authorization. It only goes to the configured Datamesh service, which
already receives that credential, and redirects are not followed.

The gateway refuses an over-quota organisation with a 403 whose detail is
"User is over egress quota"; the oceanum client raises it with that text in
the message. over_quota_fields turns it into a tool result an agent can relay:
usage, limit, reset date and upgrade link, or, if the usage lookup failed,
the same without numbers. The caller resolves the credential and bounds the
lookup (the Datamesh server's _over_quota_fields).

The billing period is the calendar month in UTC, so the quota resets at
00:00 UTC on the first of the month after billing_period_start.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx2

from oceanum_mcp.common.config import datamesh_service, upgrade_url
from oceanum_mcp.common.notices import auth_headers

USAGE_PATH = "/egress/me"
TIMEOUT = httpx2.Timeout(connect=2.0, read=5.0, write=2.0, pool=2.0)

# The gateway's over-quota refusal, "User is over egress quota", wherever the
# oceanum client puts it in an exception message.
_OVER_QUOTA_RE = re.compile(r"\bover egress quota\b", re.IGNORECASE)

# What the agent does with an over-quota result.
NEXT_STEP = (
    "Tell the user their egress quota is used up, when it resets, and give "
    "them the upgrade link. Do not retry or split the request: every Datamesh "
    "data request fails the same way until the quota resets."
)


class UsageError(Exception):
    """The usage lookup failed. The message never contains the credential."""


@dataclass(frozen=True)
class Usage:
    """Egress of an organisation in the current billing period, in GB."""

    organisation: str | None
    used_gb: float
    quota_gb: float | None  # None: unlimited
    over_quota: bool
    billing_period_start: str | None
    last_updated: str | None

    @property
    def remaining_gb(self) -> float | None:
        if self.quota_gb is None:
            return None
        return max(self.quota_gb - self.used_gb, 0.0)


_client: httpx2.Client | None = None
_client_lock = threading.Lock()


def _http_client() -> httpx2.Client:
    """The process's shared HTTP client (connection reuse across calls)."""
    global _client
    with _client_lock:
        if _client is None:
            _client = new_client()
        return _client


def new_client(transport: httpx2.BaseTransport | None = None) -> httpx2.Client:
    """An HTTP client configured for usage lookups (tests pass a transport)."""
    return httpx2.Client(timeout=TIMEOUT, follow_redirects=False, transport=transport)


def is_over_quota_error(message: str) -> bool:
    """Whether an error message is the gateway's over-quota refusal."""
    return bool(_OVER_QUOTA_RE.search(message))


def _next_month(moment: datetime) -> datetime:
    """00:00 UTC on the first of the month after moment's (UTC) month."""
    moment = moment.astimezone(timezone.utc)
    if moment.month == 12:
        return datetime(moment.year + 1, 1, 1, tzinfo=timezone.utc)
    return datetime(moment.year, moment.month + 1, 1, tzinfo=timezone.utc)


def _parse_time(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def reset_time(
    billing_period_start: str | None = None, now: datetime | None = None
) -> datetime:
    """When the current billing period ends: the first of the month after
    billing_period_start, when the service gave one that has not already
    ended; otherwise 00:00 UTC on the first of next month."""
    now = now or datetime.now(timezone.utc)
    start = _parse_time(billing_period_start) if billing_period_start else None
    if start is not None:
        reset = _next_month(start)
        if reset > now:
            return reset
    return _next_month(now)


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UsageError(f"The egress usage service sent no valid {field}.")
    return float(value)


def fetch_usage(credential: str) -> Usage:
    """The egress usage of credential's organisation. Raises UsageError."""
    try:
        resp = _http_client().get(
            f"{datamesh_service().rstrip('/')}{USAGE_PATH}",
            headers=auth_headers(credential),
        )
    except httpx2.TimeoutException:
        raise UsageError("The egress usage service did not answer in time.") from None
    except httpx2.HTTPError as exc:
        raise UsageError(
            f"The egress usage service could not be reached ({type(exc).__name__})."
        ) from None
    except Exception as exc:  # noqa: BLE001 - e.g. InvalidURL from DATAMESH_SERVICE
        # Type name only: the message could quote the request or credential.
        raise UsageError(
            f"The egress usage lookup failed ({type(exc).__name__})."
        ) from None
    if resp.status_code in (401, 403):
        raise UsageError("The egress usage service did not accept the credential.")
    if resp.status_code == 404:
        raise UsageError("No egress usage is recorded for this organisation yet.")
    if resp.status_code != 200:
        raise UsageError(f"The egress usage service answered HTTP {resp.status_code}.")
    try:
        data = resp.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise UsageError("The egress usage service sent an unexpected answer.")
    used = _number(data.get("usage_gb"), "usage_gb")
    quota_raw = data.get("quota_gb")
    # 0 (or no quota) means unlimited.
    quota = None if quota_raw is None else _number(quota_raw, "quota_gb") or None
    over = data.get("is_over_quota")
    if quota is None:
        over = False  # an unlimited quota is never used up
    elif not isinstance(over, bool):
        over = used >= quota
    org = data.get("orgname")
    start = data.get("billing_period_start")
    updated = data.get("last_updated")
    return Usage(
        organisation=org if isinstance(org, str) else None,
        used_gb=used,
        quota_gb=quota,
        over_quota=over,
        billing_period_start=start if isinstance(start, str) else None,
        last_updated=updated if isinstance(updated, str) else None,
    )


def _gb(value: float) -> str:
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def usage_fields(usage: Usage, now: datetime | None = None) -> dict[str, Any]:
    """get_usage's answer for usage."""
    out: dict[str, Any] = {
        "organisation": usage.organisation,
        "egress_used_gb": round(usage.used_gb, 3),
        "egress_quota_gb": (
            round(usage.quota_gb, 3) if usage.quota_gb is not None else None
        ),
        "egress_remaining_gb": (
            round(usage.remaining_gb, 3) if usage.remaining_gb is not None else None
        ),
        "over_quota": usage.over_quota,
        "billing_period_start": usage.billing_period_start,
        "resets_at": _iso(reset_time(usage.billing_period_start, now)),
        "last_updated": usage.last_updated,
    }
    if usage.quota_gb is None:
        out["note"] = "This organisation's egress is unlimited."
    else:
        out["upgrade_url"] = upgrade_url()
    return out


def over_quota_fields(
    usage: Usage | None, now: datetime | None = None
) -> dict[str, Any]:
    """The tool result for the gateway's over-quota refusal, given the
    caller's usage (None if the lookup failed).

    States usage and limit when usage confirms the quota is used up; with no
    usage, or (possibly lagging) numbers that do not show it used up, the
    result still says the quota is used up, without numbers.
    """
    reset = reset_time(usage.billing_period_start if usage else None, now)
    link = upgrade_url()
    numbers: dict[str, float] = {}
    amount = ""
    if usage is not None and usage.quota_gb is not None and usage.over_quota:
        amount = f" ({_gb(usage.used_gb)} GB of {_gb(usage.quota_gb)} GB used)"
        numbers = {
            "egress_used_gb": round(usage.used_gb, 3),
            "egress_quota_gb": round(usage.quota_gb, 3),
        }
    # "error" first, so a client that truncates still sees the message.
    return {
        "error": (
            "Your organisation's Datamesh egress quota for this month is used "
            f"up{amount}, so Datamesh refused this request. The quota resets "
            f"on {reset:%Y-%m-%d} at 00:00 UTC. To keep working before then, "
            f"upgrade: {link}"
        ),
        "over_quota": True,
        **numbers,
        "resets_at": _iso(reset),
        "upgrade_url": link,
        "next_step": NEXT_STEP,
    }
