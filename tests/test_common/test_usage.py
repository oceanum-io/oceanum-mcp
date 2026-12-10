"""Egress usage lookups and the over-quota result (#60), against a mocked
egress usage service."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import patch

import httpx2
import pytest
from fastmcp.server.auth import AccessToken

from oceanum_mcp.common import usage
from oceanum_mcp.common.client import CREDENTIAL_CLAIM
from oceanum_mcp.common.config import DEFAULT_UPGRADE_URL

TOKEN = "dm-token-123"
JWT_CREDENTIAL = "Bearer eyJhbGciOi.payload.sig"
NOW = datetime(2026, 12, 11, 9, 30, tzinfo=timezone.utc)

# /egress/me as the live service answers it.
FREE_OVER = {
    "orgname": "_user_auth0|abc",
    "usage_gb": 10.4,
    "quota_gb": 10.0,
    "remaining_gb": 0.0,
    "percentage_used": 104.0,
    "is_over_quota": True,
    "billing_period_start": "2026-12-01T00:00:00Z",
    "last_updated": "2026-12-11T09:20:00Z",
}
FREE_UNDER = {
    **FREE_OVER,
    "usage_gb": 2.5,
    "remaining_gb": 7.5,
    "percentage_used": 25.0,
    "is_over_quota": False,
}


def hosted(credential: str):
    """An authenticated hosted request carrying credential."""
    access = AccessToken(
        token="t", client_id="user", scopes=[], claims={CREDENTIAL_CLAIM: credential}
    )
    return patch("fastmcp.server.dependencies.get_access_token", return_value=access)


class TestIsOverQuotaError:
    @pytest.mark.parametrize(
        "message",
        [
            "User is over egress quota",
            # Session.acquire wraps the gateway's 403 body.
            "Error when acquiring datamesh session Failed to create session "
            'with error: {"detail":"User is over egress quota"}',
        ],
    )
    def test_gateway_refusal(self, message: str) -> None:
        assert usage.is_over_quota_error(message)

    @pytest.mark.parametrize(
        "message",
        [
            "User is within egress quota",
            "User not found in egress monitoring service",
            "You do not have permission to access this datasource",
        ],
    )
    def test_other_errors(self, message: str) -> None:
        assert not usage.is_over_quota_error(message)


class TestResetTime:
    def test_first_of_next_month(self) -> None:
        reset = usage.reset_time(now=NOW)
        assert reset == datetime(2027, 1, 1, tzinfo=timezone.utc)

    def test_mid_year(self) -> None:
        moment = datetime(2026, 2, 28, 23, 59, tzinfo=timezone.utc)
        reset = usage.reset_time(now=moment)
        assert reset == datetime(2026, 3, 1, tzinfo=timezone.utc)

    def test_from_billing_period_start(self) -> None:
        # The service's period start decides, not this server's clock: with a
        # clock still in November and the service already in December's
        # period, the reset is 1 January, not 1 December.
        slow_clock = datetime(2026, 11, 30, 23, 59, 30, tzinfo=timezone.utc)
        assert usage.reset_time("2026-12-01T00:00:00Z", now=slow_clock) == datetime(
            2027, 1, 1, tzinfo=timezone.utc
        )
        assert usage.reset_time(now=slow_clock) == datetime(
            2026, 12, 1, tzinfo=timezone.utc
        )

    def test_mid_month_period_start(self) -> None:
        start = "2026-12-05T12:00:00+00:00"
        assert usage.reset_time(start, now=NOW) == datetime(
            2027, 1, 1, tzinfo=timezone.utc
        )

    @pytest.mark.parametrize(
        "start",
        [None, "", "not a date", "2026-10-01T00:00:00Z"],  # last one has ended
    )
    def test_falls_back_to_calendar_month(self, start) -> None:
        assert usage.reset_time(start, now=NOW) == datetime(
            2027, 1, 1, tzinfo=timezone.utc
        )


class TestFetchUsage:
    def test_token_goes_in_datamesh_header(self, service) -> None:
        fake = service(body=FREE_UNDER)
        found = usage.fetch_usage(TOKEN)
        (request,) = fake.requests
        assert str(request.url) == "https://datamesh.oceanum.io/egress/me"
        assert request.headers["X-DATAMESH-TOKEN"] == TOKEN
        assert "Authorization" not in request.headers
        assert found.used_gb == 2.5
        assert found.quota_gb == 10.0
        assert found.remaining_gb == 7.5
        assert found.over_quota is False
        assert found.organisation == "_user_auth0|abc"

    def test_jwt_goes_in_authorization(self, service) -> None:
        fake = service(body=FREE_UNDER)
        usage.fetch_usage(JWT_CREDENTIAL)
        (request,) = fake.requests
        assert request.headers["Authorization"] == JWT_CREDENTIAL
        assert "X-DATAMESH-TOKEN" not in request.headers

    def test_follows_datamesh_service(self, service, monkeypatch) -> None:
        monkeypatch.setenv("DATAMESH_SERVICE", "https://datamesh.example.test/")
        fake = service(body=FREE_UNDER)
        usage.fetch_usage(TOKEN)
        assert str(fake.requests[0].url) == "https://datamesh.example.test/egress/me"

    @pytest.mark.parametrize("quota", [0, 0.0, None])
    def test_zero_or_missing_quota_is_unlimited(self, service, quota) -> None:
        service(body={**FREE_UNDER, "quota_gb": quota, "is_over_quota": False})
        found = usage.fetch_usage(TOKEN)
        assert found.quota_gb is None
        assert found.remaining_gb is None

    def test_remaining_never_negative(self, service) -> None:
        service(body=FREE_OVER)
        assert usage.fetch_usage(TOKEN).remaining_gb == 0.0

    @pytest.mark.parametrize(
        ("status", "phrase"),
        [
            (401, "did not accept"),
            (403, "did not accept"),
            (404, "No egress usage"),
            (500, "HTTP 500"),
            (302, "HTTP 302"),
        ],
    )
    def test_error_statuses(self, service, status, phrase) -> None:
        service(status=status, body={"detail": "x"})
        with pytest.raises(usage.UsageError, match=phrase):
            usage.fetch_usage(TOKEN)

    @pytest.mark.parametrize(
        "body", [[], "text", {"quota_gb": 10}, {"usage_gb": "ten"}, {"usage_gb": True}]
    )
    def test_malformed_answer(self, service, body) -> None:
        service(body=body)
        with pytest.raises(usage.UsageError):
            usage.fetch_usage(TOKEN)

    def test_unreachable(self, service) -> None:
        def refuse(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ConnectError("refused", request=request)

        service(handler=refuse)
        with pytest.raises(usage.UsageError, match="could not be reached"):
            usage.fetch_usage(TOKEN)

    def test_timeout(self, service) -> None:
        def slow(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ReadTimeout("slow", request=request)

        service(handler=slow)
        with pytest.raises(usage.UsageError, match="in time"):
            usage.fetch_usage(TOKEN)

    def test_error_never_echoes_credential(self, service) -> None:
        service(status=403, body={"detail": TOKEN})
        with pytest.raises(usage.UsageError) as caught:
            usage.fetch_usage(TOKEN)
        assert TOKEN not in str(caught.value)


def _usage(**overrides: Any) -> usage.Usage:
    fields: dict[str, Any] = {
        "organisation": "_user_auth0|abc",
        "used_gb": 10.4,
        "quota_gb": 10.0,
        "over_quota": True,
        "billing_period_start": "2026-12-01T00:00:00Z",
        "last_updated": "2026-12-11T09:20:00Z",
    }
    return usage.Usage(**{**fields, **overrides})


class TestOverQuotaFields:
    def test_with_usage(self) -> None:
        fields = usage.over_quota_fields(_usage(), NOW)
        assert list(fields)[0] == "error"
        assert "10.4 GB of 10 GB used" in fields["error"]
        assert "resets on 2027-01-01 at 00:00 UTC" in fields["error"]
        assert DEFAULT_UPGRADE_URL in fields["error"]
        assert fields["over_quota"] is True
        assert fields["egress_used_gb"] == 10.4
        assert fields["egress_quota_gb"] == 10.0
        assert fields["resets_at"] == "2027-01-01T00:00:00Z"
        assert fields["upgrade_url"] == DEFAULT_UPGRADE_URL
        assert "Do not retry" in fields["next_step"]

    def test_upgrade_url_from_environment(self, monkeypatch) -> None:
        monkeypatch.setenv("OCEANUM_MCP_UPGRADE_URL", "https://oceanum.io/upgrade")
        fields = usage.over_quota_fields(_usage(), NOW)
        assert fields["upgrade_url"] == "https://oceanum.io/upgrade"
        assert "https://oceanum.io/upgrade" in fields["error"]

    def _assert_no_numbers(self, fields: dict[str, Any]) -> None:
        assert "used up," in fields["error"]
        assert " GB" not in fields["error"]
        assert "egress_used_gb" not in fields
        assert "egress_quota_gb" not in fields
        assert fields["over_quota"] is True
        assert fields["resets_at"] == "2027-01-01T00:00:00Z"
        assert fields["upgrade_url"] == DEFAULT_UPGRADE_URL

    def test_lookup_failed(self) -> None:
        self._assert_no_numbers(usage.over_quota_fields(None, NOW))

    def test_lagging_numbers_not_shown(self) -> None:
        # The gateway refused, but the measured usage is still under quota:
        # numbers that contradict the refusal are left out.
        lagging = _usage(used_gb=2.5, over_quota=False)
        self._assert_no_numbers(usage.over_quota_fields(lagging, NOW))

    def test_unlimited_not_shown(self) -> None:
        unlimited = _usage(quota_gb=None, over_quota=False)
        self._assert_no_numbers(usage.over_quota_fields(unlimited, NOW))


class TestUnlimitedNeverOverQuota:
    @pytest.mark.parametrize("quota", [0, None])
    def test_service_flag_ignored(self, service, quota) -> None:
        service(body={**FREE_OVER, "quota_gb": quota, "is_over_quota": True})
        found = usage.fetch_usage(TOKEN)
        assert found.quota_gb is None
        assert found.over_quota is False
        fields = usage.usage_fields(found, NOW)
        assert fields["over_quota"] is False
        assert fields["egress_quota_gb"] is None
        assert fields["egress_remaining_gb"] is None


class TestUnexpectedErrors:
    def test_invalid_service_url(self, service, monkeypatch) -> None:
        monkeypatch.setattr(usage, "datamesh_service", lambda: "https://bad\x00host")
        service(body=FREE_UNDER)
        with pytest.raises(usage.UsageError, match="lookup failed"):
            usage.fetch_usage(TOKEN)

    def test_unexpected_exception_type_only(self, service) -> None:
        def broken(request: httpx2.Request) -> httpx2.Response:
            raise RuntimeError(f"bug with {TOKEN}")

        service(handler=broken)
        with pytest.raises(usage.UsageError) as caught:
            usage.fetch_usage(TOKEN)
        assert str(caught.value) == "The egress usage lookup failed (RuntimeError)."
