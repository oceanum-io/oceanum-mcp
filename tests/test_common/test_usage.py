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
        assert usage.reset_time(NOW) == datetime(2027, 1, 1, tzinfo=timezone.utc)

    def test_mid_year(self) -> None:
        moment = datetime(2026, 2, 28, 23, 59, tzinfo=timezone.utc)
        assert usage.reset_time(moment) == datetime(2026, 3, 1, tzinfo=timezone.utc)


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


class TestOverQuotaFields:
    @pytest.fixture(autouse=True)
    def _stdio_token(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DATAMESH_TOKEN", TOKEN)

    def test_with_usage(self, service) -> None:
        service(body=FREE_OVER)
        fields = usage.over_quota_fields(NOW)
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

    def test_upgrade_url_from_environment(self, service, monkeypatch) -> None:
        monkeypatch.setenv("OCEANUM_MCP_UPGRADE_URL", "https://oceanum.io/upgrade")
        service(body=FREE_OVER)
        fields = usage.over_quota_fields(NOW)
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

    @pytest.mark.parametrize("status", [403, 404, 500])
    def test_lookup_fails(self, service, status) -> None:
        service(status=status, body={"detail": "x"})
        self._assert_no_numbers(usage.over_quota_fields(NOW))

    def test_lookup_unreachable(self, service) -> None:
        def refuse(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ConnectError("refused", request=request)

        service(handler=refuse)
        self._assert_no_numbers(usage.over_quota_fields(NOW))

    def test_lookup_raises_unexpectedly(self, service) -> None:
        def broken(request: httpx2.Request) -> httpx2.Response:
            raise RuntimeError("bug")

        service(handler=broken)
        self._assert_no_numbers(usage.over_quota_fields(NOW))

    def test_no_credential(self, service, monkeypatch) -> None:
        monkeypatch.delenv("DATAMESH_TOKEN")
        monkeypatch.delenv("DATAMESH_TOKEN_FILE", raising=False)
        monkeypatch.delenv("DATAMESH_TOKEN_KEYRING", raising=False)
        fake = service(body=FREE_UNDER)
        self._assert_no_numbers(usage.over_quota_fields(NOW))
        assert fake.requests == []

    def test_lagging_numbers_not_shown(self, service) -> None:
        # The gateway refused, but the measured usage is still under quota:
        # numbers that contradict the refusal are left out.
        service(body=FREE_UNDER)
        self._assert_no_numbers(usage.over_quota_fields(NOW))

    def test_unlimited_not_shown(self, service) -> None:
        service(body={**FREE_OVER, "quota_gb": 0})
        self._assert_no_numbers(usage.over_quota_fields(NOW))

    def test_hosted_jwt_credential_used(self, service, monkeypatch) -> None:
        monkeypatch.delenv("DATAMESH_TOKEN")
        fake = service(body=FREE_OVER)
        with hosted(JWT_CREDENTIAL):
            fields = usage.over_quota_fields(NOW)
        assert fields["egress_used_gb"] == 10.4
        assert fake.requests[0].headers["Authorization"] == JWT_CREDENTIAL

    def test_hosted_token_credential_used(self, service, monkeypatch) -> None:
        monkeypatch.delenv("DATAMESH_TOKEN")
        fake = service(body=FREE_OVER)
        with hosted("hosted-token"):
            fields = usage.over_quota_fields(NOW)
        assert fields["egress_used_gb"] == 10.4
        assert fake.requests[0].headers["X-DATAMESH-TOKEN"] == "hosted-token"
