"""get_usage and the over-quota tool results in the Datamesh tools (#60),
against a mocked egress usage service."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from oceanum.datamesh.exceptions import DatameshQueryError, DatameshSessionError

from oceanum_mcp.common.config import DEFAULT_UPGRADE_URL, set_transport
from oceanum_mcp.servers.datamesh import server
from tests.conftest import make_stage
from tests.test_common.test_usage import (
    FREE_OVER,
    FREE_UNDER,
    JWT_CREDENTIAL,
    TOKEN,
    hosted,
)

# What Session.acquire raises for the gateway's over-quota 403.
OVER_QUOTA = DatameshSessionError(
    "Error when acquiring datamesh session Failed to create session with "
    'error: {"detail":"User is over egress quota"}'
)


@pytest.fixture(autouse=True)
def _stdio_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATAMESH_TOKEN", TOKEN)


class TestGetUsage:
    def test_used_and_remaining(self, service) -> None:
        fake = service(body=FREE_UNDER)
        parsed = json.loads(server.get_usage())
        assert parsed["egress_used_gb"] == 2.5
        assert parsed["egress_quota_gb"] == 10.0
        assert parsed["egress_remaining_gb"] == 7.5
        assert parsed["over_quota"] is False
        assert parsed["organisation"] == "_user_auth0|abc"
        assert parsed["billing_period_start"] == "2026-12-01T00:00:00Z"
        assert parsed["resets_at"].endswith("-01T00:00:00Z")
        assert parsed["upgrade_url"] == DEFAULT_UPGRADE_URL
        assert fake.requests[0].headers["X-DATAMESH-TOKEN"] == TOKEN

    def test_unlimited(self, service) -> None:
        service(body={**FREE_UNDER, "quota_gb": 0})
        parsed = json.loads(server.get_usage())
        assert parsed["egress_quota_gb"] is None
        assert parsed["egress_remaining_gb"] is None
        assert "upgrade_url" not in parsed
        assert "unlimited" in parsed["note"]

    def test_lookup_failure(self, service) -> None:
        service(status=503, body={})
        parsed = json.loads(server.get_usage())
        assert parsed == {"error": "The egress usage service answered HTTP 503."}

    def test_no_credential(self, service, monkeypatch) -> None:
        monkeypatch.delenv("DATAMESH_TOKEN")
        monkeypatch.delenv("DATAMESH_TOKEN_FILE", raising=False)
        monkeypatch.delenv("DATAMESH_TOKEN_KEYRING", raising=False)
        fake = service(body=FREE_UNDER)
        parsed = json.loads(server.get_usage())
        assert "No Datamesh credential" in parsed["error"]
        assert fake.requests == []

    @pytest.mark.parametrize(
        ("credential", "header", "value"),
        [
            (JWT_CREDENTIAL, "Authorization", JWT_CREDENTIAL),
            ("hosted-token", "X-DATAMESH-TOKEN", "hosted-token"),
        ],
    )
    def test_hosted_credential(
        self, service, monkeypatch, credential, header, value
    ) -> None:
        monkeypatch.delenv("DATAMESH_TOKEN")
        fake = service(body=FREE_UNDER)
        set_transport("http")
        try:
            with hosted(credential):
                parsed = json.loads(server.get_usage())
        finally:
            set_transport("stdio")
        assert parsed["egress_used_gb"] == 2.5
        assert fake.requests[0].headers[header] == value


class TestOverQuotaResults:
    def test_stage_query(self, mock_conn, mock_stage, service) -> None:
        service(body=FREE_OVER)
        mock_stage.side_effect = OVER_QUOTA
        parsed = json.loads(server.stage_query(datasource_id="test-ds"))
        assert parsed["over_quota"] is True
        assert "10.4 GB of 10 GB used" in parsed["error"]
        assert parsed["upgrade_url"] in parsed["error"]
        assert parsed["resets_at"].endswith("-01T00:00:00Z")
        assert parsed["query"]["datasource"] == "test-ds"

    def test_query_data(self, mock_conn, mock_stage, service) -> None:
        service(body=FREE_OVER)
        mock_stage.return_value = make_stage()
        mock_conn.query.side_effect = DatameshQueryError("User is over egress quota")
        parsed = json.loads(server.query_data(datasource_id="test-ds"))
        assert parsed["over_quota"] is True
        assert parsed["egress_used_gb"] == 10.4

    def test_hosted_export(self, mock_conn, service) -> None:
        service(body=FREE_OVER)
        with patch.object(server, "_download_stage", side_effect=OVER_QUOTA):
            set_transport("http")
            try:
                with hosted(JWT_CREDENTIAL):
                    parsed = json.loads(server.export_query(datasource_id="test-ds"))
            finally:
                set_transport("stdio")
        assert parsed["over_quota"] is True
        assert "download_url" not in parsed
        assert parsed["egress_quota_gb"] == 10.0

    def test_quota_lookup_fails(self, mock_conn, mock_stage, service) -> None:
        service(status=500, body={})
        mock_stage.side_effect = OVER_QUOTA
        parsed = json.loads(server.stage_query(datasource_id="test-ds"))
        assert parsed["over_quota"] is True
        assert "quota for this month is used up," in parsed["error"]
        assert "egress_used_gb" not in parsed
        assert parsed["upgrade_url"] == DEFAULT_UPGRADE_URL

    def test_other_errors_unchanged(self, mock_conn, mock_stage, service) -> None:
        fake = service(body=FREE_UNDER)
        mock_stage.side_effect = DatameshSessionError("bad token")
        parsed = json.loads(server.stage_query(datasource_id="test-ds"))
        assert "bad token" in parsed["error"]
        assert "over_quota" not in parsed
        assert fake.requests == []
