"""get_usage and the over-quota tool results in the Datamesh tools (#60),
against a mocked egress usage service."""

from __future__ import annotations

import json
import time
from unittest.mock import MagicMock, patch

import httpx2

import pytest

from oceanum.datamesh.exceptions import (
    DatameshConnectError,
    DatameshQueryError,
    DatameshSessionError,
)
from oceanum.datamesh.query import Container

from oceanum_mcp.common import usage
from oceanum_mcp.common.config import DEFAULT_UPGRADE_URL, set_transport
from oceanum_mcp.servers.datamesh import server
from tests.conftest import make_stage
from tests.test_servers.test_datamesh import _small_dataset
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

    def test_hosted_export(self, mock_conn, service, monkeypatch) -> None:
        monkeypatch.delenv("DATAMESH_TOKEN")
        fake = service(body=FREE_OVER)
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
        # Resolved in the tool call, not in the bounded lookup's thread.
        assert fake.requests[0].headers["Authorization"] == JWT_CREDENTIAL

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

    def test_hosted_datamesh_token(self, mock_conn, mock_stage, service, monkeypatch):
        monkeypatch.delenv("DATAMESH_TOKEN")
        fake = service(body=FREE_OVER)
        mock_stage.side_effect = OVER_QUOTA
        set_transport("http")
        try:
            with hosted("hosted-token"):
                parsed = json.loads(server.stage_query(datasource_id="test-ds"))
        finally:
            set_transport("stdio")
        assert parsed["egress_used_gb"] == 10.4
        assert fake.requests[0].headers["X-DATAMESH-TOKEN"] == "hosted-token"

    def test_no_credential_no_lookup(
        self, mock_conn, mock_stage, service, monkeypatch
    ) -> None:
        for name in ("DATAMESH_TOKEN", "DATAMESH_TOKEN_FILE", "DATAMESH_TOKEN_KEYRING"):
            monkeypatch.delenv(name, raising=False)
        fake = service(body=FREE_OVER)
        mock_stage.side_effect = OVER_QUOTA
        parsed = json.loads(server.stage_query(datasource_id="test-ds"))
        assert parsed["over_quota"] is True
        assert "egress_used_gb" not in parsed
        assert fake.requests == []

    def test_lookup_is_bounded(self, mock_conn, mock_stage, service) -> None:
        def slow(request: httpx2.Request) -> httpx2.Response:
            time.sleep(0.5)
            return httpx2.Response(200, json=FREE_OVER)

        service(handler=slow)
        mock_stage.side_effect = OVER_QUOTA
        started = time.monotonic()
        with patch.object(server, "SUGGEST_TIMEOUT", 0.05):
            parsed = json.loads(server.stage_query(datasource_id="test-ds"))
        assert time.monotonic() - started < 0.4
        assert parsed["over_quota"] is True
        assert "egress_used_gb" not in parsed


class TestOverQuotaAfterStaging:
    """Local export: the gateway can refuse after staging, while the data is
    read (its session check runs on every request)."""

    def test_flatten(self, mock_conn, mock_stage, service, tmp_path) -> None:
        service(body=FREE_OVER)
        mock_stage.return_value = make_stage(Container.Dataset, size=100)
        lazy = MagicMock()
        lazy.sizes = {"time": 3}
        lazy.dims = {"time": 3}
        lazy.data_vars = {"hs": None}
        lazy.coords = {"time": None}
        lazy.to_dataframe.side_effect = DatameshConnectError(
            "User is over egress quota"
        )
        mock_conn.query.return_value = lazy
        dest = tmp_path / "out.parquet"
        parsed = json.loads(
            server.export_query(
                datasource_id="test-ds", path=str(dest), format="parquet"
            )
        )
        assert parsed["over_quota"] is True
        assert parsed["egress_used_gb"] == 10.4
        assert parsed["query"]["datasource"] == "test-ds"
        assert not dest.exists()

    def test_write(self, mock_conn, mock_stage, service, tmp_path) -> None:
        service(body=FREE_OVER)
        mock_stage.return_value = make_stage(Container.Dataset, size=100)
        mock_conn.query.return_value = _small_dataset()
        dest = tmp_path / "out.nc"
        with patch.object(server, "_write_netcdf", side_effect=OVER_QUOTA):
            parsed = json.loads(
                server.export_query(datasource_id="test-ds", path=str(dest))
            )
        assert parsed["over_quota"] is True
        assert parsed["egress_quota_gb"] == 10.0
        assert parsed["query"]["datasource"] == "test-ds"
        assert "Export failed" not in parsed["error"]
        assert not dest.exists()

    def test_other_write_errors_unchanged(
        self, mock_conn, mock_stage, service, tmp_path
    ) -> None:
        fake = service(body=FREE_OVER)
        mock_stage.return_value = make_stage(Container.Dataset, size=100)
        mock_conn.query.return_value = _small_dataset()
        dest = tmp_path / "out.nc"
        with patch.object(server, "_write_netcdf", side_effect=OSError("disk full")):
            parsed = json.loads(
                server.export_query(datasource_id="test-ds", path=str(dest))
            )
        assert "Export failed while writing" in parsed["error"]
        assert "over_quota" not in parsed
        assert fake.requests == []


def test_get_usage_unexpected_error(service, monkeypatch) -> None:
    monkeypatch.setattr(usage, "datamesh_service", lambda: "https://bad\x00host")
    service(body=FREE_UNDER)
    parsed = json.loads(server.get_usage())
    assert parsed == {"error": "The egress usage lookup failed (InvalidURL)."}
