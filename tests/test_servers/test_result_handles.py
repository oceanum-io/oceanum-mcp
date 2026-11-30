"""Result handles with provenance (#45).

Pins the end-to-end path: stage -> a result_id -> describe_result gives the
query as an `oceanql` source (what sandbox code and an EIDOS view load, with
no second query to write) and a PROV-shaped provenance record -> query_data
and export_query replay exactly the staged query from the handle. Plus the
refusals: another caller's, expired, malformed, mixed with query parameters,
or for another datasource.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from fastmcp.exceptions import ToolError

from oceanum.datamesh.query import Query

import oceanum_mcp.servers.datamesh.server as server
from oceanum_mcp.common import result_handles
from tests.test_servers.test_datamesh import _mock_datasource, _small_dataset

DS = "oceanum_wave_gfs_nz_grid"
POINT = {
    "type": "Feature",
    "geometry": {"type": "Point", "coordinates": [174.0, -40.0]},
    "properties": {},
}


@pytest.fixture(autouse=True)
def _token(monkeypatch):
    monkeypatch.setenv("DATAMESH_TOKEN", "tok-alice")


def _stage_handle(**extra) -> tuple[dict, str]:
    parsed = json.loads(
        server.stage_query(
            datasource_id=DS,
            variables=["hs"],
            time_start="2026-11-30",
            time_end="2026-12-02",
            geofilter_feature=POINT,
            geofilter_interp="nearest",
            **extra,
        )
    )
    return parsed, parsed["result_id"]


class TestMinting:
    def test_stage_returns_a_result_id(self, mock_conn, mock_stage):
        parsed, result_id = _stage_handle()
        assert result_id.startswith("rh1.")
        assert parsed["result_expires_at"]

    def test_no_handle_for_no_data(self, mock_conn, mock_stage):
        mock_stage.return_value = None
        parsed = json.loads(server.stage_query(datasource_id=DS))
        assert "result_id" not in parsed


class TestEndToEnd:
    def test_stage_describe_load_and_cite(self, mock_conn, mock_stage):
        staged, result_id = _stage_handle()
        mock_conn.get_datasource.return_value = _mock_datasource(
            id=DS,
            variables={"hs": {"attrs": {"units": "m", "long_name": "significant wave height"}}},
        )

        described = json.loads(server.describe_result(result_id))

        # The handle's query is the staged query, exactly.
        assert described["oceanql"] == staged["query"]
        # Sandbox code loads it with no query of its own to write ...
        assert Query(**described["oceanql"]).datasource == DS
        # ... and an EIDOS view uses the same dict as its oceanql source.
        eidos_source = {"type": "oceanql", "query": described["oceanql"]}
        assert eidos_source["query"]["variables"] == ["hs"]
        assert described["variables"]["hs"]["units"] == "m"
        prov = described["provenance"]
        assert prov["activity"]["query"] == staged["query"]
        assert prov["datasource"]["datasource_id"] == DS
        assert prov["activity"]["tool"]["name"] == "oceanum-mcp"
        assert prov["agent"]["caller_digest"]  # a digest, never the token
        assert "tok-alice" not in json.dumps(described)

    def test_query_data_replays_the_staged_query(self, mock_conn, mock_stage):
        staged, result_id = _stage_handle()
        mock_conn.query.return_value = _small_dataset()

        parsed = json.loads(server.query_data(datasource_id=DS, result_id=result_id))

        sent = mock_conn.query.call_args.args[0]
        assert server._query_echo(sent) == staged["query"]
        assert parsed["result_id"] == result_id

    def test_hosted_export_from_a_handle_returns_a_gateway_url(self, mock_conn, mock_stage):
        from oceanum_mcp.common.config import set_transport

        _, result_id = _stage_handle()
        stage = {
            "container": "dataset",
            "size": 99,
            "formats": ["nc"],
            "url": "https://datamesh.oceanum.io/oceanql/abc$?dl=xyz",
        }
        set_transport("http")
        try:
            with patch.object(server, "_download_stage", return_value=stage) as dl:
                parsed = json.loads(server.export_query(datasource_id=DS, result_id=result_id))
        finally:
            set_transport("stdio")
        assert parsed["download_url"].startswith("https://datamesh.oceanum.io/oceanql/")
        assert dl.call_args.args[1].variables == ["hs"]


class TestRefusals:
    def test_another_callers_handle(self, mock_conn, mock_stage, monkeypatch):
        _, result_id = _stage_handle()
        monkeypatch.setenv("DATAMESH_TOKEN", "tok-bob")
        with pytest.raises(ToolError, match="another caller"):
            server.describe_result(result_id)

    def test_expired(self, mock_conn, mock_stage):
        _, result_id = _stage_handle()
        later = datetime.now(timezone.utc) + result_handles.TTL + timedelta(minutes=1)
        with patch.object(result_handles, "datetime") as clock:
            clock.now.return_value = later
            clock.fromisoformat = datetime.fromisoformat
            with pytest.raises(ToolError, match="expired"):
                server.describe_result(result_id)

    @pytest.mark.parametrize("bad", ["", "nope", "rh1.!!!", "rh1." + "A" * 9000])
    def test_malformed(self, mock_conn, bad):
        with pytest.raises(ToolError):
            server.describe_result(bad)

    def test_result_id_with_query_parameters(self, mock_conn, mock_stage):
        _, result_id = _stage_handle()
        with pytest.raises(ToolError, match="not both"):
            server.query_data(datasource_id=DS, result_id=result_id, variables=["tps"])

    def test_result_id_for_another_datasource(self, mock_conn, mock_stage):
        _, result_id = _stage_handle()
        with pytest.raises(ToolError, match="is for datasource"):
            server.query_data(datasource_id="other_ds", result_id=result_id)


async def test_result_id_is_in_the_tool_schemas():
    from fastmcp import Client

    async with Client(server.mcp) as client:
        tools = {t.name: t for t in await client.list_tools()}
    for name in ("query_data", "export_query"):
        schema = tools[name].input_schema
        assert "result_id" in schema["properties"], name
        assert "result_id" not in schema.get("required", [])
        assert schema["properties"]["result_id"].get("description")
    assert tools["describe_result"].annotations.read_only_hint is True
