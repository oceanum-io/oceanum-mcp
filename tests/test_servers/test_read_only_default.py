"""Read-only by default (oceanum-mcp#42).

Pins three things:
- every storage tool carries the right annotations;
- the default (`combined`) and hosted read surfaces list no destructive
  storage tool, and no tool at all that can write or delete a file;
- writes exist only in the opt-in `storage-write` server, served at its own
  hosted path, and each write/delete is audit-logged.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest
from fastmcp.exceptions import ToolError

from oceanum_mcp.cli import SERVER_REGISTRY
from oceanum_mcp.servers.combined import server as combined_server
from oceanum_mcp.servers.storage import server as storage_server
from oceanum_mcp.servers.storage_write import server as write_server

READ_TOOLS = {"list_files", "file_exists", "read_file", "file_info"}
WRITE_TOOLS = {"write_file", "delete_file"}

# Datamesh's update_metadata predates #42 and is out of its storage scope;
# whether it should leave combined/hosted is an open question on the issue
# (removing a tool from the hosted server needs Dave's sign-off). It is the
# only destructive tool allowed on the default surface until that is decided.
KNOWN_NON_STORAGE_WRITES = {"datamesh_update_metadata"}


async def _tools(mcp):
    return {t.name: t for t in await mcp.list_tools()}


def _is_destructive(tool) -> bool:
    ann = tool.annotations
    # MCP defaults: readOnlyHint false, destructiveHint true. A tool with no
    # annotations is therefore destructive as far as a client can tell.
    if ann is None or not ann.read_only_hint:
        return ann is None or ann.destructive_hint is not False
    return False


class TestStorageAnnotations:
    async def test_read_tools_are_read_only(self):
        tools = await _tools(storage_server.mcp)
        assert set(tools) == READ_TOOLS
        for name in READ_TOOLS:
            assert tools[name].annotations is not None, name
            assert tools[name].annotations.read_only_hint is True, name

    async def test_write_tools_are_destructive_and_idempotent(self):
        tools = await _tools(write_server.mcp)
        assert set(tools) == READ_TOOLS | WRITE_TOOLS
        for name in WRITE_TOOLS:
            ann = tools[name].annotations
            assert ann is not None, name
            assert ann.read_only_hint is False, name
            assert ann.destructive_hint is True, name
            assert ann.idempotent_hint is True, name
        for name in READ_TOOLS:
            assert tools[name].annotations.read_only_hint is True, name


class TestDefaultSurfaceIsReadOnly:
    async def test_storage_server_has_no_write_tools(self):
        tools = await _tools(storage_server.mcp)
        assert not WRITE_TOOLS & set(tools)
        assert not [n for n, t in tools.items() if _is_destructive(t)]

    async def test_combined_mounts_storage_read_tools_only(self):
        tools = await _tools(combined_server.mcp)
        storage = {n for n in tools if n.startswith("storage_")}
        assert storage == {f"storage_{n}" for n in READ_TOOLS}

    async def test_combined_lists_no_destructive_storage_tool(self):
        tools = await _tools(combined_server.mcp)
        destructive = {n for n, t in tools.items() if _is_destructive(t)}
        assert destructive <= KNOWN_NON_STORAGE_WRITES

    def test_write_server_is_registered_separately(self):
        assert SERVER_REGISTRY["storage-write"] == (
            "oceanum_mcp.servers.storage_write.server"
        )
        # The default and storage servers must not be the write server.
        assert SERVER_REGISTRY["combined"] != SERVER_REGISTRY["storage-write"]
        assert SERVER_REGISTRY["storage"] != SERVER_REGISTRY["storage-write"]


@pytest.fixture
def restore_transport():
    yield
    from oceanum_mcp.common.config import set_transport

    set_transport("stdio")


class TestHostedPaths:
    @pytest.mark.parametrize("server", ["combined", "storage"])
    async def test_hosted_read_paths_list_no_storage_writes(
        self, server, restore_transport, monkeypatch
    ):
        import importlib

        from oceanum_mcp.app import create_http_app

        monkeypatch.setenv("OCEANUM_MCP_AUTH", "none")
        app = create_http_app(server)
        assert f"/{server}" in [r.path for r in app.routes]
        mcp = importlib.import_module(SERVER_REGISTRY[server]).mcp
        names = set(await _tools(mcp))
        assert not {n for n in names if n.split("_", 1)[-1] in WRITE_TOOLS}

    async def test_write_server_has_its_own_hosted_path(
        self, restore_transport, monkeypatch
    ):
        from oceanum_mcp.app import create_http_app

        monkeypatch.setenv("OCEANUM_MCP_AUTH", "none")
        app = create_http_app("storage-write")
        paths = [r.path for r in app.routes]
        assert "/storage-write" in paths
        assert "/storage" not in paths


def _open_fs():
    fs = MagicMock()
    handle = MagicMock()
    handle.__enter__ = MagicMock(return_value=handle)
    handle.__exit__ = MagicMock(return_value=False)
    fs.open.return_value = handle
    return fs


class TestAuditLog:
    def test_write_is_logged_with_caller_path_and_request_id(self, caplog):
        caplog.set_level(logging.INFO, logger="oceanum_mcp.audit")
        with patch.object(write_server, "get_storage_filesystem", return_value=_open_fs()):
            write_server.write_file("/proj/a.txt", "hi")
        records = [r.audit for r in caplog.records if hasattr(r, "audit")]
        assert [r["outcome"] for r in records] == ["requested", "ok"]
        for r in records:
            assert r["action"] == "write"
            assert r["path"] == "/proj/a.txt"
            assert r["caller"] == "local"  # stdio: the user's own token
            assert "request_id" in r

    def test_delete_is_logged_and_failure_recorded(self, caplog):
        caplog.set_level(logging.INFO, logger="oceanum_mcp.audit")
        fs = MagicMock()
        fs.rm.side_effect = FileNotFoundError("/proj/gone")
        with patch.object(write_server, "get_storage_filesystem", return_value=fs):
            with pytest.raises(FileNotFoundError):
                write_server.delete_file("/proj/gone")
        records = [r.audit for r in caplog.records if hasattr(r, "audit")]
        assert [r["outcome"] for r in records] == ["requested", "failed"]
        assert records[-1]["error"] == "FileNotFoundError"
        assert all(r["action"] == "delete" for r in records)

    def test_refused_recursive_delete_is_logged(self, caplog):
        caplog.set_level(logging.INFO, logger="oceanum_mcp.audit")
        with patch.object(write_server, "get_storage_filesystem", return_value=MagicMock()):
            with pytest.raises(ToolError):
                write_server.delete_file("/proj/dir", recursive=True)
        records = [r.audit for r in caplog.records if hasattr(r, "audit")]
        assert [r["outcome"] for r in records] == ["requested", "failed"]
        assert records[-1]["error"] == "ToolError"

    def test_caller_is_the_verified_subject_on_network_requests(self):
        from oceanum_mcp.common import audit as audit_mod

        token = MagicMock(subject="alice", client_id="alice-client")
        with patch(
            "fastmcp.server.dependencies.get_access_token", return_value=token
        ):
            assert audit_mod.caller_identity() == "alice"

    def test_credential_never_logged(self, caplog):
        from oceanum_mcp.common import audit as audit_mod

        caplog.set_level(logging.INFO, logger="oceanum_mcp.audit")
        token = MagicMock(subject=None, client_id="bob", token="SECRET-TOKEN")
        token.claims = {"datamesh_credential": "SECRET-TOKEN"}
        with patch(
            "fastmcp.server.dependencies.get_access_token", return_value=token
        ):
            audit_mod.audit("write", "/p", "ok")
        assert "SECRET-TOKEN" not in caplog.text
        assert caplog.records[-1].audit["caller"] == "bob"
