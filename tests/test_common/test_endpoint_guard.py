"""The Datamesh request guard (oceanum-mcp#62): no tool calls the group,
route or audit endpoints, and a missing token scope is named in the result."""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests
from fastmcp import Client
from oceanum.datamesh import Connector
from oceanum.datamesh.exceptions import DatameshConnectError

import oceanum_mcp
from oceanum_mcp.common.client import (
    BlockedEndpointError,
    TokenScopeMissingError,
    _datamesh_cache,
    _GuardedHTTPSession,
    get_datamesh_connector,
    guard_datamesh_connector,
)
from oceanum_mcp.servers.datamesh import server

SERVICE = "https://datamesh.test"


def _response(
    status: int, body: object = None, text: str | None = None
) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status
    if body is not None:
        resp._content = json.dumps(body).encode()
        resp.headers["Content-Type"] = "application/json"
    else:
        resp._content = (text or "").encode()
    return resp


def _scope_403(scope: str | None = "metadata:read") -> requests.Response:
    body: dict[str, object] = {
        "detail": "Token lacks a required scope",
        "code": "token_scope_missing",
    }
    if scope is not None:
        body["scope"] = scope
    return _response(403, body)


@pytest.fixture
def connector() -> Iterator[tuple[Connector, MagicMock]]:
    """A real SDK Connector built by get_datamesh_connector (stdio token),
    with its HTTP transport mocked: (connector, inner session)."""
    _datamesh_cache.clear()
    with (
        patch.object(Connector, "_check_info"),
        patch("fastmcp.server.dependencies.get_access_token", return_value=None),
        patch.dict(
            "os.environ", {"DATAMESH_TOKEN": "tok", "DATAMESH_SERVICE": SERVICE}
        ),
    ):
        conn = get_datamesh_connector()
        inner = MagicMock()
        conn.http_session._inner = inner
        yield conn, inner
    _datamesh_cache.clear()


# --- blocked endpoints -------------------------------------------------------


BLOCKED_URLS = [
    f"{SERVICE}/group/",
    f"{SERVICE}/group",
    f"{SERVICE}/groups/abc/members",
    f"{SERVICE}/route/",
    f"{SERVICE}/routes/x?y=1",
    f"{SERVICE}/audit/",
    f"{SERVICE}/AUDIT/log",
    f"{SERVICE}/audits",
    f"{SERVICE}/datasource/../group/",
    f"{SERVICE}/%67roup/",
    f"{SERVICE}//route/",
]


@pytest.mark.parametrize("url", BLOCKED_URLS)
@pytest.mark.parametrize("method", ["GET", "POST", "PATCH", "DELETE"])
def test_blocked_endpoint_raises_before_sending(url: str, method: str) -> None:
    inner = MagicMock()
    with pytest.raises(BlockedEndpointError, match="never calls"):
        _GuardedHTTPSession(inner).request(method, url)
    inner.request.assert_not_called()


@pytest.mark.parametrize(
    "url",
    [
        f"{SERVICE}/datasource/",
        f"{SERVICE}/datasource/group_route_audit_ds",
        f"{SERVICE}/datasource/audit",
        f"{SERVICE}/oceanql/stage/",
        f"{SERVICE}/oceanql/download/",
        f"{SERVICE}/session/",
        f"{SERVICE}/data/ds",
        f"{SERVICE}/info/oceanum_python/1.0",
        f"{SERVICE}/groupings",
    ],
)
def test_other_endpoints_pass_through(url: str) -> None:
    inner = MagicMock()
    inner.request.return_value = _response(200, {})
    _GuardedHTTPSession(inner).request("GET", url, timeout=5)
    inner.request.assert_called_once_with("GET", url, timeout=5)


def test_connectors_from_the_shared_client_are_guarded(connector) -> None:
    """Every tool gets its Connector from get_datamesh_connector, so every
    SDK request (which goes through retried_request -> http_session) is
    checked; a blocked one is never sent and not retried."""
    conn, inner = connector
    assert isinstance(conn.http_session, _GuardedHTTPSession)
    for path in ("group/", "route/", "audit/"):
        with pytest.raises(BlockedEndpointError):
            conn._retried_request(f"{conn._gateway}/{path}")
    inner.request.assert_not_called()


def test_guard_survives_the_stage_timeout_wrapper(connector) -> None:
    conn, inner = connector
    with (
        server._gateway_timeout(conn, "staging"),
        pytest.raises(BlockedEndpointError),
    ):
        conn._retried_request(f"{conn._gateway}/audit/", timeout=(1, 9999))
    inner.request.assert_not_called()


def test_guard_installed_once() -> None:
    conn = MagicMock()
    guard_datamesh_connector(conn)
    guarded = conn.http_session
    guard_datamesh_connector(conn)
    assert conn.http_session is guarded


# Matches a URL path segment group(s), route(s) or audit(s) in a string
# literal, e.g. "/group/", f"{gw}/audit", "/routes?x=1".
_BLOCKED_PATH_RE = re.compile(r"/(?:group|route|audit)s?(?:/|$|\?)", re.IGNORECASE)


def _string_literals(tree: ast.AST) -> Iterator[tuple[int, str]]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.lineno, node.value
        elif isinstance(node, ast.JoinedStr):
            # f"{gw}/group/": the literal parts, placeholders dropped.
            text = "".join(
                v.value
                for v in node.values
                if isinstance(v, ast.Constant) and isinstance(v.value, str)
            )
            yield node.lineno, text


def test_no_source_names_a_blocked_endpoint() -> None:
    """A new tool that builds a group, route or audit URL fails here, before
    the runtime guard would refuse it."""
    root = Path(oceanum_mcp.__file__).parent
    hits = [
        f"{path.relative_to(root)}:{line}: {text!r}"
        for path in sorted(root.rglob("*.py"))
        for line, text in _string_literals(ast.parse(path.read_text()))
        if _BLOCKED_PATH_RE.search(text)
    ]
    assert hits == []


def test_source_scan_detects_a_blocked_endpoint() -> None:
    tree = ast.parse('url = f"{conn._gateway}/group/"\nother = "/audit"\n')
    assert [t for _, t in _string_literals(tree) if _BLOCKED_PATH_RE.search(t)]


# --- missing token scope -----------------------------------------------------


def test_scope_403_raises_named_scope_through_the_sdk(connector) -> None:
    conn, inner = connector
    inner.request.return_value = _scope_403("metadata:read")
    with pytest.raises(TokenScopeMissingError) as info:
        conn.get_datasource("some-ds")
    assert info.value.scope == "metadata:read"
    assert isinstance(info.value, DatameshConnectError)
    assert "`metadata:read`" in str(info.value)
    assert "tokens page" in str(info.value)
    assert inner.request.call_count == 1  # not retried


def test_scope_403_on_staging_is_not_masked_by_the_sdk(connector) -> None:
    """The SDK's _stage_request turns a 4xx into "Datamesh server error: <raw
    body>"; the guard raises first."""
    conn, inner = connector
    inner.request.return_value = _scope_403("data:read")
    with pytest.raises(TokenScopeMissingError, match="`data:read`"):
        conn._stage_request(server.Query(datasource="test-ds"), MagicMock(header={}))


def test_scope_403_without_scope_name() -> None:
    inner = MagicMock()
    inner.request.return_value = _scope_403(scope=None)
    with pytest.raises(TokenScopeMissingError) as info:
        _GuardedHTTPSession(inner).request("GET", f"{SERVICE}/datasource/x")
    assert info.value.scope is None
    assert "lacks a scope" in str(info.value)


@pytest.mark.parametrize(
    "resp",
    [
        _response(
            403, {"detail": "You do not have permission to access this datasource"}
        ),
        _response(403, text="Forbidden"),
        _response(403, ["token_scope_missing"]),
        _response(401, {"code": "token_scope_missing", "scope": "data:read"}),
    ],
)
def test_other_errors_pass_through(resp: requests.Response) -> None:
    inner = MagicMock()
    inner.request.return_value = resp
    assert _GuardedHTTPSession(inner).request("GET", f"{SERVICE}/datasource/x") is resp


def test_get_datasource_info_names_missing_scope(mock_conn) -> None:
    mock_conn.get_datasource.side_effect = TokenScopeMissingError("metadata:read")
    out = json.loads(server.get_datasource_info(datasource_id="test-ds"))
    assert "`metadata:read`" in out["error"]
    assert "suggestions" not in out
    mock_conn.get_catalog.assert_not_called()


def test_stage_query_names_missing_scope(mock_conn, mock_stage) -> None:
    mock_conn.get_datasource.side_effect = TokenScopeMissingError("metadata:read")
    mock_stage.side_effect = TokenScopeMissingError("data:read")
    out = json.loads(server.stage_query(datasource_id="test-ds"))
    assert "`data:read`" in out["error"]
    assert out["query"]["datasource"] == "test-ds"


async def test_uncaught_scope_error_reaches_the_agent(mock_conn) -> None:
    """search_catalog lets Datamesh errors propagate: FastMCP still returns
    the message as the tool's error result."""
    mock_conn.get_catalog.side_effect = TokenScopeMissingError("datamesh:search")
    async with Client(server.mcp) as client:
        result = await client.call_tool(
            "search_catalog", {"search": "wave"}, raise_on_error=False
        )
    assert result.is_error
    assert "`datamesh:search`" in result.content[0].text
