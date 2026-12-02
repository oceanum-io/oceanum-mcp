"""A strict local fake of Oceanum storage, driven through the real storage client."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

import pytest
from oceanum.storage import FileSystem

from oceanum_mcp.servers.storage import server as read_server
from oceanum_mcp.servers.storage_write import server as write_server

FLAT = {"proj/flat/a.nc", "proj/flat/b.nc"}
NESTED = {"proj/dir/a.nc", "proj/dir/sub/deep.nc"}
ROOT = {"top.txt"}


class Storage:
    """A strict fake: '//' is not collapsed, and deleting a folder deletes all below it."""

    def __init__(self) -> None:
        self.files = FLAT | NESTED | ROOT | {"proj/one.nc"}
        self.requests: list[str] = []
        self.list_status: int | None = None  # answer folder listings with this status
        self.before_delete = lambda: None

    def listing(self, folder: str) -> list[dict[str, str]]:
        below = {f[len(folder) :] for f in self.files if f.startswith(folder)}
        dirs = {b.split("/")[0] + "/" for b in below if "/" in b}
        return [{"name": folder + d, "contentType": "folder"} for d in sorted(dirs)] + [
            {"name": folder + f, "contentType": "text/plain"}
            for f in sorted(below)
            if "/" not in f
        ]


@pytest.fixture
def storage():
    state = Storage()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def _answer(
            self, status: int, body: bytes = b"", kind: str = "text/plain"
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _path(self) -> str:
            state.requests.append(f"{self.command} {self.path}")
            return unquote(urlsplit("http://x" + self.path).path)[1:]

        def do_GET(self) -> None:
            path = self._path()
            if path in state.files:
                return self._answer(200, b"data")
            items = state.listing(path) if path == "" or path.endswith("/") else []
            if items and state.list_status:
                return self._answer(state.list_status)
            kind = "application/json"
            self._answer(200 if items else 404, json.dumps(items).encode(), kind)

        def do_HEAD(self) -> None:
            path = self._path()
            folder = path.endswith("/") and bool(state.listing(path))
            found = folder or path in state.files
            self._answer(
                200 if found else 404, kind="folder" if folder else "text/plain"
            )

        def do_DELETE(self) -> None:
            path = self._path()
            state.before_delete()
            below = {
                f for f in state.files if path.endswith("/") and f.startswith(path)
            }
            state.files -= below | {path}
            self._answer(204)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True).start()
    fs = FileSystem(token="fake", service=f"http://127.0.0.1:{httpd.server_port}")
    with (
        patch.object(read_server, "get_storage_filesystem", return_value=fs),
        patch.object(write_server, "get_storage_filesystem", return_value=fs),
    ):
        yield state
    httpd.shutdown()
    httpd.server_close()
