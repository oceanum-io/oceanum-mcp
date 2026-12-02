"""delete_file(recursive=True) on storage-write (#42), through the real storage client."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

import pytest
from fastmcp.exceptions import ToolError
from oceanum.storage import FileSystem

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
    with patch.object(write_server, "get_storage_filesystem", return_value=fs):
        yield state
    httpd.shutdown()
    httpd.server_close()


def delete(path: str, confirm: str | None = "same") -> str:
    confirm = path if confirm == "same" else confirm
    return write_server.delete_file(path, recursive=True, confirm_path=confirm)


@pytest.mark.parametrize(
    "path", ["proj/flat", "/proj/flat", "proj/flat/", "/proj/flat/"]
)
def test_a_confirmed_flat_folder_goes_and_nothing_else(storage, path):
    before = set(storage.files)
    delete(path)
    assert storage.files == before - FLAT


def test_a_file_goes_and_nothing_else(storage):
    before = set(storage.files)
    delete("proj/one.nc")
    assert storage.files == before - {"proj/one.nc"}


@pytest.mark.parametrize("confirm", [None, "", "proj", "proj/flat/", "proj/FLAT"])
def test_confirm_path_must_equal_path(storage, confirm):
    with pytest.raises(ToolError, match="confirm_path"):
        delete("proj/flat", confirm)
    assert storage.requests == []


@pytest.mark.parametrize("path", ["proj/dir", "proj/dir/", "/proj/dir", "proj"])
def test_a_folder_with_subfolders_is_refused(storage, path):
    before = set(storage.files)
    with pytest.raises(ToolError, match="Nothing was deleted"):
        delete(path)
    assert storage.files == before


@pytest.mark.parametrize(
    "path",
    ["", "/", "//", ".", "..", "proj/dir/..", "proj/./dir", "proj//dir", "proj/dir//"]
    + ["proj/dir/\n", "proj/dir/\t", "proj/dir/\r\n", " proj/dir", "proj/dir/ "]
    + [
        "proj/dir%2F",
        "proj/dir/?file_prefix=s",
        "proj/dir/#",
        "proj\\dir",
        "proj/d\nir",
    ],
)
def test_the_root_and_paths_a_url_would_reinterpret_are_refused(storage, path):
    with pytest.raises(ToolError, match="Nothing was deleted"):
        delete(path)
    assert storage.requests == []


@pytest.mark.parametrize("name", ["proj/flat/a?b", "proj/flat/a%2Fb", "proj/flat/a#b"])
def test_a_listed_name_a_url_would_reinterpret_is_refused(storage, name):
    storage.files.add(name)
    before = set(storage.files)
    with pytest.raises(ToolError, match="Nothing was deleted"):
        delete("proj/flat")
    assert storage.files == before


def test_an_unmarked_subfolder_is_refused(storage):
    """A folder entry without contentType 'folder' reads as a file in the client."""
    real = storage.listing
    storage.listing = lambda folder: [{"name": i["name"]} for i in real(folder)]
    before = set(storage.files)
    with pytest.raises(ToolError, match="Nothing was deleted"):
        delete("proj/dir")
    assert storage.files == before


@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_a_failed_listing_deletes_nothing(storage, status):
    storage.list_status = status
    before = set(storage.files)
    with pytest.raises(Exception):  # noqa: B017 (the client's own error, whichever it is)
        delete("proj/flat")
    assert storage.files == before


def test_a_subfolder_created_during_the_delete_survives(storage):
    late = "proj/flat/new/late.nc"
    storage.before_delete = lambda: storage.files.add(late)
    with pytest.raises(ToolError, match="2 of the 2 files.*not empty"):
        delete("proj/flat")
    assert late in storage.files


def test_a_failure_part_way_says_how_much_went(storage):
    def fail_second() -> None:
        if "proj/flat/a.nc" not in storage.files:
            storage.files.add("proj/flat/b.nc")
            raise ConnectionError

    storage.before_delete = fail_second
    with pytest.raises(ToolError, match="Stopped part-way: 1 of the 2 files"):
        delete("proj/flat")
    assert "proj/flat/b.nc" in storage.files


@pytest.mark.parametrize("path", ["proj/flat", "proj/one.nc"])
def test_the_client_is_never_asked_for_a_recursive_delete(storage, path):
    fs = write_server.get_storage_filesystem()
    with patch.object(fs, "rm", wraps=fs.rm) as rm:
        delete(path)
    assert rm.call_args_list and all(
        c.kwargs == {"recursive": False} for c in rm.call_args_list
    )


def test_names_with_spaces_and_unicode_are_deleted(storage):
    names = {
        "my dir/a b.nc",
        "my dir/mar\u00e9e.nc",
        "my dir/shot\u202f1.png",
        "my dir/a+b&c.nc",
    }
    storage.files |= names
    before = set(storage.files)
    delete("my dir")
    assert storage.files == before - names


def test_an_entry_named_as_the_folder_itself_is_refused(storage):
    real = storage.listing
    storage.listing = lambda folder: [{"name": folder}, *real(folder)]
    before = set(storage.files)
    with pytest.raises(ToolError, match="Nothing was deleted"):
        delete("proj/flat")
    assert storage.files == before


def test_without_recursive_a_folder_with_files_is_not_deleted(storage):
    before = set(storage.files)
    with pytest.raises(OSError, match="not empty"):
        write_server.delete_file("proj/flat/")
    assert storage.files == before


@pytest.mark.parametrize(
    "name", ["proj/one.nc", "proj/flat/sub/x.nc", "proj/flatter/x.nc"]
)
def test_an_entry_outside_the_folder_is_refused(storage, name):
    real = storage.listing
    storage.listing = lambda folder: [
        *real(folder),
        {"name": name, "contentType": "text/plain"},
    ]
    before = set(storage.files)
    with pytest.raises(ToolError, match="Nothing was deleted"):
        delete("proj/flat")
    assert storage.files == before
