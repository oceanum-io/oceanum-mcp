"""list_files through the real storage client: a mocked one hid that ls takes no recursive."""

from __future__ import annotations

import pytest

from oceanum_mcp.servers.storage.server import list_files


def listed(**kwargs: object) -> list[tuple[str, str]]:
    return [
        (line.split()[0], line.split()[-1])
        for line in list_files(**kwargs).splitlines()
    ]


def test_the_root_by_default(storage):
    assert listed() == [("dir", "proj/"), ("file", "top.txt")]


@pytest.mark.parametrize("path", ["proj/dir", "/proj/dir/"])
def test_one_folder(storage, path):
    assert listed(path=path) == [("dir", "proj/dir/sub/"), ("file", "proj/dir/a.nc")]


def test_recursive_lists_every_level(storage):
    names = {name for _, name in listed(path="/", recursive=True)}
    assert names == storage.files | {
        "proj/",
        "proj/dir/",
        "proj/dir/sub/",
        "proj/flat/",
    }


@pytest.mark.parametrize("recursive", [False, True])
def test_a_missing_folder_is_an_error_not_empty(storage, recursive):
    with pytest.raises(FileNotFoundError):
        list_files(path="nope", recursive=recursive)


def test_recursive_does_not_hide_a_folder_it_may_not_read(storage):
    real = storage.listing

    def listing(folder: str) -> list[dict[str, str]]:
        storage.list_status = 403 if folder == "proj/dir/sub/" else None
        return real(folder)

    storage.listing = listing
    with pytest.raises(Exception, match="403"):
        list_files(path="/", recursive=True)


def test_a_folder_without_a_size_is_listed(storage):
    real = storage.listing
    storage.listing = lambda folder: [{**i, "size": None} for i in real(folder)]
    assert listed()[0] == ("dir", "proj/")
