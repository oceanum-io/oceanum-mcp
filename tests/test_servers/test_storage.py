"""Tests for the Storage MCP server."""

from unittest.mock import patch, MagicMock

import pytest
from fastmcp.exceptions import ToolError


def _mock_filesystem():
    """Create a mock FileSystem object."""
    fs = MagicMock()
    return fs


class TestListFiles:
    def test_returns_file_listing(self):
        mock_fs = _mock_filesystem()
        mock_fs.ls.return_value = [
            {"name": "/data/file1.nc", "type": "file", "size": 1024},
            {"name": "/data/subdir", "type": "directory", "size": 0},
        ]

        with patch(
            "oceanum_mcp.servers.storage.server.get_storage_filesystem",
            return_value=mock_fs,
        ):
            from oceanum_mcp.servers.storage.server import list_files

            result = list_files(path="/data")
            assert "file1.nc" in result
            assert "subdir" in result
            assert "file" in result
            assert "dir" in result

    def test_empty_directory(self):
        mock_fs = _mock_filesystem()
        mock_fs.ls.return_value = []

        with patch(
            "oceanum_mcp.servers.storage.server.get_storage_filesystem",
            return_value=mock_fs,
        ):
            from oceanum_mcp.servers.storage.server import list_files

            result = list_files(path="/empty")
            assert "Empty directory" in result


class TestFileExists:
    def test_exists(self):
        mock_fs = _mock_filesystem()
        mock_fs.exists.return_value = True

        with patch(
            "oceanum_mcp.servers.storage.server.get_storage_filesystem",
            return_value=mock_fs,
        ):
            from oceanum_mcp.servers.storage.server import file_exists

            result = file_exists("/data/file.nc")
            assert "EXISTS" in result

    def test_not_found(self):
        mock_fs = _mock_filesystem()
        mock_fs.exists.return_value = False

        with patch(
            "oceanum_mcp.servers.storage.server.get_storage_filesystem",
            return_value=mock_fs,
        ):
            from oceanum_mcp.servers.storage.server import file_exists

            result = file_exists("/data/missing.nc")
            assert "NOT FOUND" in result


class TestReadFile:
    def test_reads_small_file(self):
        mock_fs = _mock_filesystem()
        mock_fs.info.return_value = {"size": 100}
        mock_file = MagicMock()
        mock_file.__enter__ = MagicMock(return_value=mock_file)
        mock_file.__exit__ = MagicMock(return_value=False)
        mock_file.read.return_value = "file content here"
        mock_fs.open.return_value = mock_file

        with patch(
            "oceanum_mcp.servers.storage.server.get_storage_filesystem",
            return_value=mock_fs,
        ):
            from oceanum_mcp.servers.storage.server import read_file

            result = read_file("/data/small.txt")
            assert result == "file content here"

    def test_rejects_large_file(self):
        mock_fs = _mock_filesystem()
        mock_fs.info.return_value = {"size": 2_000_000}

        with patch(
            "oceanum_mcp.servers.storage.server.get_storage_filesystem",
            return_value=mock_fs,
        ):
            from oceanum_mcp.servers.storage.server import read_file

            result = read_file("/data/large.bin")
            assert "too large" in result


class TestFileInfo:
    def test_returns_info(self):
        mock_fs = _mock_filesystem()
        mock_fs.info.return_value = {
            "name": "/data/file.nc",
            "type": "file",
            "size": 4096,
        }

        with patch(
            "oceanum_mcp.servers.storage.server.get_storage_filesystem",
            return_value=mock_fs,
        ):
            from oceanum_mcp.servers.storage.server import file_info

            result = file_info("/data/file.nc")
            assert "/data/file.nc" in result
            assert "file" in result
            assert "4096" in result


class TestWriteFile:
    def test_writes_content(self):
        mock_fs = _mock_filesystem()
        mock_file = MagicMock()
        mock_file.__enter__ = MagicMock(return_value=mock_file)
        mock_file.__exit__ = MagicMock(return_value=False)
        mock_fs.open.return_value = mock_file

        with patch(
            "oceanum_mcp.servers.storage_write.server.get_storage_filesystem",
            return_value=mock_fs,
        ):
            from oceanum_mcp.servers.storage_write.server import write_file

            result = write_file("/data/output.txt", "hello world")
            assert "Written" in result
            assert "11 bytes" in result
            mock_file.write.assert_called_once_with("hello world")


class TestDeleteFile:
    def test_deletes_file(self):
        mock_fs = _mock_filesystem()

        with patch(
            "oceanum_mcp.servers.storage_write.server.get_storage_filesystem",
            return_value=mock_fs,
        ):
            from oceanum_mcp.servers.storage_write.server import delete_file

            result = delete_file("/data/old.nc")
            assert "Deleted" in result
            mock_fs.rm.assert_called_once_with("/data/old.nc", recursive=False)

    @staticmethod
    def _delete(mock_fs, *args, **kwargs):
        with patch(
            "oceanum_mcp.servers.storage_write.server.get_storage_filesystem",
            return_value=mock_fs,
        ):
            from oceanum_mcp.servers.storage_write.server import delete_file

            return delete_file(*args, **kwargs)

    def test_recursive_deletes_a_flat_folder_once_confirmed(self):
        mock_fs = _mock_filesystem()
        mock_fs.ls.return_value = [{"name": "/data/dir/a.nc", "type": "file"}]
        self._delete(mock_fs, "/data/dir", recursive=True, confirm_path="/data/dir")
        mock_fs.ls.assert_called_once_with("/data/dir/", detail=True)
        mock_fs.rm.assert_called_once_with("/data/dir", recursive=True)

    @pytest.mark.parametrize("confirm", [None, "", "/data", "/data/dir/", "/data/DIR"])
    def test_recursive_needs_confirm_path_equal_to_path(self, confirm):
        mock_fs = _mock_filesystem()
        with pytest.raises(ToolError, match="confirm_path"):
            self._delete(mock_fs, "/data/dir", recursive=True, confirm_path=confirm)
        mock_fs.rm.assert_not_called()

    def test_recursive_refuses_a_folder_with_subfolders(self):
        mock_fs = _mock_filesystem()
        mock_fs.ls.return_value = [
            {"name": "/data/dir/a.nc", "type": "file"},
            {"name": "/data/dir/sub", "type": "directory"},
        ]
        with pytest.raises(ToolError, match="/data/dir/sub"):
            self._delete(mock_fs, "/data/dir", recursive=True, confirm_path="/data/dir")
        mock_fs.rm.assert_not_called()

    def test_recursive_on_an_empty_folder_or_file_goes_ahead(self):
        # Storage answers 404 when it lists an empty folder, or a file as a folder.
        mock_fs = _mock_filesystem()
        mock_fs.ls.side_effect = FileNotFoundError("/data/dir/")
        self._delete(mock_fs, "/data/dir", recursive=True, confirm_path="/data/dir")
        mock_fs.rm.assert_called_once_with("/data/dir", recursive=True)

    def test_recursive_deletes_nothing_when_the_folder_cannot_be_listed(self):
        mock_fs = _mock_filesystem()
        mock_fs.ls.side_effect = PermissionError("quota")
        with pytest.raises(PermissionError):
            self._delete(mock_fs, "/data/dir", recursive=True, confirm_path="/data/dir")
        mock_fs.rm.assert_not_called()


class TestReadOnlyMode:
    async def test_read_only_disables_write_tools(self, monkeypatch):
        import importlib

        import oceanum_mcp.servers.storage_write.server as write_server

        monkeypatch.setenv("OCEANUM_MCP_READ_ONLY", "1")
        try:
            reloaded = importlib.reload(write_server)
            tools = {t.name for t in await reloaded.mcp.list_tools()}
            assert "write_file" not in tools
            assert "delete_file" not in tools
            assert "read_file" in tools
        finally:
            monkeypatch.delenv("OCEANUM_MCP_READ_ONLY")
            importlib.reload(write_server)
