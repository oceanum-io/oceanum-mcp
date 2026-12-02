"""Oceanum Storage MCP server with writes (opt-in).

The read-only ``storage`` tools plus ``write_file`` and ``delete_file``. This
server is never mounted by ``combined`` and never served at the hosted
``/storage`` path: a client gets these tools only by adding the
``storage-write`` server (hosted at ``/storage-write``) on purpose
(oceanum-mcp#42).

Risks a deployer accepts by serving it: any agent connected to it can
overwrite or delete files in the caller's Oceanum storage, with the caller's
own permissions. Calls always run as the asking user's token (never a shared
service credential) and every write/delete is audit-logged with the caller,
path and MCP request ID. ``OCEANUM_MCP_READ_ONLY`` still disables the write
tools here.
"""

from __future__ import annotations

from typing import Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from oceanum_mcp import __version__
from oceanum_mcp.common.audit import audit
from oceanum_mcp.common.client import get_storage_filesystem
from oceanum_mcp.common.config import is_read_only
from oceanum_mcp.servers.storage.server import (  # noqa: F401  (re-exported)
    file_exists,
    file_info,
    list_files,
    read_file,
)
from oceanum_mcp.servers.storage.server import mcp as storage_read

# Repeating a write with the same content, or a delete of the same path,
# leaves storage in the same state: idempotent, but destructive.
WRITE_TOOL = {
    "readOnlyHint": False,
    "destructiveHint": True,
    "idempotentHint": True,
    "openWorldHint": True,
}

WRITE_TOOL_NAMES = frozenset({"write_file", "delete_file"})

mcp = FastMCP(
    "Oceanum Storage (write)",
    version=__version__,
    instructions=(
        "Read and write access to the Oceanum cloud storage platform. "
        "Use list_files to browse, read_file for content, write_file to "
        "create or overwrite a file and delete_file to remove one. "
        "write_file and delete_file change the user's files: confirm the "
        "exact path with the user before calling them."
    ),
)

# The read tools, unprefixed, so this server is a superset of `storage`.
mcp.mount(storage_read)


@mcp.tool(annotations=WRITE_TOOL)
def write_file(path: str, content: str) -> str:
    """Write text content to a file in Oceanum storage.

    Creates the file if it doesn't exist, overwrites if it does.
    Destructive: confirm the exact path with the user first.

    Args:
        path: Destination path in Oceanum storage.
        content: Text content to write.

    Returns:
        Confirmation with bytes written.
    """
    audit("write", path, "requested", bytes=len(content))
    fs = get_storage_filesystem()
    try:
        with fs.open(path, "w") as f:
            f.write(content)
    except Exception as exc:
        audit("write", path, "failed", error=type(exc).__name__)
        raise
    audit("write", path, "ok", bytes=len(content))
    return f"Written {len(content)} bytes to {path}"


def _check_recursive_delete(fs: Any, path: str, confirm_path: str | None) -> None:
    """Refuse a recursive delete that is not confirmed or goes deeper than one folder.

    Fails closed: an error listing the folder propagates, and nothing is deleted.
    """
    if confirm_path != path:
        raise ToolError(
            "Nothing was deleted. A recursive delete needs confirm_path to equal "
            f"path ({path!r}). Confirm the exact path with the user first."
        )
    try:
        # Storage lists a folder only with its trailing slash, and answers 404 for
        # an empty folder or a file.
        contents = fs.ls(path.rstrip("/") + "/", detail=True)
    except FileNotFoundError:
        return
    subfolders = [item["name"] for item in contents if item["type"] == "directory"]
    if subfolders:
        raise ToolError(
            f"Nothing was deleted. {path!r} has subfolders ({', '.join(subfolders[:5])}"
            f"{', ...' if len(subfolders) > 5 else ''}): delete each of them first."
        )


@mcp.tool(annotations=WRITE_TOOL)
def delete_file(path: str, recursive: bool = False, confirm_path: str | None = None) -> str:
    """Delete a file or directory from Oceanum storage.

    Destructive and not reversible: confirm the exact path with the user
    first.

    Args:
        path: Path to delete.
        recursive: For a directory, delete the files in it too. Needs
            confirm_path, and is refused if the directory has subdirectories.
        confirm_path: Required with recursive: the same value as path, once the
            user has confirmed it.

    Returns:
        Confirmation message.
    """
    audit("delete", path, "requested", recursive=recursive)
    fs = get_storage_filesystem()
    try:
        if recursive:
            _check_recursive_delete(fs, path, confirm_path)
        fs.rm(path, recursive=recursive)
    except Exception as exc:
        audit("delete", path, "failed", recursive=recursive, error=type(exc).__name__)
        raise
    audit("delete", path, "ok", recursive=recursive)
    return f"Deleted: {path}"


if is_read_only():
    # OCEANUM_MCP_READ_ONLY disables every write tool across servers.
    mcp.disable(names=set(WRITE_TOOL_NAMES))
