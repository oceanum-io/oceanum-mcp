"""Oceanum Storage MCP server (read-only).

Exposes the Oceanum cloud storage filesystem as read-only MCP tools. This is
the server mounted by ``combined`` and served at the hosted ``/storage`` path,
so it carries no tool that can change or remove a file (oceanum-mcp#42).
Writes and deletes live in the opt-in ``storage-write`` server
(``oceanum_mcp.servers.storage_write.server``), which a client has to add
deliberately.
"""

from __future__ import annotations

from contextlib import suppress

from fastmcp import FastMCP

from oceanum_mcp import __version__
from oceanum_mcp.common.client import get_storage_filesystem

# Every tool here only reads. Pinned by tests: combined and the hosted
# /storage path must never list a tool without readOnlyHint.
READ_TOOL = {"readOnlyHint": True, "openWorldHint": True}

mcp = FastMCP(
    "Oceanum Storage",
    version=__version__,
    instructions=(
        "Read-only access to the Oceanum cloud storage platform. "
        "Use list_files to browse, file_info and file_exists to inspect, "
        "and read_file for content. This server cannot write or delete files."
    ),
)


# ---------------------------------------------------------------------------
# File Operations
# ---------------------------------------------------------------------------


@mcp.tool(annotations=READ_TOOL)
def list_files(
    path: str = "/",
    recursive: bool = False,
) -> str:
    """List files and directories in Oceanum cloud storage.

    Args:
        path: Directory path to list (default: root "/").
        recursive: Whether to list subdirectories recursively.

    Returns:
        List of files with name, size, and type.
    """
    fs = get_storage_filesystem()
    # The client's ls is one level only, and its find hides errors, so walk here.
    contents = fs.ls(path, detail=True)
    if recursive:
        for item in contents:  # grows as subdirectories are listed
            if item["type"] == "directory":
                with suppress(FileNotFoundError):  # storage answers 404 for an empty one
                    contents.extend(fs.ls(item["name"], detail=True))
    lines = []
    for item in contents:
        kind = "dir" if item["type"] == "directory" else "file"
        size = item.get("size") or 0
        lines.append(f"{kind}  {size:>10}  {item['name']}")
    return "\n".join(lines) if lines else f"Empty directory: {path}"


@mcp.tool(annotations=READ_TOOL)
def file_exists(path: str) -> str:
    """Check if a file or directory exists in Oceanum storage.

    Args:
        path: Path to check.

    Returns:
        Whether the path exists.
    """
    fs = get_storage_filesystem()
    result = fs.exists(path)
    return f"{'EXISTS' if result else 'NOT FOUND'}: {path}"


@mcp.tool(annotations=READ_TOOL)
def read_file(path: str) -> str:
    """Read the contents of a text file from Oceanum storage.

    Args:
        path: Path to the file.

    Returns:
        File contents as text. For large files, returns a size summary instead.
    """
    fs = get_storage_filesystem()
    info = fs.info(path)
    if info.get("size", 0) > 1_000_000:
        return (
            f"File too large to read inline ({info['size']} bytes). "
            "Use download instead."
        )
    with fs.open(path, "r") as f:
        return f.read()


@mcp.tool(annotations=READ_TOOL)
def file_info(path: str) -> str:
    """Get metadata about a file or directory in Oceanum storage.

    Args:
        path: Path to inspect.

    Returns:
        File type, size, and other metadata.
    """
    fs = get_storage_filesystem()
    info = fs.info(path)
    lines = [
        f"Path: {info['name']}",
        f"Type: {info.get('type', 'unknown')}",
        f"Size: {info.get('size', 0)} bytes",
    ]
    return "\n".join(lines)

