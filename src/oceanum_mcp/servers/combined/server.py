"""Oceanum combined MCP server.

Mounts the domain servers under a single FastMCP instance. Storage is mounted
read-only: write/delete tools are only in the opt-in ``storage-write`` server
and are never part of the default surface (oceanum-mcp#42).
"""

from fastmcp import FastMCP

from oceanum_mcp import __version__
from oceanum_mcp.servers.datamesh.server import mcp as datamesh
from oceanum_mcp.servers.storage.server import mcp as storage

mcp = FastMCP(
    "Oceanum",
    version=__version__,
    instructions=(
        "Access the Oceanum platform for ocean/environmental data and cloud storage. "
        "Datamesh tools search, query, and manage datasets. "
        "Storage tools browse and read files in Oceanum cloud storage (read-only)."
    ),
)

mcp.mount(datamesh, namespace="datamesh")
mcp.mount(storage, namespace="storage")
