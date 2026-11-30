#!/usr/bin/env python
"""Replay oracle client (#46): no model, the harness's own self-check.

Runs a task's reference queries through the MCP server under test (hosted
or in-process) as plain `query_data` calls, and recomputes the answer with
`reference.compute`. Its value checks therefore compare the MCP tool path
with the SDK path the reference used: a mismatch is an MCP (or harness) bug,
not an agent error. It answers ambiguous tasks with a clarification by
construction, so its score there means nothing; read it for the other four
families.

Reads the FULL task (run with --oracle) on stdin; prints the attempt result.

    python benchmark/agents/replay.py --url https://mcp.oceanum.io/datamesh
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmark.reference import Series, compute  # noqa: E402


def tool_params(query: dict) -> dict:
    """A reference Datamesh query as `query_data` arguments."""
    geo = query.get("geofilter") or {}
    start, end = (query.get("timefilter") or {}).get("times", [None, None])
    params = {
        "datasource_id": query["datasource"],
        "variables": query["variables"],
        "time_start": start,
        "time_end": end,
    }
    if geo.get("type") == "feature":
        params["geofilter_feature"] = geo["geom"]
        params["geofilter_interp"] = geo.get("interp", "nearest")
    return params


def series_from_records(payload: dict, variables: list[str], units: dict | None = None) -> list[Series]:
    """Per-variable series from a records result, keeping only rows where every
    variable has a value (as the reference does)."""
    if payload.get("preview"):
        raise ValueError("query_data returned a preview, not the full series")
    rows = [r for r in payload.get("data") or [] if isinstance(r, dict)]
    keep = [r for r in rows if all(isinstance(r.get(v), (int, float)) and r.get(v) == r.get(v) for v in variables)]
    units = units or payload.get("units") or {}
    return [Series(values=[float(r[v]) for r in keep], units=units.get(v)) for v in variables]


async def attempt(task: dict, url: str | None) -> dict:
    from fastmcp import Client

    if url:
        from fastmcp.client.transports import StreamableHttpTransport

        target = StreamableHttpTransport(url, headers={"X-DATAMESH-TOKEN": os.environ.get("DATAMESH_TOKEN", "")})
    else:
        from oceanum_mcp.servers.datamesh.server import mcp as target

    trace, series = [], []
    async with Client(target, timeout=300) as client:
        for query in task["reference"]["queries"]:
            params = tool_params(query)
            res = await client.call_tool("query_data", params, raise_on_error=False)
            text = "".join(getattr(c, "text", "") for c in res.content)
            try:
                payload = json.loads(text)
            except ValueError:
                payload = {"error": text[:300]}
            ok = not res.is_error and isinstance(payload, dict) and "error" not in payload
            trace.append({"tool": "query_data", "params": params, "ok": ok})
            if not ok:
                return {"answer": {}, "trace": trace, "error": f"query_data failed: {text[:300]}"}
            series.extend(series_from_records(payload, query["variables"]))
    answer = compute(task["reference"]["op"], series)
    answer["claimed_calls"] = [{"tool": "query_data", "datasource_id": task["datasource_id"]}] if trace else []
    return {"answer": answer, "trace": trace, "error": None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", help="MCP endpoint; in-process server when omitted")
    args = parser.parse_args()
    task = json.loads(sys.stdin.read())
    if "reference" not in task:
        print(json.dumps({"error": "replay needs the full task: run with --oracle"}))
        return 0
    try:
        result = asyncio.run(attempt(task, args.url))
    except Exception as exc:  # report, do not crash the run
        result = {"answer": {}, "trace": None, "error": f"{type(exc).__name__}: {exc}"}
    result["client"] = "replay-oracle"
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
