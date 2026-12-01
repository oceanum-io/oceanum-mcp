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
import math
import sys
from datetime import datetime, timedelta, timezone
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


_TIME_FMT = "%Y-%m-%dT%H:%M:%SZ"


def _parse_time(text: str) -> datetime:
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


async def read_records(call, params: dict, _depth: int = 0) -> dict:
    """Every record of a query, through a server that caps inline records.

    `query_data` returns at most a fixed number of records (100 by default)
    and flags the rest as a preview, even for a few kilobytes. The oracle
    needs the full series, so a preview splits the period into windows sized
    from the reported total and reads each, merging by time. `call` is an
    async function: params -> payload dict.
    """
    payload = await call(params)
    if not payload.get("preview"):
        return payload
    start, end = _parse_time(params["time_start"]), _parse_time(params["time_end"])
    total, returned = payload.get("total"), payload.get("returned") or len(payload.get("data") or [])
    n = max(2, math.ceil(total / returned)) if total and returned else 2
    width = (end - start) / n
    if width < timedelta(seconds=2) or _depth > 8:
        raise ValueError("query_data returned a preview, not the full series")
    rows: dict[object, dict] = {}
    for i in range(n):
        lo = start + width * i
        hi = end if i == n - 1 else start + width * (i + 1) - timedelta(seconds=1)
        part = await read_records(call, {**params, "time_start": lo.strftime(_TIME_FMT), "time_end": hi.strftime(_TIME_FMT)}, _depth + 1)
        for r in part.get("data") or []:
            rows[r.get("time", len(rows))] = r
    return {**payload, "data": list(rows.values()), "preview": False, "truncated": False, "returned": len(rows), "total": len(rows)}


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
            failed: list[str] = []

            async def call(p: dict) -> dict:
                res = await client.call_tool("query_data", p, raise_on_error=False)
                text = "".join(getattr(c, "text", "") for c in res.content)
                try:
                    payload = json.loads(text)
                except ValueError:
                    payload = {"error": text[:300]}
                ok = not res.is_error and isinstance(payload, dict) and "error" not in payload
                trace.append({"tool": "query_data", "params": p, "ok": ok})
                if not ok:
                    failed.append(text[:300])
                    raise RuntimeError("query_data failed")
                return payload

            try:
                payload = await read_records(call, params)
            except RuntimeError:
                return {"answer": {}, "trace": trace, "error": f"query_data failed: {failed[-1]}"}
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
