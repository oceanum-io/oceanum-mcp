#!/usr/bin/env python
"""Regression runner for the verified query set (#44).

Two modes:

  tools  Replays each entry's exact tool calls against an MCP server and scores
         the results: the MCP and Datamesh, without a model in the loop.
  agent  Sends each phrasing to an agent command and scores its STRUCTURED
         answer (see verified.score_agent): any client and model, unchanged.

    # hosted server, the entries' own tool calls
    DATAMESH_TOKEN=... python scripts/run_verified.py tools \\
        --url https://mcp.oceanum.io/datamesh --split example --out run.json

    # an agent, 3 repeats, compared with the last run
    python scripts/run_verified.py agent --agent-cmd "python my_agent.py" \\
        --repeats 3 --baseline last.json --label "model=X prompt=Y" --out run.json

By default the `holdout` split is run, as the issue intends. Until a second
person signs entries off there is none, so pass `--split example`. Entries
that `require` an unreleased change are skipped unless --include-requires.

The report (JSON, plus a Markdown summary on stdout and in
$GITHUB_STEP_SUMMARY) lists per-item pass/fail, the pass rate, worst-of-k
(an item passes only if every repeat did) and `regressions` against a
baseline report.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from oceanum_mcp import __version__, verified  # noqa: E402

HARNESS_VERSION = "1"


def _select(split: str, include_requires: bool, ids: list[str] | None) -> list[dict]:
    out = []
    for e in verified.entries():
        if e["split"] != split:
            continue
        if e.get("requires") and not include_requires:
            continue
        if ids and e["id"] not in ids:
            continue
        out.append(e)
    return out


async def _tool_results(entries: list[dict], url: str | None) -> dict[str, tuple[dict | None, str | None]]:
    from fastmcp import Client

    if url:
        from fastmcp.client.transports import StreamableHttpTransport

        token = os.environ.get("DATAMESH_TOKEN", "")
        target = StreamableHttpTransport(url, headers={"X-DATAMESH-TOKEN": token})
    else:
        from oceanum_mcp.servers.datamesh.server import mcp as target

    results: dict[str, tuple[dict | None, str | None]] = {}
    async with Client(target, timeout=180) as client:
        for e in entries:
            call = e["tool_calls"][0]
            try:
                res = await client.call_tool(call["tool"], call["params"], raise_on_error=False)
            except Exception as exc:  # transport failure, not the tool's answer
                results[e["id"]] = (None, f"{type(exc).__name__}: {exc}")
                continue
            text = "".join(getattr(c, "text", "") for c in res.content)
            if res.is_error:
                results[e["id"]] = (None, text)
                continue
            try:
                results[e["id"]] = (json.loads(text), None)
            except ValueError:
                results[e["id"]] = ({"text": text}, None)
    return results


def _agent_answer(cmd: str, entry: dict, question: str) -> dict:
    proc = subprocess.run(
        shlex.split(cmd),
        input=json.dumps({"question": question, "datasource_id": entry["datasource_id"]}),
        capture_output=True,
        text=True,
        timeout=600,
    )
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": (proc.stderr or proc.stdout)[-500:]}


def run(args: argparse.Namespace) -> dict:
    entries = _select(args.split, args.include_requires, args.ids)
    items: dict[str, dict] = {e["id"]: {"passes": [], "reasons": []} for e in entries}
    for _ in range(args.repeats):
        if args.mode == "tools":
            results = asyncio.run(_tool_results(entries, args.url))
            for e in entries:
                payload, error = results[e["id"]]
                ok, why = verified.score(e, payload, error)
                items[e["id"]]["passes"].append(ok)
                items[e["id"]]["reasons"].append(why)
        else:
            for e in entries:
                for question in e["questions"]:
                    answer = _agent_answer(args.agent_cmd, e, question)
                    ok, why = verified.score_agent(e, answer)
                    items[e["id"]]["passes"].append(ok)
                    items[e["id"]]["reasons"].append(f"{question[:50]}...: {why}")
    for item in items.values():
        item["pass_rate"] = sum(item["passes"]) / len(item["passes"]) if item["passes"] else 0.0
        item["worst_of_k"] = bool(item["passes"]) and all(item["passes"])
    report = {
        "harness_version": HARNESS_VERSION,
        "oceanum_mcp_version": __version__,
        "mode": args.mode,
        "split": args.split,
        "label": args.label,
        "target": args.url or ("in-process" if args.mode == "tools" else args.agent_cmd),
        "repeats": args.repeats,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "items": items,
        "summary": {
            "items": len(items),
            "mean_pass_rate": round(sum(i["pass_rate"] for i in items.values()) / len(items), 4) if items else None,
            "worst_of_k_pass": sum(i["worst_of_k"] for i in items.values()),
        },
    }
    if args.baseline and Path(args.baseline).exists():
        before = json.loads(Path(args.baseline).read_text())["items"]
        report["regressions"] = sorted(
            k for k, v in items.items() if before.get(k, {}).get("worst_of_k") and not v["worst_of_k"]
        )
        report["summary"]["regressions"] = len(report["regressions"])
    return report


def markdown(report: dict) -> str:
    s = report["summary"]
    lines = [
        f"## Verified query run ({report['mode']}, split {report['split']}, k={report['repeats']})",
        f"{s['worst_of_k_pass']}/{s['items']} items pass worst-of-k; mean pass rate {s['mean_pass_rate']}"
        + (f"; **{s['regressions']} regressions**" if "regressions" in s else ""),
        "",
        "| item | pass rate | worst-of-k | last reason |",
        "|---|---|---|---|",
    ]
    for k, v in report["items"].items():
        lines.append(f"| {k} | {v['pass_rate']:.2f} | {'pass' if v['worst_of_k'] else 'FAIL'} | {v['reasons'][-1] if v['reasons'] else ''} |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["tools", "agent"])
    parser.add_argument("--url", help="MCP endpoint (tools mode); in-process when omitted")
    parser.add_argument("--agent-cmd", help="agent command (agent mode)")
    parser.add_argument("--split", default="holdout", choices=list(verified.SPLITS))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--baseline", help="previous report, for regressions")
    parser.add_argument("--label", default="", help="model / prompt / tool release under test")
    parser.add_argument("--ids", nargs="*", help="only these entries")
    parser.add_argument("--include-requires", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fail-on-regression", action="store_true")
    args = parser.parse_args()
    if args.mode == "agent" and not args.agent_cmd:
        parser.error("agent mode needs --agent-cmd")
    report = run(args)
    args.out.write_text(json.dumps(report, indent=1))
    md = markdown(report)
    print(md)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(md + "\n")
    if not report["items"]:
        print(f"No {args.split} entries to run.", file=sys.stderr)
    if args.fail_on_regression and report.get("regressions"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
