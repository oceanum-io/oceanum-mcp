#!/usr/bin/env python
"""Claude Code client (#46): `claude -p` against the Datamesh MCP server.

Reads the client view of a task ({"question", "answer_keys"}) on stdin, runs
Claude Code headless with ONLY the Datamesh MCP server, and prints the
attempt result. The TRACE comes from Claude Code's own stream-json event
log -- each tool_use and its tool_result -- not from anything the model
says, so `claimed_calls` can be checked against it.

    DATAMESH_TOKEN=... ANTHROPIC_API_KEY=... \\
        python benchmark/agents/claude_code.py --url https://mcp.oceanum.io/datamesh

The MCP config (with the token) goes to a private temporary file, removed
after the run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmark.prompt import parse_answer, render  # noqa: E402

SERVER = "datamesh"


def _result_ok(block: dict[str, Any]) -> bool:
    """A tool_result succeeded: not an error, and not a JSON error body."""
    if block.get("is_error"):
        return False
    content = block.get("content")
    text = content if isinstance(content, str) else "".join(
        c.get("text", "") for c in content or [] if isinstance(c, dict)
    )
    try:
        body = json.loads(text)
    except ValueError:
        return bool(text.strip())
    return not (isinstance(body, dict) and ("error" in body or body.get("status") == "no_data"))


def parse_stream(lines: list[str]) -> dict[str, Any]:
    """Trace, final text and model from Claude Code stream-json output."""
    calls: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    final, model, error = None, None, None
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            model = event.get("model")
        elif kind in ("assistant", "user"):
            for block in (event.get("message") or {}).get("content") or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use":
                    calls[block["id"]] = {"tool": block.get("name"), "params": block.get("input") or {}, "ok": False}
                    order.append(block["id"])
                elif block.get("type") == "tool_result" and block.get("tool_use_id") in calls:
                    calls[block["tool_use_id"]]["ok"] = _result_ok(block)
        elif kind == "result":
            final = event.get("result")
            if event.get("is_error"):
                error = f"claude result error: {str(final)[:300]}"
    trace = [calls[i] for i in order if str(calls[i]["tool"]).startswith(f"mcp__{SERVER}__")]
    return {"trace": trace, "final": final, "model": model, "error": error}


def run(task: dict, url: str, model: str | None, builtin_tools: str, timeout: int) -> dict[str, Any]:
    token = os.environ.get("DATAMESH_TOKEN", "")
    config = {"mcpServers": {SERVER: {"type": "http", "url": url, "headers": {"X-DATAMESH-TOKEN": token}}}}
    fd, path = tempfile.mkstemp(suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(config, f)
        os.chmod(path, 0o600)
        cmd = [
            "claude", "-p", render(task["question"], task.get("answer_keys") or []),
            "--output-format", "stream-json", "--verbose",
            "--mcp-config", path, "--strict-mcp-config",
            "--allowedTools", f"mcp__{SERVER}",
            # Pinned client: no user settings, hooks or memory; and no
            # built-in tools unless asked for (Bash lets the model compute).
            "--bare",
            "--tools", builtin_tools,
        ]
        if model:
            cmd += ["--model", model]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    finally:
        os.unlink(path)
    parsed = parse_stream(proc.stdout.splitlines())
    answer = parse_answer(parsed["final"] or "")
    error = parsed["error"]
    if proc.returncode != 0 and not error:
        error = f"claude exited {proc.returncode}: {proc.stderr[-300:]}"
    if answer is None and not error:
        error = "no JSON answer in the final reply"
    return {"answer": answer or {}, "trace": parsed["trace"], "error": error, "client": "claude-code", "model": parsed["model"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="https://mcp.oceanum.io/datamesh")
    parser.add_argument("--model")
    parser.add_argument("--tools", default="", help='built-in tools to allow, e.g. "Bash"; none by default')
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    task = json.loads(sys.stdin.read())
    try:
        result = run(task, args.url, args.model, args.tools, args.timeout)
    except Exception as exc:  # report, do not crash the run
        result = {"answer": {}, "trace": None, "error": f"{type(exc).__name__}: {exc}", "client": "claude-code"}
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
