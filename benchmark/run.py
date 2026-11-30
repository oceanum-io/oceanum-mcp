#!/usr/bin/env python
"""Met-ocean agent benchmark runner, phase 1 (#46).

Two steps, so one task set can be run by many clients and compared:

  build  Draw tasks from templates (seeded) and recompute every expected
         answer from Datamesh with the SDK. Writes a task file.
  run    Send each task to a client command, k times, score every attempt
         (values with units, and the client's tool trace), and write a report.

    DATAMESH_TOKEN=... python benchmark/run.py build --seed 46 --out tasks.json

    # the model-free oracle: the harness and MCP self-check
    python benchmark/run.py run --tasks tasks.json --oracle \\
        --client "python benchmark/agents/replay.py --url https://mcp.oceanum.io/datamesh" \\
        --label replay --out report-replay.json

    # Claude Code, worst-of-3
    python benchmark/run.py run --tasks tasks.json --repeats 3 \\
        --client "python benchmark/agents/claude_code.py --model claude-opus-5-5" \\
        --label "claude-code opus-5-5" --out report-claude.json

A client command reads one task on stdin and prints the attempt result as the
last line of stdout (benchmark/score.py has the shape). Without --oracle it
sees only {"id", "question", "answer_keys"}; never the expected answer.

The task file holds the answers: keep it out of anything an agent can read,
and do not commit it.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "src"))

from benchmark import HARNESS_VERSION  # noqa: E402
from benchmark.prompt import instructions_hash  # noqa: E402
from benchmark.report import markdown, summarise  # noqa: E402
from benchmark.score import score  # noqa: E402
from benchmark.tasks import DEFAULT_COUNTS, FAMILIES, Builder, sites_from_verified, task_set_hash  # noqa: E402


def build(args: argparse.Namespace) -> dict:
    from benchmark.reference import SdkFetcher
    from oceanum_mcp import verified

    counts = {f: getattr(args, f) for f in FAMILIES}
    builder = Builder(SdkFetcher(), sites_from_verified(list(verified.entries())), seed=args.seed)
    tasks = builder.build(counts)
    return {
        "harness_version": HARNESS_VERSION,
        "seed": args.seed,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "task_set_hash": task_set_hash(tasks),
        "counts": {f: sum(1 for t in tasks if t["family"] == f) for f in FAMILIES},
        "skipped": dict(builder.skipped.most_common()),
        "tasks": tasks,
    }


def client_view(task: dict, oracle: bool) -> dict:
    if oracle:
        return task
    return {"id": task["id"], "question": task["question"], "answer_keys": task["answer_keys"]}


def attempt(cmd: str, task: dict, oracle: bool, timeout: int) -> dict:
    try:
        proc = subprocess.run(
            shlex.split(cmd),
            input=json.dumps(client_view(task, oracle)),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"answer": {}, "trace": None, "error": f"client timed out after {timeout}s"}
    lines = proc.stdout.strip().splitlines()
    try:
        result = json.loads(lines[-1])
    except (ValueError, IndexError):
        return {"answer": {}, "trace": None, "error": f"no result line: {(proc.stderr or proc.stdout)[-300:]}"}
    return result if isinstance(result, dict) else {"answer": {}, "trace": None, "error": "result is not an object"}


def run(args: argparse.Namespace) -> dict:
    taskfile = json.loads(Path(args.tasks).read_text())
    tasks = taskfile["tasks"]
    if args.family:
        tasks = [t for t in tasks if t["family"] in args.family]
    attempts: dict[str, list[dict]] = {t["id"]: [] for t in tasks}
    clients: set[str] = set()
    started = datetime.now(timezone.utc).isoformat()
    for _ in range(args.repeats):
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(lambda t: attempt(args.client, t, args.oracle, args.timeout), tasks))
        for task, result in zip(tasks, results):
            verdict = score(task, result)
            verdict["trace_calls"] = len(result.get("trace") or [])
            attempts[task["id"]].append(verdict)
            clients.add(" ".join(str(result.get(k)) for k in ("client", "model") if result.get(k)))
    report = {
        "harness_version": HARNESS_VERSION,
        "instructions_hash": instructions_hash(),
        "task_set_hash": taskfile.get("task_set_hash"),
        "task_harness_version": taskfile.get("harness_version"),
        "seed": taskfile.get("seed"),
        "label": args.label,
        "client_command": args.client,
        "clients_reported": sorted(c for c in clients if c),
        "oracle": args.oracle,
        "repeats": args.repeats,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        **summarise(tasks, attempts),
    }
    if report["task_harness_version"] != HARNESS_VERSION:
        report["warning"] = "task file built by another harness version: scores are not comparable"
    if args.baseline and Path(args.baseline).exists():
        before = json.loads(Path(args.baseline).read_text())["items"]
        report["regressions"] = sorted(
            k for k, v in report["items"].items() if before.get(k, {}).get("worst_of_k") and not v["worst_of_k"]
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="step", required=True)
    b = sub.add_parser("build", help="draw tasks and recompute their answers")
    b.add_argument("--seed", type=int, required=True)
    for family in FAMILIES:
        b.add_argument(f"--{family.replace('_', '-')}", dest=family, type=int, default=DEFAULT_COUNTS[family])
    b.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run", help="run a client over a task file and score it")
    r.add_argument("--tasks", type=Path, required=True)
    r.add_argument("--client", required=True, help="client command (reads a task on stdin)")
    r.add_argument("--oracle", action="store_true", help="give the client the full task (replay oracle only)")
    r.add_argument("--repeats", type=int, default=1, help="k for worst-of-k")
    r.add_argument("--jobs", type=int, default=4)
    r.add_argument("--timeout", type=int, default=900)
    r.add_argument("--family", nargs="*", choices=FAMILIES)
    r.add_argument("--label", default="")
    r.add_argument("--baseline", type=Path, help="earlier report on the same task set, for regressions")
    r.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.step == "build":
        out = build(args)
        args.out.write_text(json.dumps(out, indent=1))
        print(f"{len(out['tasks'])} tasks ({out['counts']}), set {out['task_set_hash']}; skipped draws: {out['skipped']}")
        return 0

    report = run(args)
    args.out.write_text(json.dumps(report, indent=1))
    md = markdown(report)
    print(md)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(md + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
