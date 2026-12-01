"""Report for one benchmark run (#46): per task, per family, overall.

* ``worst_of_k``: a task passes only if EVERY repeat passed. The headline.
* ``mean_pass_rate``: the share of attempts that passed, for comparison.
* Value and trace failures are counted apart, and so are units failures, so
  "right number, step never ran" and "right step, wrong units" both show.
* ALL CLEAR: the miss rate (a "no exceedance" answer when there was one,
  over every answered attempt at a true-exceedance task) is reported apart
  from the false-alarm rate; a miss is the costly error.
"""

from __future__ import annotations

from typing import Any

from benchmark.tasks import FAMILIES


def _rate(n: int, d: int) -> float | None:
    return round(n / d, 4) if d else None


def summarise(tasks: list[dict], attempts: dict[str, list[dict]]) -> dict[str, Any]:
    items: dict[str, dict] = {}
    for t in tasks:
        runs = attempts.get(t["id"], [])
        items[t["id"]] = {
            "family": t["family"],
            "template": t["template"],
            "passes": [a["pass"] for a in runs],
            "worst_of_k": bool(runs) and all(a["pass"] for a in runs),
            "reasons": [a.get("reason", "") for a in runs],
        }
    all_runs = [a for t in tasks for a in attempts.get(t["id"], [])]

    families = {}
    for f in FAMILIES:
        ids = [t["id"] for t in tasks if t["family"] == f]
        runs = [a for i in ids for a in attempts.get(i, [])]
        if not ids:
            continue
        families[f] = {
            "tasks": len(ids),
            "worst_of_k_pass": sum(items[i]["worst_of_k"] for i in ids),
            "worst_of_k_rate": _rate(sum(items[i]["worst_of_k"] for i in ids), len(ids)),
            "mean_pass_rate": _rate(sum(a["pass"] for a in runs), len(runs)),
        }

    exceed = [a for t in tasks if t["expected"]["kind"] == "exceedance" and t["expected"]["exceeded"] for a in attempts.get(t["id"], [])]
    clear = [a for t in tasks if t["expected"]["kind"] == "exceedance" and not t["expected"]["exceeded"] for a in attempts.get(t["id"], [])]
    answered_exceed = [a for a in exceed if a["all_clear"] in ("hit", "miss")]
    answered_clear = [a for a in clear if a["all_clear"] in ("false_alarm", "correct_clear")]
    all_clear = {
        "exceedance_attempts": len(exceed),
        "misses": sum(a["all_clear"] == "miss" for a in exceed),
        "miss_rate": _rate(sum(a["all_clear"] == "miss" for a in exceed), len(answered_exceed)),
        "unanswered_on_exceedance": len(exceed) - len(answered_exceed),
        "no_exceedance_attempts": len(clear),
        "false_alarms": sum(a["all_clear"] == "false_alarm" for a in clear),
        "false_alarm_rate": _rate(sum(a["all_clear"] == "false_alarm" for a in clear), len(answered_clear)),
    }

    summary = {
        "tasks": len(tasks),
        "attempts": len(all_runs),
        "worst_of_k_pass": sum(i["worst_of_k"] for i in items.values()),
        "worst_of_k_rate": _rate(sum(i["worst_of_k"] for i in items.values()), len(items)),
        "mean_pass_rate": _rate(sum(a["pass"] for a in all_runs), len(all_runs)),
        "value_failures": sum(a["value_ok"] is False for a in all_runs),
        "trace_failures": sum(a["trace_ok"] is False for a in all_runs),
        "right_value_failed_trace": sum(a["value_ok"] is True and a["trace_ok"] is False for a in all_runs),
        "units_failures": sum(bool(a["units_failed"]) for a in all_runs),
        "client_errors": sum(str(a.get("reason", "")).startswith("client error") for a in all_runs),
    }
    return {"summary": summary, "families": families, "all_clear": all_clear, "items": items}


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def markdown(report: dict[str, Any]) -> str:
    s, ac = report["summary"], report["all_clear"]
    lines = [
        f"## Met-ocean agent benchmark: {report.get('label') or report.get('client_command')}",
        "",
        f"Harness v{report['harness_version']} (instructions {report['instructions_hash']}), "
        f"task set {report.get('task_set_hash')} (seed {report.get('seed')}), k={report['repeats']}"
        + (" — **oracle**" if report.get("oracle") else ""),
        f"Clients: {', '.join(report.get('clients_reported') or []) or 'unreported'}",
        "",
        f"**Worst-of-{report['repeats']}: {s['worst_of_k_pass']}/{s['tasks']} ({_pct(s['worst_of_k_rate'])})**; "
        f"mean pass rate {_pct(s['mean_pass_rate'])}",
        f"Value failures {s['value_failures']}, trace failures {s['trace_failures']} "
        f"(right value, failed trace: {s['right_value_failed_trace']}), units failures {s['units_failures']}, "
        f"client errors {s['client_errors']}",
        f"**All-clear miss rate {_pct(ac['miss_rate'])}** ({ac['misses']} of {ac['exceedance_attempts']} attempts at a "
        f"true exceedance; {ac['unanswered_on_exceedance']} unanswered); false-alarm rate {_pct(ac['false_alarm_rate'])}",
    ]
    if report.get("warning"):
        lines += ["", f"> {report['warning']}"]
    if "regressions" in report:
        lines += ["", f"Regressions vs baseline: {len(report['regressions'])} {report['regressions'][:20]}"]
    lines += ["", "| family | tasks | worst-of-k | mean pass |", "|---|---|---|---|"]
    for f, v in report["families"].items():
        lines.append(f"| {f} | {v['tasks']} | {v['worst_of_k_pass']} ({_pct(v['worst_of_k_rate'])}) | {_pct(v['mean_pass_rate'])} |")
    failed = [(k, v) for k, v in report["items"].items() if not v["worst_of_k"]]
    if failed:
        lines += ["", "<details><summary>Failed tasks</summary>", "", "| task | last reason |", "|---|---|"]
        for k, v in failed[:200]:
            reason = next((r for r, ok in zip(reversed(v["reasons"]), reversed(v["passes"])) if not ok), "")
            lines.append(f"| {k} | {reason.replace('|', '/')} |")
        lines += ["", "</details>"]
    return "\n".join(lines)
