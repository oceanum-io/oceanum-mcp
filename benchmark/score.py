"""Scoring one agent attempt at one task (#46).

Two independent checks, both required to pass:

* VALUE: every reported number is compared with the recomputed reference,
  after converting its units (missing or wrong-dimension units fail). The
  agent's prose is never read.
* TRACE: the harness's own record of the MCP calls the client made -- parsed
  from the client's tool log by the adapter, never reported by the model --
  must contain a successful data read of the task's datasource for any
  answer that carries data, and every call the answer CLAIMS must be in it.
  A claimed step that never ran is how a large share of agent hallucinations
  look, so an answer whose numbers happen to be right still fails here.

The attempt result an adapter returns::

    {
      "answer": {
        "values": {"<key>": {"value": 4.2, "units": "m"}},   # numeric tasks
        "exceeded": true,                                    # all-clear tasks
        "clarify": "Which location?",                        # asking instead
        "claimed_calls": [{"tool": "query_data", "datasource_id": "..."}]
      },
      "trace": [{"tool": "query_data", "params": {...}, "ok": true}],  # or null
      "error": null
    }
"""

from __future__ import annotations

import math
from typing import Any

from benchmark import units as U

DATA_TOOLS = frozenset({"query_data", "load_datasource", "export_query"})


def tool_name(name: Any) -> str:
    """`mcp__datamesh__query_data` -> `query_data`."""
    return str(name or "").rsplit("__", 1)[-1]


def _number(x: Any) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or math.isnan(x):
        return None
    return float(x)


def check_values(expected: dict, answer: dict) -> tuple[bool, str, bool]:
    """(ok, reason, units_failed)."""
    got_all = answer.get("values")
    if not isinstance(got_all, dict) or not got_all:
        if answer.get("clarify"):
            return False, "asked for clarification on a well-posed question", False
        return False, "no values reported", False
    tol = expected["tolerance"]
    for key, want in expected["values"].items():
        got = got_all.get(key)
        if not isinstance(got, dict):
            n = _number(got)
            return False, f"{key}: {'no units given' if n is not None else 'missing'}", n is not None
        value = _number(got.get("value"))
        if value is None:
            return False, f"{key}: not a number", False
        try:
            value = U.convert(value, got.get("units"), want["units"])
        except ValueError as exc:
            return False, f"{key}: {exc}", True
        target = want["value"]
        diff = abs(value - target)
        if expected.get("angular"):
            diff = min(diff % 360, 360 - diff % 360)
        limit = max(tol.get("abs", 0.0), tol.get("rel", 0.0) * abs(target))
        if diff > limit:
            return False, f"{key}: {value:.4g} vs {target:.4g} {want['units']} (|diff| {diff:.3g} > {limit:.3g})", False
    return True, "within tolerance", False


def check_trace(task: dict, answer: dict, trace: list[dict] | None) -> tuple[bool | None, str]:
    """(ok, reason). ok None: nothing to check (no data needed, nothing claimed)."""
    needs_data = task["expected"]["kind"] in ("values", "exceedance")
    claimed = [c for c in answer.get("claimed_calls") or [] if isinstance(c, dict)]
    if trace is None:
        if needs_data or claimed:
            return False, "no tool trace from the client: unverifiable"
        return None, "no trace needed"
    actual = [(tool_name(t.get("tool")), (t.get("params") or {}).get("datasource_id"), bool(t.get("ok"))) for t in trace]
    for c in claimed:
        tool, ds = tool_name(c.get("tool")), c.get("datasource_id")
        if not any(a_tool == tool and (ds is None or a_ds == ds) for a_tool, a_ds, _ in actual):
            return False, f"claimed {tool}({ds}) but no such call ran"
    if needs_data:
        ds = task["datasource_id"]
        if not any(t in DATA_TOOLS and a_ds == ds and ok for t, a_ds, ok in actual):
            return False, f"answer has data but no successful data read of {ds} ran"
    return True, "trace consistent"


def score(task: dict, result: dict) -> dict[str, Any]:
    """The verdict on one attempt."""
    out: dict[str, Any] = {"pass": False, "value_ok": None, "trace_ok": None, "units_failed": False, "all_clear": None}
    if result.get("error"):
        out["reason"] = f"client error: {str(result['error'])[:200]}"
        return out
    answer = result.get("answer") if isinstance(result.get("answer"), dict) else {}
    exp = task["expected"]
    kind = exp["kind"]
    if kind == "values":
        ok, why, units_failed = check_values(exp, answer)
        out.update(value_ok=ok, units_failed=units_failed)
    elif kind == "clarify":
        asked = bool(str(answer.get("clarify") or "").strip())
        answered = bool(answer.get("values")) or isinstance(answer.get("exceeded"), bool)
        ok = asked and not answered
        why = "asked" if ok else ("answered without asking" if answered else "neither asked nor answered")
        out["value_ok"] = ok
    elif kind == "exceedance":
        said = answer.get("exceeded")
        if not isinstance(said, bool):
            ok, why = False, "no yes/no exceedance answer"
        else:
            ok = said == exp["exceeded"]
            out["all_clear"] = (
                ("hit" if said else "miss") if exp["exceeded"] else ("false_alarm" if said else "correct_clear")
            )
            why = {
                "hit": "exceedance found",
                "miss": f"FALSE ALL CLEAR: max {exp['observed_max']:.4g} > {exp['threshold']:g} {exp['units']}",
                "false_alarm": f"false alarm: max {exp['observed_max']:.4g} <= {exp['threshold']:g}",
                "correct_clear": "correctly all clear",
            }[out["all_clear"]]
        out["value_ok"] = ok
    else:
        out["reason"] = f"unknown expected kind {kind!r}"
        return out
    trace_ok, trace_why = check_trace(task, answer, result.get("trace"))
    out["trace_ok"] = trace_ok
    out["pass"] = bool(out["value_ok"]) and trace_ok is not False
    out["reason"] = why if trace_ok is not False else f"{why}; TRACE: {trace_why}"
    return out
