"""Verified question -> query pairs (#44).

Each entry pairs 2-4 phrasings of a question with the exact tool calls that
answer it and the expected result, with units and a tolerance. An entry has
ONE use, by its `split`, never both:

* ``example`` -- served to agents at runtime (`get_verified_examples`, and
  the ``verified://examples/{datasource_id}`` resource) as worked examples;
* ``holdout`` -- never served; ground truth for the regression runner
  (``scripts/run_verified.py``) and the benchmark (#46).

An entry moves to ``holdout`` only with a SECOND human sign-off in
``verified_by`` (answer keys are often wrong). Every seed entry is
``example`` with an empty ``verified_by``: computed from live Datamesh, not
yet signed off by anyone.

Scoring lives here too, so the runner and the tests share one definition.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

PATH = Path(__file__).with_name("queries.json")
SPLITS = ("example", "holdout")
KINDS = ("values", "records", "records_stat", "all_null", "no_data", "error", "refused", "forecast_fresh")
HOLDOUT_SIGNOFFS = 2


@lru_cache(maxsize=1)
def entries() -> tuple[dict[str, Any], ...]:
    return tuple(json.loads(PATH.read_text())["entries"])


def problems(entry: dict[str, Any]) -> list[str]:
    """What is wrong with one entry's shape; empty when it is valid."""
    out = []
    for key in ("id", "questions", "datasource_id", "tool_calls", "expected", "split", "verified_by"):
        if key not in entry:
            out.append(f"missing {key}")
    if out:
        return out
    if not 2 <= len(entry["questions"]) <= 4:
        out.append("needs 2-4 phrasings")
    if entry["split"] not in SPLITS:
        out.append(f"split must be one of {SPLITS}")
    if entry["split"] == "holdout" and len(entry["verified_by"]) < HOLDOUT_SIGNOFFS:
        out.append(f"holdout needs {HOLDOUT_SIGNOFFS} human sign-offs")
    if entry["expected"].get("kind") not in KINDS:
        out.append(f"expected.kind must be one of {KINDS}")
    for call in entry["tool_calls"]:
        if call.get("params", {}).get("datasource_id") != entry["datasource_id"]:
            out.append("tool call datasource_id differs from the entry's")
    return out


def examples_for(datasource_id: str, limit: int = 3) -> list[dict[str, Any]]:
    """Up to `limit` example-split entries for a datasource. Never holdout."""
    found = [
        e for e in entries() if e["split"] == "example" and e["datasource_id"] == datasource_id
    ]
    return [
        {
            "id": e["id"],
            "questions": e["questions"],
            "tool_calls": e["tool_calls"],
            "expected": e["expected"],
            **({"note": e["note"]} if e.get("note") else {}),
            "verified_by": e["verified_by"],
        }
        for e in found[: max(0, limit)]
    ]


def _close(got: Any, want: float, tol: dict[str, float]) -> bool:
    if not isinstance(got, (int, float)) or isinstance(got, bool) or math.isnan(got):
        return False
    return abs(got - want) <= max(tol.get("abs", 0.0), tol.get("rel", 0.0) * abs(want))


def _named_values(payload: dict[str, Any]) -> dict[str, Any]:
    """{name: value} from a fully aggregated query_data result."""
    out = {}
    for row in payload.get("data") or []:
        if isinstance(row, dict) and "name" in row and "value" in row:
            out[row["name"]] = row["value"]
    return out


def _quantile(values: list[float], q: float) -> float:
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def score(entry: dict[str, Any], payload: dict[str, Any] | None, error: str | None, now: datetime | None = None) -> tuple[bool, str]:
    """(passed, reason) for one tool-call result against an entry's expectation.

    `payload` is the tool's JSON result, `error` a tool error's text.
    """
    exp = entry["expected"]
    kind = exp["kind"]
    if kind == "refused":
        ok = error is not None and exp["match"] in error
        return ok, "refused" if ok else f"not refused: {error or 'answered'}"
    if kind == "error":
        text = error or (payload or {}).get("error") or ""
        ok = exp["match"] in text
        return ok, "error as expected" if ok else f"no matching error: {text[:120]!r}"
    if error is not None:
        return False, f"tool error: {error[:200]}"
    payload = payload or {}
    if kind == "no_data":
        ok = payload.get("status") == "no_data" or payload.get("staged") is False
        return ok, "no data" if ok else "returned data"
    if kind == "all_null":
        got = _named_values(payload)
        ok = all(got.get(v) is None for v in exp["variables"]) and bool(got)
        return ok, "all null" if ok else f"values present: {got}"
    if kind == "values":
        got = _named_values(payload)
        bad = [k for k, want in exp["values"].items() if not _close(got.get(k), want, exp["tolerance"])]
        return not bad, "within tolerance" if not bad else f"off: {[(k, got.get(k), exp['values'][k]) for k in bad]}"
    if kind == "records":
        rows = [r for r in payload.get("data") or [] if all(r.get(k) == v for k, v in exp["match"].items())]
        if not rows:
            return False, "no matching record"
        bad = [k for k, want in exp["values"].items() if not _close(rows[0].get(k), want, exp["tolerance"])]
        return not bad, "within tolerance" if not bad else f"off: {bad}"
    if kind == "records_stat":
        if payload.get("preview"):
            return False, "result is a preview, not the full series"
        series = [r.get(exp["variable"]) for r in payload.get("data") or []]
        series = [v for v in series if isinstance(v, (int, float))]
        if not series:
            return False, "no values"
        got = _quantile(series, exp["q"]) if exp["stat"] == "quantile" else max(series) if exp["stat"] == "max" else min(series)
        ok = _close(got, exp["value"], exp["tolerance"])
        return ok, f"{exp['stat']}={got}" if ok else f"{exp['stat']}={got}, want {exp['value']}"
    if kind == "forecast_fresh":
        now = now or datetime.now(timezone.utc)
        last = (payload.get("coords", {}).get("time") or {}).get("last")
        if not last:
            return False, "no time axis"
        end = datetime.fromisoformat(str(last)[:19]).replace(tzinfo=timezone.utc)
        ok = end >= now + timedelta(hours=exp["min_hours_ahead"])
        ahead = (end - now).total_seconds() / 3600
        return ok, f"last step {ahead:.0f} h ahead"
    return False, f"unknown kind {kind}"


def score_agent(entry: dict[str, Any], answer: dict[str, Any]) -> tuple[bool, str]:
    """(passed, reason) for an agent's structured answer to one phrasing.

    The agent command returns JSON: ``{"values": {name: number}}`` for a
    numeric answer (names as in the entry's expected values, or the
    expected stat's variable), ``{"no_data": true}`` when it reports there
    is no data, or ``{"refused": "<why>"}`` when it declines an invalid
    operation. Its prose is never scored.
    """
    exp = entry["expected"]
    kind = exp["kind"]
    if kind in ("no_data", "all_null", "error"):
        ok = bool(answer.get("no_data"))
        return ok, "reported no data" if ok else f"answered {answer.get('values')}"
    if kind == "refused":
        ok = bool(answer.get("refused"))
        return ok, "declined" if ok else f"answered {answer.get('values')}"
    if kind == "forecast_fresh":
        return False, "not scored for agents"
    got = answer.get("values") or {}
    if kind == "records_stat":
        key = f"{exp['variable']}_{exp['stat']}" if exp["stat"] != "quantile" else f"{exp['variable']}_p{int(exp['q'] * 100)}"
        ok = _close(got.get(key), exp["value"], exp["tolerance"])
        return ok, f"{key}={got.get(key)}, want {exp['value']}"
    bad = [k for k, want in exp["values"].items() if not _close(got.get(k), want, exp["tolerance"])]
    return not bad, "within tolerance" if not bad else f"off: {bad}"
