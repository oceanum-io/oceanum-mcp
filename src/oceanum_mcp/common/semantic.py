"""Semantic catalogue: units, conventions and permitted aggregations (#43).

The sidecars come from oceanum-io/datasource-description (``semantic/``),
vendored into ``oceanum_mcp/semantic_data/catalogue.json`` by
``scripts/sync_semantic.py``. Set OCEANUM_MCP_SEMANTIC_FILE to load another
bundle of the same shape instead.

Response contract (shared with oceanum-ai#132/#133, oceanum-chat#69 and
EIDOS EID-237; defined here first, so later work links back to this module
and the README's "Answer tier and semantic coverage" section):

``semantic_coverage``
    ``"full"``: the datasource has a sidecar and it covers every variable in
    the response. ``"partial"``: it has a sidecar, but some variables are
    not in it. ``"none"``: no sidecar; today's behaviour, no aggregation
    checks.
``tier``
    ``"governed"``: coverage is full and the request's aggregations were
    checked against the sidecar and passed. ``"ungoverned"``: anything
    else. (oceanum-ai adds a third tier, ``free_form``, for sandbox code;
    this server never emits it.)
``units``
    ``{variable: UDUNITS string}`` for the variables in the response, from
    the sidecar, else from the data's own ``units`` attributes when the
    response carries data.
``cycle_time``
    Forecast and nowcast datasources only: ISO 8601 UTC time of the forecast
    cycle the values come from, or ``null`` with ``cycle_time_note`` when
    Datamesh does not report it.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable

BUNDLE = Path(__file__).resolve().parent.parent / "semantic_data" / "catalogue.json"

# Ops this server can ask Datamesh to run, per dimension and query parameter.
# Everything else in the profile vocabulary (median, quantile, circular_mean)
# is physically valid for some variables but not available as a Datamesh op.
DATAMESH_AGGREGATE_OPS = ("mean", "min", "max", "std", "sum")
DATAMESH_RESAMPLE_OPS = ("mean", "nearest", "linear")
DATAMESH_INTERP_OPS = ("nearest", "linear")

COVERAGE_FULL, COVERAGE_PARTIAL, COVERAGE_NONE = "full", "partial", "none"
TIER_GOVERNED, TIER_UNGOVERNED = "governed", "ungoverned"

_WHY = {
    "state": "it is a state variable, so a sum over {dim} has no physical meaning",
    "direction": (
        "it is a direction (degrees on a circle): an arithmetic {op} wraps "
        "wrongly across north (350 and 10 average to 180, not 0)"
    ),
    "vector_component": "it is a vector component, so a sum has no physical meaning",
    "static": "it does not vary in time",
    "mask": "it is a binary/categorical mask",
}


class SemanticError(ValueError):
    """A request the sidecar forbids. Raised as a ToolError by the tools."""


@lru_cache(maxsize=1)
def _bundle() -> dict[str, Any]:
    path = os.environ.get("OCEANUM_MCP_SEMANTIC_FILE") or BUNDLE
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {"profiles": {"profiles": {}}, "sidecars": {}}


def reload() -> None:
    """Drop the cached bundle (tests, or after changing the env var)."""
    _bundle.cache_clear()


def profiles() -> dict[str, Any]:
    return _bundle()["profiles"]["profiles"]


def get_sidecar(datasource_id: str) -> dict[str, Any] | None:
    return _bundle()["sidecars"].get(datasource_id)


def variable_index(sidecar: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """{variable name: its sidecar entry}, families expanded per member."""
    out: dict[str, dict[str, Any]] = {}
    for var in sidecar["variables"]:
        for name in [var["name"]] if "name" in var else var["names"]:
            out[name] = var
    return out


def _alias_index(sidecar: dict[str, Any]) -> dict[str, str]:
    """{CF standard_name: variable} for unambiguous standard names, so a
    variable requested by standard name (OCE-303) is checked too."""
    seen: dict[str, list[str]] = {}
    for name, var in variable_index(sidecar).items():
        if var.get("standard_name"):
            seen.setdefault(var["standard_name"], []).append(name)
    return {sn: names[0] for sn, names in seen.items() if len(names) == 1}


def resolve_rule(var: dict[str, Any]) -> dict[str, dict[str, set[str]]]:
    """Allowed/forbidden ops per dimension: the kind's profile, with the
    variable's own `aggregation` override replacing a list wholesale (the
    same rule as datasource-description's validator)."""
    profile = profiles()[var["kind"]]
    out = {}
    for dim in ("time", "space"):
        rule = {k: set(v) for k, v in profile[dim].items()}
        for key, ops in ((var.get("aggregation") or {}).get(dim) or {}).items():
            rule[key] = set(ops)
        out[dim] = rule
    return out


def _requested_ops(
    *,
    aggregate_operations: Iterable[str] | None,
    aggregate_spatial: bool,
    aggregate_temporal: bool,
    time_resolution: str | None,
    time_resample: str | None,
    geofilter_feature: dict[str, Any] | None,
    geofilter_interp: str | None,
) -> list[tuple[str, str, str, tuple[str, ...]]]:
    """(dim, op, parameter, ops that parameter can take) for every reduction
    or interpolation the query asks Datamesh for."""
    ops = []
    for op in aggregate_operations or ():
        if aggregate_temporal:
            ops.append(("time", op, "aggregate_operations", DATAMESH_AGGREGATE_OPS))
        if aggregate_spatial:
            ops.append(("space", op, "aggregate_operations", DATAMESH_AGGREGATE_OPS))
    if time_resolution:
        # Unspecified resample method: checked as mean, the conservative
        # reading (a direction then needs an explicit "nearest").
        ops.append(
            ("time", time_resample or "mean", "time_resample", DATAMESH_RESAMPLE_OPS)
        )
    if geofilter_feature:
        # Documented Datamesh default: linear.
        ops.append(
            ("space", geofilter_interp or "linear", "geofilter_interp", DATAMESH_INTERP_OPS)
        )
    return ops


def check_query(
    datasource_id: str,
    variables: list[str] | None,
    **query: Any,
) -> dict[str, Any]:
    """Validate a query's aggregations against the datasource's sidecar.

    Returns the semantic fields for the response (see the module docstring).
    Raises SemanticError, naming the allowed alternatives, when an operation
    is forbidden for a requested variable (all sidecar variables when none
    are named). Datasources without a sidecar pass with coverage "none".
    """
    sidecar = get_sidecar(datasource_id)
    if sidecar is None:
        return {"semantic_coverage": COVERAGE_NONE, "tier": TIER_UNGOVERNED}
    index = variable_index(sidecar)
    aliases = _alias_index(sidecar)
    names = [aliases.get(v, v) for v in variables] if variables else list(index)
    covered = [n for n in names if n in index]
    uncovered = [n for n in names if n not in index]

    problems = []
    for dim, op, param, choices in _requested_ops(**query):
        for name in covered:
            var = index[name]
            rule = resolve_rule(var)[dim]
            if op in rule.get("forbidden", set()) or op not in rule.get("allowed", set()):
                problems.append((name, var, dim, op, param, choices, rule))
    if problems:
        raise SemanticError(_refusal_message(datasource_id, problems, explicit=bool(variables)))

    coverage = COVERAGE_FULL if not uncovered else COVERAGE_PARTIAL
    fields: dict[str, Any] = {
        "semantic_coverage": coverage,
        "tier": TIER_GOVERNED if coverage == COVERAGE_FULL else TIER_UNGOVERNED,
        "units": {n: index[n]["units"] for n in covered},
    }
    if uncovered:
        fields["semantic_uncovered"] = uncovered
    return fields


_INTERP_OPS = frozenset({"nearest", "linear"})


def _refusal_message(datasource_id: str, problems: list, explicit: bool) -> str:
    lines = [
        f"Refused: this query asks for an aggregation that is not physically "
        f"valid for {datasource_id} (semantic catalogue). Nothing was run."
    ]
    # One line per (operation, dimension, parameter, kind): with no variables
    # named, a whole family of directions fails the same way.
    groups: dict[tuple, list] = {}
    for name, var, dim, op, param, choices, rule in problems:
        groups.setdefault((op, dim, param, var["kind"]), []).append(
            (name, var, choices, rule)
        )
    for (op, dim, param, kind), members in groups.items():
        name, var, choices, rule = members[0]
        names = list(dict.fromkeys(m[0] for m in members))
        why = _WHY.get(kind, "the catalogue forbids it").format(dim=dim, op=op)
        allowed = sorted(rule.get("allowed", set()))
        runnable = [o for o in allowed if o in choices]
        other = [o for o in allowed if o not in choices and o not in _INTERP_OPS]
        if len(names) == 1:
            subject = f"{name} ({var['long_name']}, {var['units']})"
        else:
            subject = ", ".join(names)
        line = f"- {op} over {dim} ({param}) on {subject}: {why}."
        if runnable:
            line += f" Allowed here: {param} in {runnable}."
        else:
            line += f" No {param} value is valid for {kind} variables over {dim}."
        if other:
            line += f" Also valid but not run by Datamesh: {other}"
            if "circular_mean" in other:
                line += (
                    " (fetch the values and compute a circular mean, or average "
                    "the vector components where the datasource has them)"
                )
            line += "."
        lines.append(line)
    if not explicit:
        lines.append(
            "No variables were named, so every variable was checked: pass "
            "`variables` without the ones listed above, or change the operation."
        )
    return "\n".join(lines)


def info_block(datasource_id: str, detail: str = "summary") -> dict[str, Any]:
    """The sidecar for get_datasource_info: compact in summary, whole in full."""
    sidecar = get_sidecar(datasource_id)
    if sidecar is None:
        return {"semantic_coverage": COVERAGE_NONE}
    if detail == "full":
        rules = {
            name: {d: sorted(r["allowed"]) for d, r in resolve_rule(var).items()}
            for name, var in variable_index(sidecar).items()
        }
        return {
            "semantic_coverage": COVERAGE_FULL,
            "semantic": {**sidecar, "allowed_aggregations": rules},
        }
    variables = {}
    for var in sidecar["variables"]:
        entry = {"units": var["units"], "kind": var["kind"]}
        for key in ("standard_name", "synonyms", "vertical_datum"):
            if var.get(key):
                entry[key] = var[key]
        if var.get("direction_convention"):
            dc = var["direction_convention"]
            entry["direction"] = f"{dc['sense']}, {dc['reference']}"
        if var.get("aggregation"):
            entry["aggregation"] = var["aggregation"]
        for name in [var["name"]] if "name" in var else var["names"]:
            variables[name] = entry
    kinds = {v["kind"] for v in sidecar["variables"]}
    semantic = {
        k: sidecar[k]
        for k in ("time_kind", "update_cadence", "cycles_utc", "forecast_horizon", "time_step", "caveats")
        if sidecar.get(k) is not None
    }
    semantic["variables"] = variables
    semantic["allowed_aggregations"] = {
        kind: {d: sorted(profiles()[kind][d]["allowed"]) for d in ("time", "space")}
        for kind in sorted(kinds)
    }
    return {"semantic_coverage": COVERAGE_FULL, "semantic": semantic}


def search_labels(datasource_id: str) -> list[str]:
    """Extra text search_catalog matches on: synonyms, long names and CF
    standard names from the sidecar."""
    sidecar = get_sidecar(datasource_id)
    if sidecar is None:
        return []
    labels: list[str] = []
    for var in sidecar["variables"]:
        labels += var.get("synonyms", [])
        labels.append(var["long_name"])
        if var.get("standard_name"):
            labels.append(var["standard_name"].replace("_", " "))
    return labels


def synonym_matches(
    terms: list[list[str]],
    word_forms: Callable[[str], tuple[str, ...]],
    words: Callable[[str], list[str]],
) -> list[str]:
    """IDs of sidecar datasources one of whose variable labels (synonyms,
    long name, CF name) holds every word of one of the alternatives in terms.
    word_forms/words are search_catalog's own normalisers, so matching is
    identical to its text_match signal."""
    out = []
    for ds_id in sorted(_bundle()["sidecars"]):
        for label in search_labels(ds_id):
            forms = {f for w in words(label) for f in word_forms(w)}
            if any(
                all(any(f in forms for f in word_forms(w)) for w in group)
                for group in terms
            ):
                out.append(ds_id)
                break
    return out


def is_forecast(datasource_id: str) -> bool:
    sidecar = get_sidecar(datasource_id)
    return bool(sidecar) and sidecar.get("time_kind") in ("forecast", "nowcast")
