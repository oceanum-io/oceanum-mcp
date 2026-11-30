"""Generic semantic layer: what each variable means, from Datamesh metadata (#49).

Every Datamesh datasource record carries, per variable, a `standard_name`,
`units` and `long_name`. This module classifies each variable into a KIND from
those alone -- no per-datasource configuration -- and holds the one table of
which aggregations each kind allows. The query tools use it to refuse a
physically invalid aggregation (a summed wave height, an arithmetic mean of a
direction) before anything runs, and to label every result.

Datamesh metadata is not always clean CF: names such as
`sea_surface_wave_peak_direction`, `tidal_elevation_timeseries` or
`..._partition_0` are not in the CF table. So matching is on name TOKENS and
units, not on exact CF names. A variable nothing matches stays unclassified
and keeps today's behaviour.

Response contract (shared with oceanum-ai#132/#133, oceanum-chat#69 and
EIDOS EID-237; defined here first, so later work links back to this module
and the README's "Answer tier and semantic coverage" section):

``semantic_coverage``
    ``"full"``: every variable in the response was classified. ``"partial"``:
    some were not (listed in ``semantic_unclassified``). ``"none"``: none was,
    or the datasource's metadata could not be read.
``tier``
    ``"governed"``: coverage is full and the request's aggregations were
    checked and passed. ``"ungoverned"``: anything else. (oceanum-ai adds a
    third tier, ``free_form``, for sandbox code; this server never emits it.)
``units``
    ``{variable: UDUNITS string}`` for the variables in the response, from
    the datasource metadata, else from the data's own ``units`` attributes.
``cycle_time``
    Forecast and nowcast datasources only: ISO 8601 time of the forecast
    cycle the values come from, or ``null`` with ``cycle_time_note`` when
    Datamesh does not report it.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from typing import Any

COVERAGE_FULL, COVERAGE_PARTIAL, COVERAGE_NONE = "full", "partial", "none"
TIER_GOVERNED, TIER_UNGOVERNED = "governed", "ungoverned"

STATE = "state"
DIRECTION = "direction"
VECTOR = "vector_component"
ACCUMULATED = "accumulated"
MASK = "mask"
KINDS = (STATE, DIRECTION, VECTOR, ACCUMULATED, MASK)

# Ops this server can ask Datamesh to run, per query parameter.
DATAMESH_AGGREGATE_OPS = ("mean", "min", "max", "std", "sum")
DATAMESH_RESAMPLE_OPS = ("mean", "nearest", "linear")
DATAMESH_INTERP_OPS = ("nearest", "linear")

# THE rule table: per kind and dimension, the Datamesh operations allowed.
# Anything not listed is refused. `time` covers aggregate_operations with
# aggregate_temporal and time_resample; `space` covers aggregate_operations
# with aggregate_spatial and geofilter_interp.
_ALL = {"mean", "min", "max", "std", "nearest", "linear"}
RULES: dict[str, dict[str, frozenset[str]]] = {
    # Intensive quantities: averages and extremes are meaningful, a sum is not
    # (Hs summed over time has no physical meaning).
    STATE: {"time": frozenset(_ALL), "space": frozenset(_ALL)},
    # Angles on a circle: an arithmetic mean of 350 and 10 is 180, not 0, and
    # linear interpolation wraps wrongly across north. Extremes and spreads of
    # raw angles mean nothing. Only nearest-neighbour selection is safe; a
    # circular mean is valid but not a Datamesh operation.
    DIRECTION: {"time": frozenset({"nearest"}), "space": frozenset({"nearest"})},
    # Cartesian components: component means give the vector mean.
    VECTOR: {"time": frozenset(_ALL), "space": frozenset(_ALL)},
    # Amounts accumulated over time (precipitation depth): summing over time
    # is valid, summing a depth over grid cells is not.
    ACCUMULATED: {"time": frozenset(_ALL | {"sum"}), "space": frozenset(_ALL)},
    # Binary or categorical flags: min/max act as all/any, mean is a fraction.
    MASK: {
        "time": frozenset({"min", "max", "mean", "nearest"}),
        "space": frozenset({"min", "max", "mean", "nearest"}),
    },
}

# Valid for a kind but not something Datamesh runs; named in refusals.
OFF_DATAMESH = {DIRECTION: ("circular mean",)}

_WHY = {
    STATE: "it is a state variable, so a {op} over {dim} has no physical meaning",
    DIRECTION: (
        "it is a direction (degrees on a circle): a {op} over {dim} wraps wrongly "
        "across north (350 and 10 average to 180, not 0)"
    ),
    VECTOR: "it is a vector component, so a {op} over {dim} has no physical meaning",
    ACCUMULATED: "it is an accumulated amount, so a {op} over {dim} double counts",
    MASK: "it is a mask or flag, so a {op} over {dim} has no meaning",
}

_TOKEN = re.compile(r"[a-z0-9]+")
_ACCUMULATING = {"precipitation", "rainfall", "snowfall", "runoff", "evaporation"}
_RATE_UNIT = re.compile(r"(\bs-1\b|/s\b|\bs\^-1\b|per second|hr-1|h-1|day-1)")


class SemanticError(ValueError):
    """A request the rule table refuses. Raised as a ToolError by the tools."""


def _tokens(text: Any) -> list[str]:
    return _TOKEN.findall(str(text or "").lower())


def classify(attrs: Mapping[str, Any]) -> str | None:
    """The kind of a variable from its standard_name, long_name and units.

    None when nothing identifies it: no names and no units, so no rule can
    honestly be applied.
    """
    standard = str(attrs.get("standard_name") or "").lower()
    long_name = str(attrs.get("long_name") or "").lower()
    units = str(attrs.get("units") or "").strip().lower()
    tokens = set(_tokens(standard)) | set(_tokens(long_name))
    if not (standard or long_name or units):
        return None
    if (
        standard in ("land_binary_mask", "status map")
        or standard.endswith(("_mask", "_flag", "_flags"))
        or {"mask", "flag", "status"} & set(_tokens(standard))
        or "status map" in long_name
    ):
        return MASK
    # "directional spread" tokenises to "directional", so it stays a state.
    if "direction" in tokens:
        return DIRECTION
    if {"eastward", "northward"} & tokens:
        return VECTOR
    if (
        standard.endswith("_amount")
        or {"accumulated", "accumulation"} & tokens
        or (_ACCUMULATING & tokens and units and not _RATE_UNIT.search(units))
    ):
        return ACCUMULATED
    if standard or units:
        return STATE
    return None


def variable_attrs(record: Any) -> dict[str, dict[str, Any]] | None:
    """{variable: attrs} from a datasource record, or None if it has none.

    Reads `record.variables` the way the server's other helpers do: each
    entry a schema dict carrying `attrs`.
    """
    variables = getattr(record, "variables", None)
    if not isinstance(variables, Mapping) or not variables:
        return None
    out: dict[str, dict[str, Any]] = {}
    for name, schema in variables.items():
        attrs = schema.get("attrs") if isinstance(schema, Mapping) else None
        out[str(name)] = dict(attrs) if isinstance(attrs, Mapping) else {}
    return out


def kinds_of(record: Any) -> dict[str, str | None] | None:
    attrs = variable_attrs(record)
    if attrs is None:
        return None
    return {name: classify(a) for name, a in attrs.items()}


def is_forecast(record: Any) -> bool:
    """Whether a datasource is a forecast or nowcast, from its tags and id."""
    words = set(_tokens(getattr(record, "id", "")))
    for field in ("tags", "labels"):
        value = getattr(record, field, None)
        if isinstance(value, (list, tuple)):
            for item in value:
                words |= set(_tokens(item))
    return bool({"forecast", "nowcast"} & words)


def _requested_ops(
    *,
    aggregate_operations: Iterable[str] | None = None,
    aggregate_spatial: bool = True,
    aggregate_temporal: bool = True,
    time_resolution: str | None = None,
    time_resample: str | None = None,
    geofilter_feature: Any = None,
    geofilter_interp: str | None = None,
) -> list[tuple[str, str, str, tuple[str, ...]]]:
    """(dim, op, parameter, values that parameter can take) for every
    reduction or interpolation the query asks Datamesh for."""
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


def needs_check(**query: Any) -> bool:
    """Whether the query asks for any operation the rule table governs."""
    return bool(_requested_ops(**query))


def _standard_name_aliases(attrs: dict[str, dict[str, Any]]) -> dict[str, str]:
    seen: dict[str, list[str]] = {}
    for name, a in attrs.items():
        if a.get("standard_name"):
            seen.setdefault(str(a["standard_name"]), []).append(name)
    return {sn: names[0] for sn, names in seen.items() if len(names) == 1}


def check_query(
    datasource_id: str,
    record: Any,
    variables: list[str] | None,
    **query: Any,
) -> dict[str, Any]:
    """Validate a query's operations against the rule table.

    Returns the semantic fields for the response (see the module docstring).
    Raises SemanticError, naming the allowed alternatives, when an operation
    is refused for a requested variable (every variable when none are named).
    Without readable metadata the query passes with coverage "none".
    """
    attrs = variable_attrs(record) if record is not None else None
    if attrs is None:
        return {"semantic_coverage": COVERAGE_NONE, "tier": TIER_UNGOVERNED}
    aliases = _standard_name_aliases(attrs)
    if variables:
        names = [aliases.get(v, v) for v in variables]
        names = [n for n in names if n in attrs]  # unknown: Datamesh reports it
    else:
        names = list(attrs)
    kinds = {n: classify(attrs[n]) for n in names}
    classified = [n for n in names if kinds[n]]
    unclassified = [n for n in names if not kinds[n]]

    problems = []
    for dim, op, param, choices in _requested_ops(**query):
        for name in classified:
            if op not in RULES[kinds[name]][dim]:  # type: ignore[index]
                problems.append((name, kinds[name], dim, op, param, choices, attrs[name]))
    if problems:
        raise SemanticError(refusal_message(datasource_id, problems, bool(variables)))

    if not names or not classified:
        coverage = COVERAGE_NONE
    elif unclassified:
        coverage = COVERAGE_PARTIAL
    else:
        coverage = COVERAGE_FULL
    fields: dict[str, Any] = {
        "semantic_coverage": coverage,
        "tier": TIER_GOVERNED if coverage == COVERAGE_FULL else TIER_UNGOVERNED,
    }
    units = {n: str(attrs[n]["units"]) for n in names if attrs[n].get("units")}
    if units:
        fields["units"] = units
    if unclassified:
        fields["semantic_unclassified"] = unclassified
    return fields


def refusal_message(datasource_id: str, problems: list, explicit: bool) -> str:
    lines = [
        "Refused: this query asks for an operation that is not physically valid "
        f"for some of {datasource_id}'s variables. Nothing was run."
    ]
    # One line per (operation, dimension, parameter, kind): with no variables
    # named, a whole family of directions fails the same way.
    groups: dict[tuple, list] = {}
    for name, kind, dim, op, param, choices, attrs in problems:
        groups.setdefault((op, dim, param, kind), []).append((name, choices, attrs))
    for (op, dim, param, kind), members in groups.items():
        name, choices, attrs = members[0]
        names = list(dict.fromkeys(m[0] for m in members))
        if len(names) == 1:
            label = attrs.get("long_name") or attrs.get("standard_name") or ""
            units = attrs.get("units")
            detail = ", ".join(str(x) for x in (label, units) if x)
            subject = f"{name} ({detail})" if detail else name
        else:
            subject = ", ".join(names)
        why = _WHY[kind].format(op=op, dim=dim)
        runnable = sorted(o for o in RULES[kind][dim] if o in choices)
        line = f"- {op} over {dim} ({param}) on {subject}: {why}."
        if runnable:
            line += f" Allowed here: {param} in {runnable}."
        else:
            line += f" No {param} value is valid for {kind} variables over {dim}."
        for extra in OFF_DATAMESH.get(kind, ()):
            line += (
                f" A {extra} is valid but not a Datamesh operation: fetch the "
                "values and compute it, or average the vector components where "
                "the datasource has them."
            )
        lines.append(line)
    if not explicit:
        lines.append(
            "No variables were named, so every variable was checked: pass "
            "`variables` without the ones listed above, or change the operation."
        )
    return "\n".join(lines)


def info_block(record: Any) -> dict[str, Any]:
    """Each variable's kind, grouped by kind, for get_datasource_info.

    Kept small -- variable names once each -- because the summary view has a
    size budget; the rule table itself is in the tool descriptions and every
    refusal names the allowed values. Empty when the record has no variable
    metadata.
    """
    kinds = kinds_of(record)
    if not kinds:
        return {}
    grouped: dict[str, list[str]] = {}
    unclassified: list[str] = []
    for name, kind in kinds.items():
        if kind:
            grouped.setdefault(kind, []).append(name)
        else:
            unclassified.append(name)
    if not grouped:
        coverage = COVERAGE_NONE
    elif unclassified:
        coverage = COVERAGE_PARTIAL
    else:
        coverage = COVERAGE_FULL
    block: dict[str, Any] = {"semantic_coverage": coverage, "semantic": {"kinds": grouped}}
    if unclassified:
        block["semantic"]["unclassified"] = unclassified
    return block


# --- per-caller metadata cache ------------------------------------------------
#
# The check needs the datasource record; fetching it on every query would add
# a gateway round trip. Cached per credential (never shared between callers:
# metadata is access-controlled) for a bounded time, so a revoked share or a
# changed schema is picked up within the TTL.

CACHE_TTL_S = 600.0
CACHE_MAX = 256


class _RecordCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, str], tuple[float, Any]] = OrderedDict()

    @staticmethod
    def _key(credential: str, datasource_id: str) -> tuple[str, str]:
        return hashlib.sha256(credential.encode()).hexdigest(), datasource_id

    def get(self, credential: str, datasource_id: str) -> Any:
        key = self._key(credential, datasource_id)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            stored, record = entry
            if time.monotonic() - stored > CACHE_TTL_S:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return record

    def put(self, credential: str, datasource_id: str, record: Any) -> None:
        if variable_attrs(record) is None:
            return  # nothing worth keeping
        key = self._key(credential, datasource_id)
        with self._lock:
            self._entries[key] = (time.monotonic(), record)
            self._entries.move_to_end(key)
            while len(self._entries) > CACHE_MAX:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


record_cache = _RecordCache()
