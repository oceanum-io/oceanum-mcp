"""Deterministic reference answers (#46).

Every expected number is RECOMPUTED from Datamesh at build time, never typed
in: the reference fetches the raw series with the Datamesh SDK
(``oceanum.datamesh.Connector``) -- a path independent of the MCP server
under test -- and computes the statistic here, in plain Python, with one
definition per statistic.

Fetching is behind `Fetcher`, so tests (and a cached rebuild) can supply
series without the network.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol


@dataclass
class VariableMeta:
    name: str
    units: str | None
    standard_name: str | None = None
    long_name: str | None = None


@dataclass
class DatasourceMeta:
    id: str
    tstart: datetime | None
    tend: datetime | None
    variables: dict[str, VariableMeta] = field(default_factory=dict)


@dataclass
class Series:
    """One variable at one point over one period, missing values dropped."""

    values: list[float]
    units: str | None
    times: list[str] = field(default_factory=list)


class Fetcher(Protocol):
    def meta(self, datasource_id: str) -> DatasourceMeta: ...

    def series(
        self, datasource_id: str, variable: str, lon: float, lat: float, start: str, end: str
    ) -> Series: ...

    def pair(
        self, datasource_id: str, u: str, v: str, lon: float, lat: float, start: str, end: str
    ) -> tuple[Series, Series]:
        """Two variables from one query, keeping only steps where both are present."""
        ...


def point_feature(lon: float, lat: float) -> dict[str, Any]:
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]}, "properties": {}}


def point_query(datasource_id: str, variables: list[str], lon: float, lat: float, start: str, end: str) -> dict[str, Any]:
    """The Datamesh query for a nearest-cell point series: the same shape the
    MCP's `_build_query` sends, so the reference and the tools ask alike."""
    return {
        "datasource": datasource_id,
        "variables": variables,
        "timefilter": {"type": "range", "times": [start, end]},
        "geofilter": {"type": "feature", "geom": point_feature(lon, lat), "interp": "nearest"},
    }


class SdkFetcher:
    """Reads Datamesh with the SDK, DATAMESH_TOKEN from the environment."""

    def __init__(self, token: str | None = None):
        from oceanum.datamesh import Connector

        self._conn = Connector(token=token or os.environ.get("DATAMESH_TOKEN"))
        self._meta: dict[str, DatasourceMeta] = {}

    def meta(self, datasource_id: str) -> DatasourceMeta:
        if datasource_id not in self._meta:
            ds = self._conn.get_datasource(datasource_id)
            variables = {}
            for name, schema in (ds.variables or {}).items():
                attrs = (schema.get("attrs") if isinstance(schema, dict) else getattr(schema, "attrs", None)) or {}
                variables[name] = VariableMeta(
                    name=name,
                    units=attrs.get("units"),
                    standard_name=attrs.get("standard_name"),
                    long_name=attrs.get("long_name"),
                )
            self._meta[datasource_id] = DatasourceMeta(datasource_id, ds.tstart, ds.tend, variables)
        return self._meta[datasource_id]

    def series(self, datasource_id, variable, lon, lat, start, end) -> Series:
        return self._fetch(datasource_id, [variable], lon, lat, start, end)[0]

    def pair(self, datasource_id, u, v, lon, lat, start, end) -> tuple[Series, Series]:
        su, sv = self._fetch(datasource_id, [u, v], lon, lat, start, end)
        return su, sv

    def _fetch(self, datasource_id, variables, lon, lat, start, end) -> list[Series]:
        data = self._conn.query(point_query(datasource_id, variables, lon, lat, start, end))
        arrays = [data[v] for v in variables]
        columns = [[float(x) for x in a.values.ravel()] for a in arrays]
        times = [str(t)[:19] for t in arrays[0]["time"].values.ravel()] if "time" in arrays[0].coords else []
        # Keep a step only where every variable has a value, so paired series
        # stay aligned.
        keep = [i for i in range(len(columns[0])) if all(not math.isnan(c[i]) for c in columns)]
        return [
            Series(
                values=[c[i] for i in keep],
                units=a.attrs.get("units"),
                times=[times[i] for i in keep] if times else [],
            )
            for a, c in zip(arrays, columns)
        ]


# --- statistics: one definition each ------------------------------------------


def quantile(values: list[float], q: float) -> float:
    """Linear interpolation between order statistics (numpy's default)."""
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def stat(values: list[float], name: str) -> float:
    if not values:
        raise ValueError("no values")
    if name == "max":
        return max(values)
    if name == "min":
        return min(values)
    if name == "mean":
        return sum(values) / len(values)
    if name.startswith("p") and name[1:].isdigit():
        return quantile(values, int(name[1:]) / 100)
    raise ValueError(f"unknown statistic {name!r}")


def circular_mean(degrees: list[float]) -> float:
    """Mean direction in [0, 360) from unit vectors."""
    if not degrees:
        raise ValueError("no values")
    s = sum(math.sin(math.radians(d)) for d in degrees)
    c = sum(math.cos(math.radians(d)) for d in degrees)
    if abs(s) < 1e-9 and abs(c) < 1e-9:
        raise ValueError("directions cancel: no mean direction")
    return math.degrees(math.atan2(s, c)) % 360


def magnitude(u: list[float], v: list[float]) -> list[float]:
    if len(u) != len(v):
        raise ValueError("components differ in length")
    return [math.hypot(a, b) for a, b in zip(u, v)]


def compute(op: dict[str, Any], series: list[Series]) -> dict[str, Any]:
    """The answer to a task from its reference queries' series, in the
    attempt-answer shape (benchmark/score.py). `series` follows the task's
    `reference.queries` order, one Series per variable per query.

    The builder computes expected values inline; a test holds the two equal,
    so the replay oracle and the reference cannot drift apart.
    """
    from benchmark import units as U

    kind = op["op"]
    if kind == "clarify":
        return {"clarify": "ambiguous by construction (oracle)"}
    if kind == "exceeds":
        return {"exceeded": any(x > op["threshold"] for x in series[0].values)}
    if kind == "stat":
        value = stat(series[0].values, op["stat"])
    elif kind == "pooled_stat":
        value = stat([x for s in series for x in s.values], op["stat"])
    elif kind == "mean_difference":
        value = stat(series[0].values, "mean") - stat(series[1].values, "mean")
    elif kind == "circular_mean":
        value = circular_mean([(d + op["offset"]) % 360 for d in series[0].values])
    elif kind == "magnitude_stat":
        value = stat(magnitude(series[0].values, series[1].values), op["stat"])
    else:
        raise ValueError(f"unknown op {kind!r}")
    units = op["units"]
    if op.get("convert_to"):
        value, units = U.convert(value, units, op["convert_to"]), op["convert_to"]
    return {"values": {op["key"]: {"value": value, "units": units}}}
