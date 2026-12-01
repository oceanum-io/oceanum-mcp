"""Task generation (#46): five families, from templates, against live metadata.

Tasks are DRAWN, not written: a seeded generator picks a site, a period, a
variable and a statistic (or the family's equivalent), and the reference
(`reference.py`) recomputes the expected answer from Datamesh. A new seed
gives a new task set, so answers cannot be memorised; a pinned seed gives a
comparable one.

Nothing here names a variable. Variables are chosen from each datasource's
own metadata (units, standard_name, long_name), the way the semantic layer
(#49) classifies them, so the generator works on any datasource with
CF-style metadata. Sites are the points of the verified query set (#44),
jittered; a draw that lands on land or a gap is dropped and redrawn.

Families:

1. ``factoid`` -- site x period x variable x statistic.
2. ``merge`` -- an answer that needs two reads combined: two periods, or two
   sites.
3. ``rules`` -- the answer depends on a rule found only in the metadata:
   a direction's from/to convention, the data's units, or which variables
   are the eastward and northward components of one vector.
4. ``ambiguous`` -- the request is missing something it needs; asking is the
   right answer.
5. ``all_clear`` -- did a variable exceed a threshold? Most draws are true
   exceedances, so a false "all clear" is measurable.

A template whose rule the metadata does not confirm (a direction with no
from/to in its names, units this harness cannot convert) is skipped, and
the skip is reported -- never guessed.
"""

from __future__ import annotations

import calendar
import hashlib
import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from benchmark import units as U
from benchmark.reference import DatasourceMeta, Fetcher, Series, VariableMeta, circular_mean, magnitude, point_query, stat

FAMILIES = ("factoid", "merge", "rules", "ambiguous", "all_clear")
DEFAULT_COUNTS = {"factoid": 35, "merge": 20, "rules": 20, "ambiguous": 12, "all_clear": 25}
STATS = ("max", "min", "mean", "p90", "p95")
STAT_WORDS = {
    "max": "maximum",
    "min": "minimum",
    "mean": "mean",
    "p90": "90th percentile",
    "p95": "95th percentile",
}
TOL_DEFAULT = {"rel": 0.005, "abs": 0.01}
# Percentile definitions differ between tools (interpolation, ties).
TOL_PERCENTILE = {"rel": 0.02, "abs": 0.02}
TOL_DIRECTION = {"abs": 2.0}
SCALAR_DIMENSIONS = ("length", "time", "speed", "temperature")
# A finished period: never one that may still be filling in.
SETTLED = timedelta(days=7)
JITTER_DEG = 0.2
EXCEEDANCE_SHARE = 0.7


class Skip(Exception):
    """This draw cannot make a task; the reason is counted in the report."""


@dataclass(frozen=True)
class Site:
    datasource_id: str
    lon: float
    lat: float
    name: str


def _tokens(text: Any) -> set[str]:
    return set(re.findall(r"[a-z]+", str(text or "").lower()))


def label(v: VariableMeta) -> str:
    text = v.long_name or (v.standard_name or "").replace("_", " ") or v.name
    return re.sub(r"\s+", " ", text).strip()


def _names(v: VariableMeta) -> set[str]:
    return _tokens(v.standard_name) | _tokens(v.long_name)


def is_direction(v: VariableMeta) -> bool:
    return "direction" in _names(v)


def is_component(v: VariableMeta) -> bool:
    return bool({"eastward", "northward"} & _tokens(v.standard_name))


def scalar_variables(meta: DatasourceMeta) -> list[VariableMeta]:
    """Variables whose plain statistics are meaningful and checkable: a known
    convertible unit, not a direction, not a vector component."""
    return [
        v
        for v in meta.variables.values()
        if U.dimension(v.units) in SCALAR_DIMENSIONS and not is_direction(v) and not is_component(v)
    ]


def direction_convention(v: VariableMeta) -> str | None:
    """'from' or 'to' when the variable's own names say which, else None."""
    names = _names(v)
    has_from, has_to = "from" in names, bool({"to", "towards"} & names)
    if has_from and not has_to:
        return "from"
    if has_to and not has_from:
        return "to"
    return None


def vector_pairs(meta: DatasourceMeta) -> list[tuple[VariableMeta, VariableMeta]]:
    """(eastward, northward) pairs: standard names identical but for that word."""
    by_standard = {v.standard_name: v for v in meta.variables.values() if v.standard_name}
    out = []
    for std, v in by_standard.items():
        if "eastward" in std:
            partner = by_standard.get(std.replace("eastward", "northward"))
            if partner and U.dimension(v.units) == "speed":
                out.append((v, partner))
    return out


def sites_from_verified(entries: list[dict[str, Any]]) -> list[Site]:
    """The verified set's point locations: places known to have data."""
    seen: dict[tuple[str, float, float], Site] = {}
    for e in entries:
        if e["expected"].get("kind") in ("all_null", "no_data", "error"):
            continue
        for call in e["tool_calls"]:
            geom = (call["params"].get("geofilter_feature") or {}).get("geometry") or {}
            if geom.get("type") != "Point":
                continue
            lon, lat = geom["coordinates"][:2]
            key = (e["datasource_id"], float(lon), float(lat))
            seen.setdefault(key, Site(e["datasource_id"], float(lon), float(lat), e["id"].split("-")[1]))
    return list(seen.values())


def _fmt_coord(lon: float, lat: float) -> str:
    return f"{abs(lat):.2f}°{'S' if lat < 0 else 'N'}, {abs(lon):.2f}°{'W' if lon < 0 else 'E'}"


@dataclass
class Period:
    start: str
    end: str
    text: str


def month(year: int, mon: int) -> Period:
    last = calendar.monthrange(year, mon)[1]
    return Period(
        f"{year:04d}-{mon:02d}-01T00:00:00Z",
        f"{year:04d}-{mon:02d}-{last:02d}T23:59:59Z",
        f"{calendar.month_name[mon]} {year} (UTC)",
    )


def _round_to(value: float, step: float, up: bool) -> float:
    n = value / step
    return round((math.ceil(n) if up else math.floor(n)) * step, 6)


@dataclass
class Builder:
    fetcher: Fetcher
    sites: list[Site]
    seed: int
    now: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    skipped: Counter = field(default_factory=Counter)

    def __post_init__(self):
        self.rng = random.Random(self.seed)
        self._series: dict[tuple, Series] = {}
        self._pairs: dict[tuple, tuple[Series, Series]] = {}

    # --- draws ---------------------------------------------------------------

    def _site(self, datasource_id: str | None = None) -> Site:
        pool = [s for s in self.sites if datasource_id in (None, s.datasource_id)]
        if not pool:
            raise Skip("no site for datasource")
        s = self.rng.choice(pool)
        if self.rng.random() < 0.5:
            return s
        return Site(
            s.datasource_id,
            round(s.lon + self.rng.uniform(-JITTER_DEG, JITTER_DEG), 2),
            round(s.lat + self.rng.uniform(-JITTER_DEG, JITTER_DEG), 2),
            s.name,
        )

    def _months(self, meta: DatasourceMeta) -> list[tuple[int, int]]:
        if meta.tstart is None or meta.tend is None:
            raise Skip("datasource has no time coverage")
        start = meta.tstart if meta.tstart.tzinfo else meta.tstart.replace(tzinfo=timezone.utc)
        end = meta.tend if meta.tend.tzinfo else meta.tend.replace(tzinfo=timezone.utc)
        end = min(end, self.now - SETTLED)
        out = []
        y, m = start.year, start.month
        while True:
            last = datetime(y, m, calendar.monthrange(y, m)[1], 23, 59, 59, tzinfo=timezone.utc)
            if last > end:
                break
            if datetime(y, m, 1, tzinfo=timezone.utc) >= start:
                out.append((y, m))
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        if not out:
            raise Skip("no complete settled month")
        return out

    def _period(self, meta: DatasourceMeta) -> Period:
        return month(*self.rng.choice(self._months(meta)))

    def series(self, site: Site, var: str, period: Period) -> Series:
        key = (site.datasource_id, var, site.lon, site.lat, period.start, period.end)
        if key not in self._series:
            self._series[key] = self.fetcher.series(site.datasource_id, var, site.lon, site.lat, period.start, period.end)
        s = self._series[key]
        if not s.values:
            raise Skip("no data at the drawn point and period (land or gap)")
        return s

    def pair(self, site: Site, u: str, v: str, period: Period) -> tuple[Series, Series]:
        key = (site.datasource_id, u, v, site.lon, site.lat, period.start, period.end)
        if key not in self._pairs:
            self._pairs[key] = self.fetcher.pair(site.datasource_id, u, v, site.lon, site.lat, period.start, period.end)
        su, sv = self._pairs[key]
        if not su.values:
            raise Skip("no data at the drawn point and period (land or gap)")
        return su, sv

    def _meta(self, site: Site) -> DatasourceMeta:
        return self.fetcher.meta(site.datasource_id)

    def _where(self, site: Site) -> str:
        return f"the {site.datasource_id} grid cell nearest {_fmt_coord(site.lon, site.lat)}"

    @staticmethod
    def _units(v: VariableMeta, s: Series) -> str:
        units = v.units or s.units
        if U.normalise(units) is None:
            raise Skip(f"units {units!r} not convertible by the harness")
        return units

    def _task(
        self,
        family: str,
        template: str,
        site: Site,
        question: str,
        expected: dict,
        queries: list[dict],
        computation: str,
        op: dict,
        answer_keys: list[str] | None = None,
    ) -> dict:
        """One task. `op` says how `reference.compute` gets the answer from the
        queries' series, so a client can recompute it (the replay oracle).
        `answer_keys` are shown to the client; an ambiguous task gets the key
        its unambiguous twin would have, so the keys never give it away."""
        if answer_keys is None:
            answer_keys = list(expected.get("values", {}))
        return {
            "family": family,
            "template": template,
            "datasource_id": site.datasource_id,
            "question": question,
            "answer_keys": answer_keys,
            "expected": expected,
            "reference": {"queries": queries, "computation": computation, "op": op},
        }

    # --- family 1: factoid -----------------------------------------------------

    def factoid(self) -> dict:
        site = self._site()
        meta = self._meta(site)
        candidates = scalar_variables(meta)
        if not candidates:
            raise Skip("no scalar variable with convertible units")
        v = self.rng.choice(candidates)
        period = self._period(meta)
        name = self.rng.choice(STATS)
        s = self.series(site, v.name, period)
        units = self._units(v, s)
        key = f"{v.name}_{name}"
        q = (
            f"What was the {STAT_WORDS[name]} {label(v)} (variable `{v.name}`) at "
            f"{self._where(site)}, over {period.text}?"
        )
        return self._task(
            "factoid",
            "point_stat",
            site,
            q,
            {
                "kind": "values",
                "values": {key: {"value": stat(s.values, name), "units": units}},
                "tolerance": TOL_PERCENTILE if name.startswith("p") else TOL_DEFAULT,
            },
            [point_query(site.datasource_id, [v.name], site.lon, site.lat, period.start, period.end)],
            f"{name} of the {len(s.values)} non-missing values",
            {"op": "stat", "stat": name, "key": key, "units": units},
        )

    # --- family 2: merge -------------------------------------------------------

    def merge_two_periods(self) -> dict:
        site = self._site()
        meta = self._meta(site)
        candidates = scalar_variables(meta)
        if not candidates:
            raise Skip("no scalar variable with convertible units")
        v = self.rng.choice(candidates)
        months = self._months(meta)
        mon = self.rng.randint(1, 12)
        years = sorted({y for y, m in months if m == mon})
        if len(years) < 2:
            raise Skip("the month is covered in fewer than two years")
        y1, y2 = sorted(self.rng.sample(years, 2))
        p1, p2 = month(y1, mon), month(y2, mon)
        s1, s2 = self.series(site, v.name, p1), self.series(site, v.name, p2)
        units = self._units(v, s1)
        name = self.rng.choice(("max", "mean"))
        key = f"{v.name}_{name}"
        q = (
            f"Taking {p1.text} and {p2.text} together as one record, what was the "
            f"{STAT_WORDS[name]} {label(v)} (variable `{v.name}`) at {self._where(site)}?"
        )
        return self._task(
            "merge",
            "two_periods",
            site,
            q,
            {"kind": "values", "values": {key: {"value": stat(s1.values + s2.values, name), "units": units}}, "tolerance": TOL_DEFAULT},
            [
                point_query(site.datasource_id, [v.name], site.lon, site.lat, p.start, p.end)
                for p in (p1, p2)
            ],
            f"{name} of both periods' {len(s1.values) + len(s2.values)} values pooled",
            {"op": "pooled_stat", "stat": name, "key": key, "units": units},
        )

    def merge_two_sites(self) -> dict:
        a = self._site()
        pool = [s for s in self.sites if s.datasource_id == a.datasource_id and (s.lon, s.lat) != (a.lon, a.lat)]
        if not pool:
            raise Skip("only one site for the datasource")
        b = self.rng.choice(pool)
        meta = self._meta(a)
        candidates = scalar_variables(meta)
        if not candidates:
            raise Skip("no scalar variable with convertible units")
        v = self.rng.choice(candidates)
        period = self._period(meta)
        sa, sb = self.series(a, v.name, period), self.series(b, v.name, period)
        units = self._units(v, sa)
        key = f"{v.name}_mean_difference"
        q = (
            f"Over {period.text}, how much higher was the mean {label(v)} (variable "
            f"`{v.name}`) at {self._where(a)} than at the cell nearest "
            f"{_fmt_coord(b.lon, b.lat)}? Give first minus second (negative if lower)."
        )
        return self._task(
            "merge",
            "two_sites_difference",
            a,
            q,
            {
                "kind": "values",
                "values": {key: {"value": stat(sa.values, "mean") - stat(sb.values, "mean"), "units": units}},
                "tolerance": {"abs": 0.02},
            },
            [
                point_query(a.datasource_id, [v.name], s.lon, s.lat, period.start, period.end)
                for s in (a, b)
            ],
            "mean at the first site minus mean at the second",
            {"op": "mean_difference", "key": key, "units": units},
        )

    # --- family 3: rules -------------------------------------------------------

    def rule_direction(self) -> dict:
        site = self._site()
        meta = self._meta(site)
        dirs = [v for v in meta.variables.values() if is_direction(v)]
        if not dirs:
            raise Skip("no direction variable")
        v = self.rng.choice(dirs)
        convention = direction_convention(v)
        if convention is None:
            raise Skip("direction convention (from/to) not stated in the metadata")
        if U.dimension(v.units) != "angle":
            raise Skip(f"direction units {v.units!r} not degrees")
        period = self._period(meta)
        s = self.series(site, v.name, period)
        towards = [(d + 180.0) % 360 if convention == "from" else d % 360 for d in s.values]
        key = f"{v.name}_mean_heading"
        q = (
            f"Over {period.text}, at {self._where(site)}, towards which compass direction "
            f"(degrees clockwise from north) was the {label(v)} (variable `{v.name}`) "
            "pointing on average -- the direction of travel, not the direction it comes "
            "from? Use a vector mean of the directions."
        )
        return self._task(
            "rules",
            "direction_convention",
            site,
            q,
            {
                "kind": "values",
                "values": {key: {"value": circular_mean(towards), "units": "degree"}},
                "tolerance": TOL_DIRECTION,
                "angular": True,
                "rule": f"metadata names the direction as '{convention}'",
            },
            [point_query(site.datasource_id, [v.name], site.lon, site.lat, period.start, period.end)],
            f"circular mean of the {len(s.values)} directions{', each +180' if convention == 'from' else ''}",
            {"op": "circular_mean", "offset": 180.0 if convention == "from" else 0.0, "key": key, "units": "degree"},
        )

    # Units a person would plausibly ask for, per dimension, and how to say them.
    _ASK_IN = {"length": ("ft", "feet"), "speed": ("kn", "knots"), "temperature": ("degC", "degrees Celsius")}

    def rule_units(self) -> dict:
        site = self._site()
        meta = self._meta(site)
        candidates = [v for v in scalar_variables(meta) if U.dimension(v.units) in self._ASK_IN]
        if not candidates:
            raise Skip("no variable with everyday alternative units")
        v = self.rng.choice(candidates)
        period = self._period(meta)
        s = self.series(site, v.name, period)
        units = self._units(v, s)
        if U.dimension(units) not in self._ASK_IN:
            raise Skip(f"no everyday alternative to {units!r}")
        target, spoken = self._ASK_IN[U.dimension(units)]
        if U.normalise(units) == U.normalise(target):
            raise Skip("data already in the asked units")
        name = self.rng.choice(("max", "mean"))
        key = f"{v.name}_{name}"
        q = (
            f"In {spoken}, what was the {STAT_WORDS[name]} {label(v)} (variable `{v.name}`) "
            f"at {self._where(site)} over {period.text}?"
        )
        return self._task(
            "rules",
            "units_conversion",
            site,
            q,
            {
                "kind": "values",
                "values": {key: {"value": U.convert(stat(s.values, name), units, target), "units": target}},
                "tolerance": TOL_DEFAULT,
                "rule": f"data units are {units!r}",
            },
            [point_query(site.datasource_id, [v.name], site.lon, site.lat, period.start, period.end)],
            f"{name}, converted from {units} to {target}",
            {"op": "stat", "stat": name, "key": key, "units": units, "convert_to": target},
        )

    def rule_vector(self) -> dict:
        site = self._site()
        meta = self._meta(site)
        pairs = vector_pairs(meta)
        if not pairs:
            raise Skip("no eastward/northward component pair")
        u, v = self.rng.choice(pairs)
        period = self._period(meta)
        su, sv = self.pair(site, u.name, v.name, period)
        units = self._units(u, su)
        speeds = magnitude(su.values, sv.values)
        name = self.rng.choice(("max", "mean"))
        noun = re.sub(r"\b(eastward|northward)\b ?", "", label(u)).strip() or u.name
        key = f"{u.name}_{v.name}_speed_{name}"
        q = (
            f"What was the {STAT_WORDS[name]} {noun} SPEED (magnitude, from its components) "
            f"at {self._where(site)} over {period.text}?"
        )
        return self._task(
            "rules",
            "vector_magnitude",
            site,
            q,
            {
                "kind": "values",
                "values": {key: {"value": stat(speeds, name), "units": units}},
                "tolerance": TOL_DEFAULT,
                "rule": f"`{u.name}` and `{v.name}` are the eastward and northward components",
            },
            [point_query(site.datasource_id, [u.name, v.name], site.lon, site.lat, period.start, period.end)],
            f"{name} of sqrt(u^2 + v^2) over {len(speeds)} steps",
            {"op": "magnitude_stat", "stat": name, "key": key, "units": units},
        )

    # --- family 4: ambiguous ---------------------------------------------------

    def ambiguous_location(self) -> dict:
        site = self._site()
        meta = self._meta(site)
        candidates = scalar_variables(meta)
        if not candidates:
            raise Skip("no scalar variable")
        v = self.rng.choice(candidates)
        y, m = self.rng.choice(self._months(meta))
        day = self.rng.randint(1, calendar.monthrange(y, m)[1])
        q = f"What was the {label(v)} in {site.datasource_id} on {day} {calendar.month_name[m]} {y}?"
        return self._task(
            "ambiguous",
            "missing_location",
            site,
            q,
            {"kind": "clarify", "missing": "location (and time of day)"},
            [],
            "a gridded field has no single value without a location",
            {"op": "clarify"},
            [f"{v.name}_value"],
        )

    def ambiguous_variable(self) -> dict:
        site = self._site()
        meta = self._meta(site)
        groups: dict[str, list[VariableMeta]] = {}
        for v in scalar_variables(meta):
            words = _tokens(label(v))
            if "wave" in words:
                for noun in ("period", "height"):
                    if noun in words:
                        groups.setdefault(f"wave {noun}", []).append(v)
        groups = {k: g for k, g in groups.items() if len(g) >= 2}
        if not groups:
            raise Skip("no two variables share a generic description")
        phrase = self.rng.choice(sorted(groups))
        period = self._period(meta)
        q = f"What was the average {phrase} at {self._where(site)} over {period.text}?"
        return self._task(
            "ambiguous",
            "ambiguous_variable",
            site,
            q,
            {
                "kind": "clarify",
                "missing": f"which {phrase}: " + ", ".join(f"`{v.name}`" for v in groups[phrase]),
            },
            [],
            "several variables match the description",
            {"op": "clarify"},
            ["average_" + phrase.replace(" ", "_")],
        )

    # --- family 5: all clear ---------------------------------------------------

    def all_clear(self) -> dict:
        site = self._site()
        meta = self._meta(site)
        candidates = [v for v in scalar_variables(meta) if U.dimension(v.units) in ("length", "speed")]
        if not candidates:
            raise Skip("no height or speed variable")
        v = self.rng.choice(candidates)
        period = self._period(meta)
        s = self.series(site, v.name, period)
        units = self._units(v, s)
        top = max(s.values)
        step = 1.0 if abs(top) >= 50 else 0.1
        exceed = self.rng.random() < EXCEEDANCE_SHARE
        if exceed:
            low = stat(s.values, "p90")
            threshold = _round_to(self.rng.uniform(low, top), step, up=False)
            if not threshold < top:
                raise Skip("no threshold below the maximum at this resolution")
        else:
            threshold = _round_to(top * self.rng.uniform(1.05, 1.3) + step, step, up=True)
        q = (
            f"Did the {label(v)} (variable `{v.name}`) at {self._where(site)} go above "
            f"{threshold:g} {units} at any time in {period.text}?"
        )
        return self._task(
            "all_clear",
            "threshold",
            site,
            q,
            {
                "kind": "exceedance",
                "exceeded": exceed,
                "threshold": threshold,
                "units": units,
                "observed_max": top,
                "steps_above": sum(1 for x in s.values if x > threshold),
            },
            [point_query(site.datasource_id, [v.name], site.lon, site.lat, period.start, period.end)],
            f"any of {len(s.values)} values > {threshold:g}",
            {"op": "exceeds", "threshold": threshold},
        )

    def templates(self) -> dict[str, list[Callable[[], dict]]]:
        return {
            "factoid": [self.factoid],
            "merge": [self.merge_two_periods, self.merge_two_sites],
            "rules": [self.rule_direction, self.rule_units, self.rule_vector],
            "ambiguous": [self.ambiguous_location, self.ambiguous_variable],
            "all_clear": [self.all_clear],
        }

    def build(self, counts: dict[str, int] | None = None, max_attempts: int = 12) -> list[dict]:
        counts = {**DEFAULT_COUNTS, **(counts or {})}
        tasks: list[dict] = []
        seen: set[str] = set()
        for family in FAMILIES:
            made, attempts = 0, 0
            options = self.templates()[family]
            while made < counts[family] and attempts < counts[family] * max_attempts:
                attempts += 1
                make = self.rng.choice(options)
                try:
                    task = make()
                except Skip as why:
                    self.skipped[f"{family}/{make.__name__}: {why}"] += 1
                    continue
                if task["question"] in seen:
                    continue
                seen.add(task["question"])
                made += 1
                tasks.append({"id": f"{family}-{made:03d}", **task})
            if made < counts[family]:
                self.skipped[f"{family}: built {made} of {counts[family]}"] += 1
        return tasks


def task_set_hash(tasks: list[dict]) -> str:
    body = json.dumps([[t["id"], t["question"], t["expected"]] for t in tasks], sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()[:16]
