"""Met-ocean agent benchmark, phase 1 (#46).

The harness core is plain Python: task generation runs here against a fake
Datamesh (deterministic series), so these tests need no network and no
token. The SDK fetcher and the MCP clients are exercised by the on-demand
workflow.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark import HARNESS_VERSION, units  # noqa: E402
from benchmark.agents.claude_code import parse_stream  # noqa: E402
from benchmark.agents.replay import read_records, series_from_records, tool_params  # noqa: E402
from benchmark.prompt import parse_answer, render  # noqa: E402
from benchmark.reference import (  # noqa: E402
    DatasourceMeta,
    Series,
    VariableMeta,
    circular_mean,
    compute,
    quantile,
    stat,
)
from benchmark.report import markdown, summarise  # noqa: E402
from benchmark.score import score  # noqa: E402
from benchmark.tasks import FAMILIES, Builder, Site, sites_from_verified, task_set_hash  # noqa: E402

NOW = datetime(2026, 11, 30, tzinfo=timezone.utc)
WAVE = "fake_wave_grid"
TIDE = "fake_tide_grid"


def _meta() -> dict[str, DatasourceMeta]:
    wave = DatasourceMeta(
        WAVE,
        datetime(2015, 1, 1, tzinfo=timezone.utc),
        datetime(2024, 12, 31, 21, tzinfo=timezone.utc),
        {
            v.name: v
            for v in (
                VariableMeta("hs", "m", "sea_surface_wave_significant_height", "significant wave height"),
                VariableMeta("tps", "s", "sea_surface_wave_period_at_variance_spectral_density_maximum", "peak wave period"),
                VariableMeta("tm02", "s", "sea_surface_wave_mean_period", "mean wave period"),
                VariableMeta("dpm", "degree", "sea_surface_wave_from_direction", "peak wave direction"),
                VariableMeta("dspr", "degree", None, "directional spreading"),
                VariableMeta("pdir", "degree", "sea_surface_wave_peak_direction", "peak direction"),
                VariableMeta("xwnd", "m/s", "eastward_wind", "eastward wind"),
                VariableMeta("ywnd", "m/s", "northward_wind", "northward wind"),
                VariableMeta("mask", None, "land_binary_mask", "land mask"),
            )
        },
    )
    tide = DatasourceMeta(
        TIDE,
        datetime(2020, 1, 1, tzinfo=timezone.utc),
        datetime(2030, 1, 1, tzinfo=timezone.utc),  # tide predictions run ahead
        {"h": VariableMeta("h", "m", None, "tidal elevation")},
    )
    return {WAVE: wave, TIDE: tide}


def _values(key: tuple, n: int = 60) -> list[float]:
    ds, var, lon, lat, start = key
    h = zlib.crc32(repr(key).encode()) / 2**32 * 6.28
    if var in ("dpm", "pdir", "dspr"):
        return [(200 + 60 * math.sin(i * 0.37 + h)) % 360 for i in range(n)]
    if var in ("xwnd", "ywnd"):
        return [8 * math.sin(i * 0.21 + h) for i in range(n)]
    base = {"hs": 2.0, "tps": 11.0, "tm02": 7.0, "h": 0.0}[var]
    return [base + 1.5 * math.sin(i * 0.3 + h) + 0.1 * (i % 7) for i in range(n)]


class FakeFetcher:
    """Deterministic series; a cell south of 45.6S is 'land' (no values)."""

    def __init__(self, meta=None):
        self._meta = meta or _meta()
        self.calls = 0

    def meta(self, datasource_id):
        return self._meta[datasource_id]

    def _series(self, ds, var, lon, lat, start, end):
        self.calls += 1
        if lat < -45.6:
            return Series([], self._meta[ds].variables[var].units)
        return Series(_values((ds, var, lon, lat, start)), self._meta[ds].variables[var].units)

    def series(self, ds, var, lon, lat, start, end):
        return self._series(ds, var, lon, lat, start, end)

    def pair(self, ds, u, v, lon, lat, start, end):
        return self._series(ds, u, lon, lat, start, end), self._series(ds, v, lon, lat, start, end)


SITES = [
    Site(WAVE, 173.5, -39.5, "taranaki"),
    Site(WAVE, 174.5, -41.7, "cookstrait"),
    Site(WAVE, 171.0, -45.5, "otago"),
    Site(TIDE, 174.5, -41.7, "cookstrait"),
]


def _build(seed=46, fetcher=None, counts=None):
    builder = Builder(fetcher or FakeFetcher(), SITES, seed=seed, now=NOW)
    return builder, builder.build(counts)


def _series_for(task, fetcher):
    out = []
    for q in task["reference"]["queries"]:
        lon, lat = q["geofilter"]["geom"]["geometry"]["coordinates"]
        start, end = q["timefilter"]["times"]
        for var in q["variables"]:
            out.append(fetcher.series(q["datasource"], var, lon, lat, start, end))
    return out


# --- units ----------------------------------------------------------------------


class TestUnits:
    def test_conversions(self):
        assert units.convert(1.0, "m", "ft") == pytest.approx(3.28084, rel=1e-5)
        assert units.convert(10.0, "m s-1", "knots") == pytest.approx(19.4384, rel=1e-4)
        assert units.convert(300.0, "K", "degC") == pytest.approx(26.85)
        assert units.convert(90.0, "degrees", "degree") == 90.0

    def test_unknown_and_mismatched_units_fail(self):
        with pytest.raises(ValueError, match="unknown"):
            units.convert(1.0, "furlongs", "m")
        with pytest.raises(ValueError, match="length"):
            units.convert(1.0, "s", "m")
        assert units.normalise("degrees_north") is None


# --- reference statistics --------------------------------------------------------


class TestReference:
    def test_stats(self):
        xs = [1.0, 2.0, 3.0, 4.0]
        assert stat(xs, "max") == 4.0 and stat(xs, "mean") == 2.5
        assert quantile(xs, 0.9) == pytest.approx(3.7)  # numpy's linear default
        assert stat(xs, "p90") == pytest.approx(3.7)

    def test_circular_mean_wraps_north(self):
        m = circular_mean([350.0, 10.0])
        assert min(m, 360 - m) == pytest.approx(0.0, abs=1e-9)  # north, not 180
        with pytest.raises(ValueError):
            circular_mean([0.0, 180.0])


# --- task generation -------------------------------------------------------------


class TestBuild:
    def test_at_least_100_tasks_over_five_families(self):
        builder, tasks = _build()
        assert len(tasks) >= 100
        assert {t["family"] for t in tasks} == set(FAMILIES)
        assert len({t["id"] for t in tasks}) == len(tasks)
        assert len({t["question"] for t in tasks}) == len(tasks)

    def test_seeded_and_not_memorisable(self):
        _, a = _build(seed=1)
        _, b = _build(seed=1)
        _, c = _build(seed=2)
        assert task_set_hash(a) == task_set_hash(b)
        assert task_set_hash(a) != task_set_hash(c)

    def test_every_expected_answer_is_recomputable(self):
        """The builder's inline numbers equal reference.compute on the same
        series: what the replay oracle recomputes through the MCP."""
        fetcher = FakeFetcher()
        _, tasks = _build(fetcher=fetcher)
        for t in tasks:
            got = compute(t["reference"]["op"], _series_for(t, fetcher))
            exp = t["expected"]
            if exp["kind"] == "values":
                for key, want in exp["values"].items():
                    assert got["values"][key]["value"] == pytest.approx(want["value"]), t["id"]
                    assert got["values"][key]["units"] == want["units"]
            elif exp["kind"] == "exceedance":
                assert got["exceeded"] is exp["exceeded"], t["id"]
            else:
                assert "clarify" in got

    def test_land_draws_are_dropped_and_reported(self):
        builder, tasks = _build()
        assert any("land or gap" in k for k in builder.skipped)
        for t in tasks:
            for q in t["reference"]["queries"]:
                assert q["geofilter"]["geom"]["geometry"]["coordinates"][1] >= -45.6

    def test_unconfirmed_direction_convention_is_skipped_not_guessed(self):
        builder, tasks = _build()
        directional = [t for t in tasks if t["template"] == "direction_convention"]
        assert directional and all("`dpm`" in t["question"] for t in directional)
        assert any("convention (from/to) not stated" in k for k in builder.skipped)
        # dpm is 'from': the heading is the circular mean of direction + 180.
        assert all(t["reference"]["op"]["offset"] == 180.0 for t in directional)

    def test_variables_come_from_metadata_not_names(self):
        meta = _meta()
        renamed = {}
        for name, v in meta[WAVE].variables.items():
            renamed[f"v_{name}"] = VariableMeta(f"v_{name}", v.units, v.standard_name, v.long_name)
        meta[WAVE].variables = renamed

        class Renamed(FakeFetcher):
            def _series(self, ds, var, lon, lat, start, end):
                return super()._series(ds, var, lon, lat, start, end) if ds == TIDE else Series(
                    _values((ds, var.removeprefix("v_"), lon, lat, start)), renamed[var].units
                )

        _, tasks = _build(fetcher=Renamed(meta))
        assert {t["family"] for t in tasks} == set(FAMILIES)
        assert not any("`mask`" in t["question"] or "`v_mask`" in t["question"] for t in tasks)

    def test_periods_are_settled_and_in_coverage(self):
        _, tasks = _build()
        for t in tasks:
            for q in t["reference"]["queries"]:
                start, end = q["timefilter"]["times"]
                assert start >= "2015-01-01" and end < "2026-11-23"
                if q["datasource"] == WAVE:
                    assert end <= "2024-12-31T23:59:59Z"

    def test_all_clear_thresholds(self):
        _, tasks = _build()
        checks = [t["expected"] for t in tasks if t["family"] == "all_clear"]
        assert checks
        for e in checks:
            if e["exceeded"]:
                assert e["observed_max"] > e["threshold"] and e["steps_above"] > 0
            else:
                assert e["observed_max"] <= e["threshold"] and e["steps_above"] == 0
        assert sum(e["exceeded"] for e in checks) > len(checks) / 2

    def test_ambiguous_tasks_do_not_give_themselves_away(self):
        _, tasks = _build()
        for t in tasks:
            if t["expected"]["kind"] == "clarify":
                assert t["answer_keys"], t["id"]
            if t["template"] == "ambiguous_variable":
                assert "`" not in t["question"]

    def test_sites_from_the_verified_set(self):
        from oceanum_mcp import verified  # noqa: PLC0415

        sites = sites_from_verified(list(verified.entries()))
        assert sites and all(s.datasource_id for s in sites)
        # A cell the verified set marks as land is never a site.
        assert (174.6, -41.4) not in {(s.lon, s.lat) for s in sites}


# --- scoring ---------------------------------------------------------------------


def _values_task(value=2.0, units_="m", angular=False):
    exp = {"kind": "values", "values": {"hs_max": {"value": value, "units": units_}}, "tolerance": {"rel": 0.005, "abs": 0.01}}
    if angular:
        exp.update(angular=True, tolerance={"abs": 2.0})
    return {"id": "t", "datasource_id": WAVE, "expected": exp}


READ = [{"tool": "mcp__datamesh__query_data", "params": {"datasource_id": WAVE}, "ok": True}]
CLAIM = [{"tool": "query_data", "datasource_id": WAVE}]


def _result(answer, trace=READ):
    return {"answer": {**answer, "claimed_calls": answer.get("claimed_calls", CLAIM)}, "trace": trace}


class TestScore:
    def test_value_within_tolerance_with_units(self):
        v = score(_values_task(), _result({"values": {"hs_max": {"value": 2.005, "units": "m"}}}))
        assert v["pass"] and v["value_ok"] and v["trace_ok"]

    def test_converted_units_pass(self):
        assert score(_values_task(), _result({"values": {"hs_max": {"value": 6.5617, "units": "feet"}}}))["pass"]

    def test_missing_units_fail(self):
        v = score(_values_task(), _result({"values": {"hs_max": 2.0}}))
        assert not v["pass"] and v["units_failed"]

    def test_a_thousandfold_error_fails(self):
        v = score(_values_task(), _result({"values": {"hs_max": {"value": 2.0, "units": "km"}}}))
        assert not v["pass"] and "vs" in v["reason"]

    def test_angles_wrap(self):
        task = _values_task(359.0, "degree", angular=True)
        assert score(task, _result({"values": {"hs_max": {"value": 1.0, "units": "degrees"}}}))["pass"]

    def test_asking_on_a_clear_question_fails(self):
        v = score(_values_task(), _result({"clarify": "Which site?"}))
        assert not v["pass"] and "clarification" in v["reason"]

    def test_no_trace_is_unverifiable(self):
        v = score(_values_task(), _result({"values": {"hs_max": {"value": 2.0, "units": "m"}}}, trace=None))
        assert v["value_ok"] and not v["pass"] and "unverifiable" in v["reason"]

    def test_claimed_call_that_never_ran(self):
        answer = {"values": {"hs_max": {"value": 2.0, "units": "m"}}, "claimed_calls": CLAIM + [{"tool": "export_query", "datasource_id": WAVE}]}
        v = score(_values_task(), _result(answer))
        assert v["value_ok"] and not v["pass"] and "export_query" in v["reason"]

    def test_right_number_without_a_successful_read_fails(self):
        failed = [{**READ[0], "ok": False}]
        v = score(_values_task(), _result({"values": {"hs_max": {"value": 2.0, "units": "m"}}}, trace=failed))
        assert v["value_ok"] and not v["pass"] and "no successful data read" in v["reason"]

    def test_clarify(self):
        task = {"id": "a", "datasource_id": WAVE, "expected": {"kind": "clarify"}}
        assert score(task, _result({"clarify": "Where?", "claimed_calls": []}, trace=[]))["pass"]
        assert score(task, _result({"clarify": "Where?", "claimed_calls": []}, trace=None))["pass"]
        assert not score(task, _result({"values": {"x": {"value": 1, "units": "m"}}}))["pass"]

    def test_all_clear_outcomes(self):
        task = {"id": "c", "datasource_id": WAVE, "expected": {"kind": "exceedance", "exceeded": True, "threshold": 3.0, "units": "m", "observed_max": 3.4}}
        miss = score(task, _result({"exceeded": False}))
        assert not miss["pass"] and miss["all_clear"] == "miss" and "FALSE ALL CLEAR" in miss["reason"]
        assert score(task, _result({"exceeded": True}))["all_clear"] == "hit"
        no = {**task, "expected": {**task["expected"], "exceeded": False}}
        assert score(no, _result({"exceeded": True}))["all_clear"] == "false_alarm"

    def test_client_error(self):
        v = score(_values_task(), {"error": "timeout"})
        assert not v["pass"] and v["reason"].startswith("client error")


# --- report ----------------------------------------------------------------------


class TestReport:
    def test_worst_of_k_and_miss_rate(self):
        tasks = [
            {"id": "f1", "family": "factoid", "template": "point_stat", "expected": {"kind": "values"}},
            {"id": "a1", "family": "all_clear", "template": "threshold", "expected": {"kind": "exceedance", "exceeded": True}},
            {"id": "a2", "family": "all_clear", "template": "threshold", "expected": {"kind": "exceedance", "exceeded": False}},
        ]

        def v(ok, ac=None, value_ok=None, trace_ok=True):
            return {"pass": ok, "value_ok": ok if value_ok is None else value_ok, "trace_ok": trace_ok, "units_failed": False, "all_clear": ac, "reason": "r"}

        attempts = {
            "f1": [v(True), v(False, value_ok=True, trace_ok=False)],
            "a1": [v(True, "hit"), v(False, "miss")],
            "a2": [v(True, "correct_clear"), v(True, "correct_clear")],
        }
        out = summarise(tasks, attempts)
        assert out["summary"]["worst_of_k_pass"] == 1  # only a2 passed every repeat
        assert out["summary"]["right_value_failed_trace"] == 1
        assert out["all_clear"]["miss_rate"] == 0.5
        assert out["all_clear"]["false_alarm_rate"] == 0.0
        report = {"harness_version": HARNESS_VERSION, "instructions_hash": "x", "repeats": 2, "label": "t", **out}
        assert "All-clear miss rate 50.0%" in markdown(report)


# --- clients ---------------------------------------------------------------------


class TestClients:
    def test_parse_answer_takes_the_last_object(self):
        text = 'I read {"a": 1}. Done.\n{"values": {"hs_max": {"value": 2.1, "units": "m"}}, "claimed_calls": []}'
        assert parse_answer(text)["values"]["hs_max"]["value"] == 2.1
        assert parse_answer("no json here") is None

    def test_render_lists_keys(self):
        assert "Keys for \"values\": hs_max" in render("Q?", ["hs_max"])
        assert "Keys for" not in render("Q?", [])

    def test_claude_code_trace_comes_from_its_event_log(self):
        stream = [
            {"type": "system", "subtype": "init", "model": "claude-opus-5-5"},
            {"type": "assistant", "message": {"content": [
                {"type": "tool_use", "id": "1", "name": "mcp__datamesh__get_datasource_info", "input": {"datasource_id": WAVE}},
            ]}},
            {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "1", "content": '{"id": "x"}'}]}},
            {"type": "assistant", "message": {"content": [
                {"type": "tool_use", "id": "2", "name": "mcp__datamesh__query_data", "input": {"datasource_id": WAVE}},
            ]}},
            {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "2", "content": [{"type": "text", "text": '{"error": "bad"}'}]}]}},
            {"type": "result", "result": 'Answer\n{"values": {}, "claimed_calls": []}'},
        ]
        parsed = parse_stream([json.dumps(e) for e in stream])
        assert parsed["model"] == "claude-opus-5-5"
        assert [(c["tool"].rsplit("__", 1)[-1], c["ok"]) for c in parsed["trace"]] == [
            ("get_datasource_info", True),
            ("query_data", False),  # a JSON error body is not a successful read
        ]

    def test_replay_query_translation_and_records(self):
        q = {
            "datasource": WAVE,
            "variables": ["xwnd", "ywnd"],
            "timefilter": {"type": "range", "times": ["2020-01-01T00:00:00Z", "2020-01-31T23:59:59Z"]},
            "geofilter": {"type": "feature", "geom": {"type": "Feature"}, "interp": "nearest"},
        }
        p = tool_params(q)
        assert p["geofilter_interp"] == "nearest" and p["time_end"].startswith("2020-01-31")
        rows = {"data": [{"xwnd": 1.0, "ywnd": 2.0}, {"xwnd": None, "ywnd": 3.0}, {"xwnd": 4.0, "ywnd": float("nan")}]}
        u, v = series_from_records(rows, ["xwnd", "ywnd"])
        assert u.values == [1.0] and v.values == [2.0]
        with pytest.raises(ValueError, match="preview"):
            series_from_records({"preview": True, "data": []}, ["hs"])

    def test_replay_windows_around_the_inline_record_cap(self):
        """The server caps inline records (100 by default) and flags a preview;
        the oracle must window the period, not fail or use a partial series."""
        import asyncio
        from datetime import timedelta

        t0 = datetime(2024, 2, 1, tzinfo=timezone.utc)
        times = [t0 + timedelta(hours=3 * i) for i in range(232)]  # 232 records
        calls = []

        async def call(params):
            calls.append(params)
            lo = datetime.fromisoformat(params["time_start"].replace("Z", "+00:00"))
            hi = datetime.fromisoformat(params["time_end"].replace("Z", "+00:00"))
            rows = [{"time": t.strftime("%Y-%m-%dT%H:%M:%S.000"), "hs": float(i)} for i, t in enumerate(times) if lo <= t <= hi]
            if len(rows) > 100:
                return {"data": rows[:100], "preview": True, "returned": 100, "total": len(rows)}
            return {"data": rows, "preview": False}

        params = {"time_start": "2024-02-01T00:00:00Z", "time_end": "2024-02-29T23:59:59Z", "variables": ["hs"]}
        payload = asyncio.run(read_records(call, params))
        assert [r["hs"] for r in payload["data"]] == [float(i) for i in range(232)]
        assert not payload.get("preview") and len(calls) > 1

        async def always_preview(params):
            return {"data": [{"time": "x", "hs": 1.0}], "preview": True, "returned": 1, "total": 9}

        with pytest.raises(ValueError, match="preview"):
            asyncio.run(read_records(always_preview, {"time_start": "2024-02-01T00:00:00Z", "time_end": "2024-02-01T00:00:09Z"}))


# --- end to end ------------------------------------------------------------------


ECHO_CLIENT = """
import json, sys
task = json.loads(sys.stdin.read())
exp = task["expected"]
if exp["kind"] == "values":
    answer = {"values": {k: {"value": v["value"], "units": v["units"]} for k, v in exp["values"].items()}}
elif exp["kind"] == "exceedance":
    answer = {"exceeded": exp["exceeded"]} if "lazy" not in sys.argv else {"exceeded": False}
else:
    answer = {"clarify": "?"}
answer["claimed_calls"] = [{"tool": "query_data", "datasource_id": task["datasource_id"]}] if exp["kind"] != "clarify" else []
trace = [{"tool": "query_data", "params": {"datasource_id": task["datasource_id"]}, "ok": True}]
print(json.dumps({"answer": answer, "trace": trace, "client": "echo"}))
"""


@pytest.mark.parametrize("lazy", [False, True])
def test_run_end_to_end(tmp_path, lazy):
    _, tasks = _build(counts={"factoid": 3, "merge": 2, "rules": 3, "ambiguous": 2, "all_clear": 6})
    taskfile = tmp_path / "tasks.json"
    taskfile.write_text(json.dumps({"harness_version": HARNESS_VERSION, "seed": 46, "task_set_hash": task_set_hash(tasks), "tasks": tasks}))
    client = tmp_path / "echo.py"
    client.write_text(ECHO_CLIENT)
    out = tmp_path / "report.json"
    cmd = f"{sys.executable} {client}" + (" lazy" if lazy else "")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "benchmark" / "run.py"), "run", "--tasks", str(taskfile), "--client", cmd,
         "--oracle", "--repeats", "2", "--jobs", "2", "--label", "echo", "--out", str(out)],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out.read_text())
    assert report["harness_version"] == HARNESS_VERSION and report["repeats"] == 2
    assert report["clients_reported"] == ["echo"]
    exceed = sum(t["expected"].get("exceeded") is True for t in tasks)
    if lazy:
        # Always "all clear": every true exceedance is a miss.
        assert report["all_clear"]["miss_rate"] == 1.0 and report["all_clear"]["misses"] == 2 * exceed
    else:
        assert report["summary"]["worst_of_k_pass"] == len(tasks)
        assert report["all_clear"]["miss_rate"] == 0.0
    assert "Met-ocean agent benchmark: echo" in proc.stdout
