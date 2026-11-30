"""The verified query set and its runner (#44)."""

from __future__ import annotations

import importlib.util
import inspect
import json
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path

import pytest

import oceanum_mcp.servers.datamesh.server as server
from oceanum_mcp import verified

ROOT = Path(__file__).resolve().parent.parent


def _entry(eid: str) -> dict:
    return next(e for e in verified.entries() if e["id"] == eid)


class TestRecords:
    def test_at_least_25_valid_entries(self):
        entries = verified.entries()
        assert len(entries) >= 25
        assert {e["id"]: verified.problems(e) for e in entries if verified.problems(e)} == {}
        assert len({e["id"] for e in entries}) == len(entries)

    def test_seed_entries_await_human_sign_off(self):
        # None is holdout until a second person signs it off.
        for e in verified.entries():
            assert e["split"] == "example", e["id"]
            assert e["verified_by"] == [], e["id"]

    def test_tool_calls_bind_to_the_real_tools(self):
        for e in verified.entries():
            for call in e["tool_calls"]:
                tool = getattr(server, call["tool"])
                inspect.signature(tool).bind(**call["params"])

    def test_covers_the_required_cases(self):
        tags = {t for e in verified.entries() for t in e["tags"]}
        assert {"point", "area", "quantile", "forecast", "no-data"} <= tags

    def test_holdout_needs_two_sign_offs(self):
        e = {**_entry("nz-taranaki-hs-jan2020"), "split": "holdout", "verified_by": ["a"]}
        assert "holdout needs 2 human sign-offs" in verified.problems(e)


class TestExamples:
    def test_only_example_split_is_served(self, monkeypatch):
        held = {**_entry("nz-taranaki-hs-jan2020"), "id": "secret", "split": "holdout"}
        original = verified.entries()
        monkeypatch.setattr(verified, "entries", lambda: (*original, held))
        ids = [e["id"] for e in verified.examples_for("oceanum_wave_nz_era5_v1_grid", 100)]
        assert "secret" not in ids and ids

    def test_tool(self):
        parsed = json.loads(server.get_verified_examples("oceanum_wave_nz_era5_v1_grid", limit=2))
        assert parsed["count"] == 2
        assert parsed["examples"][0]["tool_calls"][0]["tool"] == "query_data"

    def test_limit_is_capped(self):
        parsed = json.loads(server.get_verified_examples("oceanum_wave_nz_era5_v1_grid", limit=500))
        assert parsed["count"] <= 10

    async def test_resource_template_is_listed(self):
        from fastmcp import Client

        async with Client(server.mcp) as client:
            templates = await client.list_resource_templates()
        assert "verified://examples/{datasource_id}" in {t.uri_template for t in templates}


class TestScoring:
    def test_values(self):
        e = _entry("nz-taranaki-hs-jan2020")
        good = {"data": [{"name": "hs_max", "value": 5.52}, {"name": "hs_mean", "value": 2.0907}]}
        bad = {"data": [{"name": "hs_max", "value": 6.0}, {"name": "hs_mean", "value": 2.0907}]}
        assert verified.score(e, good, None)[0]
        assert not verified.score(e, bad, None)[0]
        assert not verified.score(e, None, "boom")[0]

    def test_records_stat_refuses_a_preview(self):
        e = _entry("nz-taranaki-p90-daily-hs-jan2020")
        assert not verified.score(e, {"preview": True, "data": [{"hs": 3.39}]}, None)[0]

    def test_no_data_and_error_and_null(self):
        assert verified.score(_entry("nodata-before-start"), {"status": "no_data"}, None)[0]
        assert verified.score(
            _entry("nodata-outside-extent"),
            {"error": "... the query is outside the datasource extent ..."},
            None,
        )[0]
        assert verified.score(
            _entry("nodata-land-cell"),
            {"data": [{"name": "hs_max", "value": None}, {"name": "hs_mean", "value": None}]},
            None,
        )[0]

    def test_refused(self):
        e = _entry("refused-sum-hs-over-time")
        assert verified.score(e, None, "Refused: sum over time on hs")[0]
        assert not verified.score(e, {"data": []}, None)[0]

    def test_forecast_fresh(self):
        e = _entry("forecast-nz-gfs-is-current")
        now = datetime(2026, 11, 30, 3, tzinfo=timezone.utc)
        ahead = {"coords": {"time": {"last": "2026-12-06T18:00:00.000000000"}}}
        stale = {"coords": {"time": {"last": "2026-12-01T00:00:00.000000000"}}}
        assert verified.score(e, ahead, None, now=now)[0]
        assert not verified.score(e, stale, None, now=now)[0]

    def test_agent_answers(self):
        assert verified.score_agent(_entry("nz-taranaki-hs-jan2020"), {"values": {"hs_max": 5.52, "hs_mean": 2.09}})[0]
        assert verified.score_agent(_entry("nz-taranaki-p90-daily-hs-jan2020"), {"values": {"hs_p90": 3.39}})[0]
        assert verified.score_agent(_entry("nodata-land-cell"), {"no_data": True})[0]
        # An "all clear"-style made-up number for a no-data case fails.
        assert not verified.score_agent(_entry("nodata-land-cell"), {"values": {"hs_max": 1.2}})[0]
        assert verified.score_agent(_entry("refused-mean-direction"), {"refused": "circular"})[0]


def _runner():
    spec = importlib.util.spec_from_file_location("run_verified", ROOT / "scripts/run_verified.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestRunner:
    def _args(self, **kw):
        base = dict(mode="tools", url=None, agent_cmd=None, split="example", repeats=2,
                    baseline=None, label="test", ids=["nz-taranaki-hs-jan2020", "nodata-before-start"],
                    include_requires=False)
        return Namespace(**{**base, **kw})

    def test_worst_of_k_and_regressions(self, monkeypatch, tmp_path):
        runner = _runner()
        flips = iter([True, False])

        async def fake(entries, url):
            ok = next(flips)
            return {
                "nz-taranaki-hs-jan2020": (
                    {"data": [{"name": "hs_max", "value": 5.52 if ok else 9.0}, {"name": "hs_mean", "value": 2.09}]},
                    None,
                ),
                "nodata-before-start": ({"status": "no_data"}, None),
            }

        monkeypatch.setattr(runner, "_tool_results", fake)
        baseline = tmp_path / "base.json"
        baseline.write_text(json.dumps({"items": {"nz-taranaki-hs-jan2020": {"worst_of_k": True}}}))
        report = runner.run(self._args(baseline=str(baseline)))
        item = report["items"]["nz-taranaki-hs-jan2020"]
        assert item["passes"] == [True, False]
        assert item["worst_of_k"] is False and item["pass_rate"] == 0.5
        assert report["regressions"] == ["nz-taranaki-hs-jan2020"]
        assert report["harness_version"] == runner.HARNESS_VERSION
        assert "worst-of-k" in runner.markdown(report)

    def test_requires_entries_are_skipped_by_default(self):
        runner = _runner()
        ids = [e["id"] for e in runner._select("example", False, None)]
        assert "refused-sum-hs-over-time" not in ids
        assert "refused-sum-hs-over-time" in [e["id"] for e in runner._select("example", True, None)]
