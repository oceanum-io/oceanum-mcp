"""Semantic catalogue in the tools (oceanum-mcp#43).

Pins the "Done when" list:
- forbidden aggregations are refused, with the allowed alternatives named,
  for Hs and Dp on a sidecar datasource (oceanum_wave_gfs_nz_grid);
- units and cycle time appear in query outputs;
- tier and semantic_coverage are on every data-returning response, and a
  datasource without a sidecar keeps today's behaviour (coverage "none").
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from fastmcp.exceptions import ToolError

from oceanum.datamesh.query import Container

import oceanum_mcp.servers.datamesh.server as server
from oceanum_mcp.common import semantic
from tests.conftest import make_stage
from tests.test_servers.test_datamesh import _mock_catalog, _mock_datasource

NZ = "oceanum_wave_gfs_nz_grid"  # forecast sidecar
HINDCAST = "oceanum_wave_nz_era5_v1_grid"  # hindcast sidecar
POINT = {
    "type": "Feature",
    "geometry": {"type": "Point", "coordinates": [174.0, -40.0]},
    "properties": {},
}


def _hs_dataset(cycle: str | None = None) -> xr.Dataset:
    ds = xr.Dataset(
        {"hs": (("time",), np.array([1.0, 2.0, 3.0]), {"units": "m"})},
        coords={"time": pd.date_range("2026-11-29T18:00", periods=3, freq="h")},
    )
    if cycle:
        ds.attrs["cycle"] = cycle
    return ds


class TestCatalogue:
    def test_bundled_sidecars_load(self):
        for ds_id in (NZ, HINDCAST, "oceanum_wave_glob05_gfs_grid",
                      "oceanum_global_multiscale_tidegrid_timeseries"):
            assert semantic.get_sidecar(ds_id) is not None, ds_id

    def test_families_expand(self):
        index = semantic.variable_index(semantic.get_sidecar(NZ))
        assert {"phs0", "phs1", "phs2", "phs3", "hs", "dpm"} <= set(index)

    def test_profile_rules(self):
        index = semantic.variable_index(semantic.get_sidecar(NZ))
        hs = semantic.resolve_rule(index["hs"])
        dpm = semantic.resolve_rule(index["dpm"])
        assert "sum" in hs["time"]["forbidden"]
        assert "mean" in dpm["time"]["forbidden"]
        assert dpm["time"]["allowed"] >= {"circular_mean", "nearest"}


class TestForbiddenAggregations:
    """Refused before anything is staged or downloaded."""

    @pytest.mark.parametrize("tool", ["stage_query", "query_data", "export_query"])
    def test_sum_of_hs_over_time_refused(self, tool, mock_conn, mock_stage):
        kwargs = {"path": "/tmp/x.nc"} if tool == "export_query" else {}
        with pytest.raises(ToolError) as err:
            getattr(server, tool)(
                datasource_id=NZ,
                variables=["hs"],
                aggregate_operations=["sum"],
                **kwargs,
            )
        msg = str(err.value)
        assert "sum over time" in msg and "hs" in msg
        # Names the allowed alternatives.
        assert "mean" in msg and "max" in msg
        mock_stage.assert_not_called()
        mock_conn.query.assert_not_called()

    def test_mean_of_direction_refused_with_alternatives(self, mock_conn, mock_stage):
        with pytest.raises(ToolError) as err:
            server.query_data(
                datasource_id=NZ, variables=["dpm"], aggregate_operations=["mean"]
            )
        msg = str(err.value)
        assert "dpm" in msg and "direction" in msg
        assert "circular_mean" in msg  # the valid alternative, named
        mock_stage.assert_not_called()

    def test_direction_resampled_by_mean_refused(self, mock_conn, mock_stage):
        with pytest.raises(ToolError) as err:
            server.stage_query(
                datasource_id=NZ,
                variables=["dpm"],
                time_start="2026-11-29",
                time_end="2026-12-01",
                time_resolution="6h",
            )
        assert "'nearest'" in str(err.value)  # time_resample="nearest" is allowed
        mock_stage.assert_not_called()

    def test_direction_resampled_by_nearest_allowed(self, mock_conn, mock_stage):
        parsed = json.loads(
            server.stage_query(
                datasource_id=NZ,
                variables=["dpm"],
                time_start="2026-11-29",
                time_end="2026-12-01",
                time_resolution="6h",
                time_resample="nearest",
            )
        )
        assert parsed["tier"] == "governed"

    def test_direction_point_needs_nearest_interp(self, mock_conn, mock_stage):
        with pytest.raises(ToolError) as err:
            server.stage_query(datasource_id=NZ, variables=["dpm"], geofilter_feature=POINT)
        assert "geofilter_interp" in str(err.value)
        parsed = json.loads(
            server.stage_query(
                datasource_id=NZ,
                variables=["dpm"],
                geofilter_feature=POINT,
                geofilter_interp="nearest",
            )
        )
        assert parsed["semantic_coverage"] == "full"

    def test_variable_by_standard_name_checked_too(self, mock_conn, mock_stage):
        with pytest.raises(ToolError):
            server.stage_query(
                datasource_id=NZ,
                variables=["sea_surface_wave_significant_height"],
                aggregate_operations=["sum"],
            )

    def test_no_variables_checks_all(self, mock_conn, mock_stage):
        with pytest.raises(ToolError) as err:
            server.stage_query(datasource_id=NZ, aggregate_operations=["mean"])
        assert "every variable was checked" in str(err.value)

    def test_valid_aggregation_on_hs_passes(self, mock_conn, mock_stage):
        parsed = json.loads(
            server.stage_query(
                datasource_id=NZ, variables=["hs"], aggregate_operations=["max", "mean"]
            )
        )
        assert parsed["staged"] is True
        assert parsed["tier"] == "governed"

    def test_no_sidecar_keeps_todays_behaviour(self, mock_conn, mock_stage):
        parsed = json.loads(
            server.stage_query(
                datasource_id="test-ds", variables=["hs"], aggregate_operations=["sum"]
            )
        )
        assert parsed["staged"] is True
        assert parsed["semantic_coverage"] == "none"
        assert parsed["tier"] == "ungoverned"
        mock_stage.assert_called_once()


class TestResultFields:
    def test_stage_summary_carries_units_and_tier(self, mock_conn, mock_stage):
        parsed = json.loads(server.stage_query(datasource_id=NZ, variables=["hs", "tps"]))
        assert parsed["units"] == {"hs": "m", "tps": "s"}
        assert parsed["datasource_id"] == NZ
        assert parsed["semantic_coverage"] == "full"
        assert parsed["tier"] == "governed"

    def test_query_carries_units_and_cycle_time(self, mock_conn, mock_stage):
        mock_conn.query.return_value = _hs_dataset(cycle="2026-11-29T18:00:00")
        parsed = json.loads(server.query_data(datasource_id=NZ, variables=["hs"]))
        assert parsed["units"] == {"hs": "m"}
        assert parsed["cycle_time"] == "2026-11-29T18:00:00"
        assert parsed["tier"] == "governed"

    def test_forecast_without_cycle_says_so(self, mock_conn, mock_stage):
        mock_conn.query.return_value = _hs_dataset()
        parsed = json.loads(server.query_data(datasource_id=NZ, variables=["hs"]))
        assert parsed["cycle_time"] is None
        assert "cycle_time_note" in parsed

    def test_hindcast_has_no_cycle_time(self, mock_conn, mock_stage):
        mock_conn.query.return_value = _hs_dataset()
        parsed = json.loads(server.query_data(datasource_id=HINDCAST, variables=["hs"]))
        assert "cycle_time" not in parsed
        assert parsed["units"] == {"hs": "m"}

    def test_partial_coverage_is_ungoverned(self, mock_conn, mock_stage):
        parsed = json.loads(server.stage_query(datasource_id=NZ, variables=["hs", "qb"]))
        assert parsed["semantic_coverage"] == "partial"
        assert parsed["tier"] == "ungoverned"
        assert parsed["semantic_uncovered"] == ["qb"]

    def test_ungoverned_units_come_from_the_data(self, mock_conn, mock_stage):
        mock_conn.query.return_value = _hs_dataset()
        parsed = json.loads(server.query_data(datasource_id="test-ds"))
        assert parsed["units"] == {"hs": "m"}
        assert parsed["semantic_coverage"] == "none"
        assert parsed["tier"] == "ungoverned"

    def test_tabular_query_without_sidecar(self, mock_conn, mock_stage):
        mock_stage.return_value = make_stage(Container.DataFrame, size=100)
        mock_conn.query.return_value = pd.DataFrame({"temp": [15.0]})
        parsed = json.loads(server.query_data(datasource_id="test-ds"))
        assert parsed["tier"] == "ungoverned"
        assert "units" not in parsed


class TestDatasourceInfo:
    def test_summary_includes_compact_sidecar(self, mock_conn):
        mock_conn.get_datasource.return_value = _mock_datasource(id=NZ)
        parsed = json.loads(server.get_datasource_info(NZ))
        sem = parsed["semantic"]
        assert parsed["semantic_coverage"] == "full"
        assert sem["variables"]["hs"]["units"] == "m"
        assert "swh" in sem["variables"]["hs"]["synonyms"]
        assert sem["variables"]["dpm"]["direction"] == "from, nautical"
        assert "sum" not in sem["allowed_aggregations"]["state"]["time"]
        assert sem["time_kind"] == "forecast"
        assert len(json.dumps(sem)) < 8000  # kept short

    def test_full_includes_whole_sidecar(self, mock_conn):
        mock_conn.get_datasource.return_value = _mock_datasource(id=NZ)
        parsed = json.loads(server.get_datasource_info(NZ, detail="full"))
        sem = parsed["semantic"]
        assert sem["datasource_id"] == NZ
        assert "circular_mean" in sem["allowed_aggregations"]["dpm"]["time"]

    def test_no_sidecar(self, mock_conn):
        mock_conn.get_datasource.return_value = _mock_datasource(id="test-ds")
        parsed = json.loads(server.get_datasource_info("test-ds"))
        # Today's record exactly: nothing added without a sidecar.
        assert "semantic_coverage" not in parsed
        assert "semantic" not in parsed


class TestSearchSynonyms:
    def test_synonym_counts_as_text_match(self, mock_conn):
        mock_conn.get_catalog.return_value = _mock_catalog(
            [_mock_datasource(id=NZ, name="NZ forecast", description="waves")]
        )
        # Other sidecar datasources are not shared with this caller.
        mock_conn.get_datasource.side_effect = server.DatameshQueryError("not found")
        parsed = json.loads(server.search_catalog(search="VHM0"))
        assert parsed["text_matches"] == 1

    def test_synonym_adds_accessible_sidecar_datasource(self, mock_conn):
        mock_conn.get_catalog.return_value = _mock_catalog([])

        def get(ds_id):
            if ds_id == NZ:
                return _mock_datasource(id=NZ, name="NZ forecast")
            raise server.DatameshQueryError("You do not have permission")

        mock_conn.get_datasource.side_effect = get
        parsed = json.loads(server.search_catalog(search="swh"))
        ids = [r["id"] for r in parsed["results"]]
        assert NZ in ids
        nz = next(r for r in parsed["results"] if r["id"] == NZ)
        assert nz["matched_by"].startswith("variable synonym")

    def test_no_expansion_with_filters(self, mock_conn):
        mock_conn.get_catalog.return_value = _mock_catalog([])
        server.search_catalog(search="swh", bbox=[0, 0, 1, 1])
        mock_conn.get_datasource.assert_not_called()
