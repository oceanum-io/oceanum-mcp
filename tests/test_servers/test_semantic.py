"""Generic semantic layer (#49).

Pins the "Done when" list:
- the real variable names of the NZ wave forecast, the global wave forecast
  and the global tide datasources classify correctly, non-CF names included;
- forbidden operations are refused for Hs (sum over time) and a direction
  (arithmetic mean, linear interpolation), with the alternatives named,
  before anything is staged;
- units, tier and semantic_coverage appear in query outputs;
- unclassified variables, and datasources without readable metadata, keep
  today's behaviour.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from fastmcp.exceptions import ToolError

import oceanum_mcp.servers.datamesh.server as server
from oceanum_mcp.common import semantic
from tests.test_servers.test_datamesh import _mock_datasource

NZ = "oceanum_wave_gfs_nz_grid"
POINT = {
    "type": "Feature",
    "geometry": {"type": "Point", "coordinates": [174.0, -40.0]},
    "properties": {},
}


def _var(standard_name, long_name, units):
    return {
        "dims": ["time", "latitude", "longitude"],
        "attrs": {"standard_name": standard_name, "long_name": long_name, "units": units},
    }


# Verbatim from get_datasource_info on 2026-11-30.
NZ_VARS = {
    "hs": _var("sea_surface_wave_significant_height", "significant height of wind and swell waves", "m"),
    "tps": _var("sea_surface_wave_period_at_variance_spectral_density_maximum", "smooth relative peak wave period of wind and swell waves", "s"),
    "dpm": _var("sea_surface_wave_from_direction_at_variance_spectral_density_maximum", "mean direction at the spectral peak of wind and swell waves", "degree"),
    "dpmsea": _var("sea_surface_below_8s_period_wave_from_direction_at_variance_spectral_density_maximum", "mean direction at the spectral peak of wind waves below 8 seconds period", "degree"),
    "pdir1": _var("sea_surface_primary_swell_wave_mean_from_direction", "sea surface primary swell wave mean from direction", "degree"),
    "dspr": _var("sea_surface_wave_directional_spread", "directional spreading of wind and swell waves", "degree"),
    "pdspr0": _var("sea_surface_wind_wave_directional_spread", "directional spreading of wind waves", "degree"),
    "hsea": _var("sea_surface_below_8s_period_wave_significant_height", "significant height of wind waves under 8 seconds period", "m"),
    "fspr": _var("sea_surface_wave_frequency_spread", "normalized width of the frequency spectrum of wind and swell waves", "1"),
    "xwnd": _var("eastward_wind_at_10m_above_ground_level", "eastward component of wind velocity", "m s-1"),
    "ywnd": _var("northward_wind_at_10m_above_ground_level", "northward component of wind velocity", "m s-1"),
    "botl": _var("sea_floor_depth_below_mean_sea_level", "depth below mean sea level", "m"),
}
GLOBAL_VARS = {
    "dp": _var("sea_surface_wave_peak_direction", "peak direction", "degree"),
    "pdp0": _var("sea_surface_wave_peak_from_direction_partition_0", "peak direction partition 0", "degree"),
    "fp": _var("sea_surface_wave_peak_frequency", "wave peak frequency", "s-1"),
    "ice": _var("sea_ice_area_fraction", "sea ice area fraction", "1"),
    "pws0": _var("wind_sea_fraction_in_partition_0", "wind sea fraction in partition 0", "1"),
    "uwnd": _var("eastward_wind", "eastward_wind", "m s-1"),
    "MAPSTA": _var("status map", "status map", "1"),
    "t02": _var("sea_surface_wind_wave_mean_period_from_variance_spectral_density_second_frequency_moment", "mean period T02", "s"),
}
TIDE_VARS = {
    "h_ts": _var("tidal_elevation_timeseries", "Tidal elevation timeseries", "m"),
    "u_ts": _var("tidal_eastward_velocity_timeseries", "Tidal eastward velocity timeseries", "m s-1"),
    "v_ts": _var("tidal_northward_velocity_timeseries", "Tidal northward velocity timeseries", "m s-1"),
    "dep": _var("sea_floor_depth_below_mean_sea_level", "Bathymetry", "m"),
    "landmask": _var("land_binary_mask", "Land mask 1 = land, 0 = sea", ""),
}

EXPECTED = {
    "hs": "state", "tps": "state", "dpm": "direction", "dpmsea": "direction",
    "pdir1": "direction", "dspr": "state", "pdspr0": "state", "hsea": "state",
    "fspr": "state", "xwnd": "vector_component", "ywnd": "vector_component",
    "botl": "state", "dp": "direction", "pdp0": "direction", "fp": "state",
    "ice": "state", "pws0": "state", "uwnd": "vector_component", "MAPSTA": "mask",
    "t02": "state", "h_ts": "state", "u_ts": "vector_component",
    "v_ts": "vector_component", "dep": "state", "landmask": "mask",
}


def _nz(**kw):
    return _mock_datasource(id=NZ, tags=["forecast", "wave"], variables=NZ_VARS, **kw)


@pytest.fixture
def nz(mock_conn):
    mock_conn.get_datasource.return_value = _nz()
    return mock_conn


class TestClassification:
    @pytest.mark.parametrize(
        "name,var", [*NZ_VARS.items(), *GLOBAL_VARS.items(), *TIDE_VARS.items()]
    )
    def test_real_variable_names(self, name, var):
        assert semantic.classify(var["attrs"]) == EXPECTED[name]

    def test_accumulated_amounts_and_rates(self):
        assert semantic.classify({"long_name": "Total precipitation", "units": "m"}) == "accumulated"
        assert semantic.classify({"standard_name": "thickness_of_rainfall_amount", "units": "m"}) == "accumulated"
        assert semantic.classify({"standard_name": "precipitation_flux", "units": "kg m-2 s-1"}) == "state"

    def test_nothing_to_go_on_is_unclassified(self):
        assert semantic.classify({}) is None

    def test_forecast_detection(self):
        assert semantic.is_forecast(_nz())
        assert not semantic.is_forecast(_mock_datasource(id="oceanum_wave_nz_era5_v1_grid", tags=["hindcast"]))
        assert semantic.is_forecast(_mock_datasource(id="oceanum_wave_gfs_nz_grid_nowcast"))


class TestRefusals:
    @pytest.mark.parametrize("tool", ["stage_query", "query_data", "export_query"])
    def test_sum_of_hs_over_time_refused_before_staging(self, tool, nz, mock_stage):
        kwargs = {"path": "/tmp/x.nc"} if tool == "export_query" else {}
        with pytest.raises(ToolError) as err:
            getattr(server, tool)(
                datasource_id=NZ, variables=["hs"], aggregate_operations=["sum"], **kwargs
            )
        msg = str(err.value)
        assert "sum over time" in msg and "hs" in msg
        assert "'max'" in msg and "'mean'" in msg  # alternatives named
        mock_stage.assert_not_called()
        nz.query.assert_not_called()

    def test_mean_of_direction_refused_with_circular_mean_named(self, nz, mock_stage):
        with pytest.raises(ToolError) as err:
            server.query_data(datasource_id=NZ, variables=["dpm"], aggregate_operations=["mean"])
        msg = str(err.value)
        assert "dpm" in msg and "direction" in msg and "circular mean" in msg
        mock_stage.assert_not_called()

    def test_linear_point_interpolation_of_direction_refused(self, nz, mock_stage):
        with pytest.raises(ToolError) as err:
            server.stage_query(datasource_id=NZ, variables=["dpm"], geofilter_feature=POINT)
        assert "geofilter_interp in ['nearest']" in str(err.value)
        parsed = json.loads(
            server.stage_query(
                datasource_id=NZ, variables=["dpm"], geofilter_feature=POINT, geofilter_interp="nearest"
            )
        )
        assert parsed["tier"] == "governed"

    def test_direction_resample_needs_nearest(self, nz, mock_stage):
        with pytest.raises(ToolError) as err:
            server.stage_query(
                datasource_id=NZ, variables=["dpm"], time_start="2026-11-29",
                time_end="2026-12-01", time_resolution="6h",
            )
        assert "time_resample in ['nearest']" in str(err.value)

    def test_variable_by_standard_name_checked(self, nz, mock_stage):
        with pytest.raises(ToolError):
            server.stage_query(
                datasource_id=NZ,
                variables=["sea_surface_wave_significant_height"],
                aggregate_operations=["sum"],
            )

    def test_no_variables_checks_all_and_groups_directions(self, nz, mock_stage):
        with pytest.raises(ToolError) as err:
            server.stage_query(datasource_id=NZ, aggregate_operations=["mean"])
        msg = str(err.value)
        assert "dpm, dpmsea, pdir1" in msg
        assert "every variable was checked" in msg

    def test_valid_operations_pass(self, nz, mock_stage):
        parsed = json.loads(
            server.stage_query(datasource_id=NZ, variables=["hs"], aggregate_operations=["max", "mean"])
        )
        assert parsed["staged"] is True and parsed["tier"] == "governed"

    def test_unreadable_metadata_keeps_todays_behaviour(self, mock_conn, mock_stage):
        mock_conn.get_datasource.side_effect = server.DatameshQueryError("down")
        parsed = json.loads(
            server.stage_query(datasource_id=NZ, variables=["hs"], aggregate_operations=["sum"])
        )
        assert parsed["staged"] is True
        assert parsed["semantic_coverage"] == "none" and parsed["tier"] == "ungoverned"

    def test_unclassified_variable_is_not_checked(self, mock_conn, mock_stage):
        mock_conn.get_datasource.return_value = _mock_datasource(
            id="x", variables={"q": {"dims": ["time"], "attrs": {}}}
        )
        parsed = json.loads(
            server.stage_query(datasource_id="x", variables=["q"], aggregate_operations=["sum"])
        )
        assert parsed["staged"] is True
        assert parsed["semantic_coverage"] == "none"
        assert parsed["semantic_unclassified"] == ["q"]


class TestResultFields:
    def test_stage_summary_units_and_tier(self, nz, mock_stage):
        parsed = json.loads(server.stage_query(datasource_id=NZ, variables=["hs", "tps"]))
        assert parsed["units"] == {"hs": "m", "tps": "s"}
        assert parsed["datasource_id"] == NZ
        assert (parsed["semantic_coverage"], parsed["tier"]) == ("full", "governed")

    def test_query_units_and_cycle_time(self, nz, mock_stage):
        ds = xr.Dataset(
            {"hs": (("time",), np.array([1.0, 2.0]), {"units": "m"})},
            coords={"time": pd.date_range("2026-11-29T18:00", periods=2, freq="h")},
            attrs={"cycle": "2026-11-29T18:00:00"},
        )
        nz.query.return_value = ds
        parsed = json.loads(server.query_data(datasource_id=NZ, variables=["hs"]))
        assert parsed["units"] == {"hs": "m"}
        assert parsed["cycle_time"] == "2026-11-29T18:00:00"
        assert parsed["tier"] == "governed"

    def test_forecast_without_cycle_says_so(self, nz, mock_stage):
        nz.query.return_value = xr.Dataset({"hs": (("time",), np.array([1.0]))})
        parsed = json.loads(server.query_data(datasource_id=NZ, variables=["hs"]))
        assert parsed["cycle_time"] is None and "cycle_time_note" in parsed

    def test_one_metadata_fetch_per_caller_within_the_ttl(self, nz, mock_stage, monkeypatch):
        monkeypatch.setenv("DATAMESH_TOKEN", "tok-semantic-test")
        server.stage_query(datasource_id=NZ, variables=["hs"], aggregate_operations=["max"])
        server.stage_query(datasource_id=NZ, variables=["hs"], aggregate_operations=["mean"])
        assert nz.get_datasource.call_count == 1

    def test_no_metadata_units_come_from_the_data(self, mock_conn, mock_stage):
        mock_conn.query.return_value = xr.Dataset(
            {"hs": (("time",), np.array([1.0]), {"units": "m"})}
        )
        parsed = json.loads(server.query_data(datasource_id="test-ds"))
        assert parsed["units"] == {"hs": "m"}
        assert parsed["tier"] == "ungoverned"


class TestDatasourceInfo:
    def test_summary_lists_kinds_and_allowed_operations(self, nz):
        parsed = json.loads(server.get_datasource_info(NZ))
        sem = parsed["semantic"]
        assert sem["kinds"]["dpm"] == "direction"
        assert sem["allowed"]["direction"]["time"] == ["nearest"]
        assert "sum" not in sem["allowed"]["state"]["time"]
        assert parsed["semantic_coverage"] == "full"

    def test_full_is_the_record_as_served(self, nz):
        parsed = json.loads(server.get_datasource_info(NZ, detail="full"))
        assert "semantic" not in parsed
