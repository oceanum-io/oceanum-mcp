"""bbox-aware re-ranking of search_catalog results.

The catalog ranks by text alone, so with a bbox a regional dataset of the
area can rank below global ones and miss the page. With both search text and
a bbox, search_catalog ranks deeper and moves up to three strong, regional
matches into the page.
"""

from __future__ import annotations

import json
import math
from typing import Any

import oceanum_mcp.servers.datamesh.server as server
import pytest

from tests.test_servers.test_datamesh import _mock_catalog, _mock_datasource

NORTH_SEA = [-4, 51, 9, 61]
GLOBAL = (0.0, -77.5, 360.0, 77.5)
WEURO = (-11.0, 48.5, 13.0, 61.0)
DUTCH = (3.0, 51.4, 4.75, 53.05)


def _ds(
    id: str,
    bounds: tuple[float, float, float, float] | None = GLOBAL,
    *,
    name: str = "",
    description: str = "",
    tags: list[str] | None = None,
) -> Any:
    return _mock_datasource(
        id=id, name=name, description=description, tags=tags or [], bounds=bounds
    )


def _terms(search: str) -> list[list[str]]:
    return server._search_terms(search)


def _ids(datasources: list[Any]) -> list[str]:
    return [ds.id for ds in datasources]


class TestStrongMatch:
    def test_description_only_is_not_strong(self):
        ds = _ds(
            "oceanum_wave_weuro_grid",
            description="Bathymetry from GEBCO 2023.",
            tags=["wave", "hindcast"],
        )
        terms = _terms("gebco")
        assert server._matches_text(ds, terms)
        assert not server._matches_strongly(ds, terms)

    def test_id_name_tags_and_variables_count(self):
        ds = _mock_datasource(
            id="oceanum_wave_weuro_grid",
            name="Western Europe hindcast",
            tags=["nora3"],
            dataschema=type("Schema", (), {"data_vars": {"hs": {}}})(),
        )
        assert server._matches_strongly(ds, _terms("wave hindcast nora3 hs"))
        assert not server._matches_strongly(ds, _terms("wave forecast"))

    def test_labels_do_not_count(self):
        ds = _mock_datasource(id="x", labels=["wave"])
        assert server._matches_text(ds, _terms("wave"))
        assert not server._matches_strongly(ds, _terms("wave"))

    def test_compound_tag_counts_only_whole(self):
        ds = _ds(
            "cmems_mod_nws_wav_anfc",
            tags=["forecast", "wind-wave-significant-height", "north_sea"],
        )
        # "wind" is only part of a wave tag: not a wind dataset.
        assert not server._matches_strongly(ds, _terms("wind forecast"))
        # Every word of the tag is in the search: it counts.
        assert server._matches_strongly(ds, _terms("north sea forecast"))
        assert server._matches_strongly(
            ds, _terms("wind wave significant height forecast")
        )

    def test_plural_and_alternatives(self):
        ds = _ds("x", tags=["waves"])
        assert server._matches_strongly(ds, _terms("wave"))
        assert server._matches_strongly(ds, _terms("tide or waves"))
        assert not server._matches_strongly(ds, _terms("tide"))


class TestCoverage:
    @staticmethod
    def cover(bbox: list[float], bounds: tuple[float, float, float, float]) -> float:
        box = server._bbox_box(bbox)
        assert box is not None
        return server._bbox_cover(box, bounds)

    def test_regional_bounds_inside(self):
        assert self.cover(NORTH_SEA, WEURO) == pytest.approx(1.0)
        assert self.cover(NORTH_SEA, DUTCH) < 0.05

    def test_global_0_360_covers_bbox_west_of_0(self):
        assert self.cover(NORTH_SEA, (0.0, -90.0, 360.0, 90.0)) == pytest.approx(1.0)

    def test_0_to_359_75_span_straddling_0(self):
        # 0..359.75 leaves only a 0.25-degree gap just west of 0.
        cover = self.cover(NORTH_SEA, (0.0, -90.0, 359.75, 90.0))
        assert cover == pytest.approx(12.75 / 13)

    def test_bbox_in_0_360_against_bounds_in_minus180_180(self):
        # [356, ..., 9]: east < west, the same North Sea box written 0..360.
        assert self.cover([356, 51, 9, 61], WEURO) == pytest.approx(1.0)
        assert self.cover([356, 51, 369, 61], WEURO) == pytest.approx(1.0)

    def test_antimeridian_bbox_is_one_box(self):
        box = server._bbox_box([175, -45, -175, -35])
        assert box == (175, -45, 185, -35)
        # Bounds in 0..360 and in -180..180 across the antimeridian.
        assert server._bbox_cover(box, (160.0, -50.0, 190.0, -30.0)) == 1.0
        assert server._bbox_cover(box, (-180.0, -50.0, -170.0, -30.0)) == 0.5
        assert server._bbox_cover(box, (165.0, -50.0, 180.0, -30.0)) == 0.5

    def test_overlaps_summed_and_clamped(self):
        # Overlapping shifted copies never count the box twice.
        box = server._bbox_box([-180, -10, 180, 10])
        assert server._bbox_cover(box, (-178.0, -90.0, 350.0, 90.0)) == 1.0

    def test_point_and_line_bbox_widened(self):
        point = server._bbox_box([3, 55, 3, 55])
        assert point is not None
        west, south, east, north = point
        assert east - west == pytest.approx(0.01)
        assert north - south == pytest.approx(0.01)
        assert server._bbox_cover(point, WEURO) == pytest.approx(1.0)
        line = server._bbox_box([3, 52, 3, 58])
        assert line is not None
        assert server._bbox_cover(line, WEURO) == pytest.approx(1.0)
        assert server._bbox_box([180, 0, -180, 10]) is not None

    @pytest.mark.parametrize(
        "bbox",
        [[0, 10, 1, 5], [math.nan, 0, 1, 1], [0, 0, math.inf, 1], [1, 2, 3], None],
    )
    def test_no_bbox_box(self, bbox):
        assert server._bbox_box(bbox) is None

    @pytest.mark.parametrize(
        "bounds",
        [(3.0, 55.0, 3.0, 55.0), (3.0, 52.0, 3.0, 58.0), (3.0, 55.0, 9.0, 55.0), None],
    )
    def test_point_or_line_bounds_are_no_box(self, bounds):
        assert server._ds_box(_ds("gauge", bounds)) is None


def _rerank(datasources: list[Any], search: str, limit: int) -> tuple[list[str], int]:
    page, moved = server._rerank_regional(datasources, _terms(search), NORTH_SEA, limit)
    return _ids(page), moved


class TestRerank:
    def test_promotes_into_weak_slots_global_first(self):
        catalog = [
            _ds("wave_glob_1", tags=["wave"]),
            _ds("other_regional_2", WEURO),  # regional-covering: kept
            _ds("other_glob_3"),
            _ds("other_dutch_4", DUTCH),
            _ds("wave_dutch_5", DUTCH),
            _ds("wave_weuro_6", WEURO),
            _ds("other_weuro_7", WEURO),
            _ds("wave_weuro_8", WEURO),
        ]
        ids, moved = _rerank(catalog, "wave", 5)
        # Slots: other_glob_3 (global) then other_dutch_4; moved datasets
        # keep their relative order.
        assert ids == [
            "wave_glob_1",
            "other_regional_2",
            "wave_weuro_6",
            "wave_weuro_8",
            "wave_dutch_5",
        ]
        assert moved == 2

    def test_at_most_three_promoted(self):
        catalog = [_ds("wave_1")] + [_ds(f"other_{i}") for i in range(5)]
        catalog += [_ds(f"wave_weuro_{i}", WEURO) for i in range(5)]
        ids, moved = _rerank(catalog, "wave", 6)
        assert moved == 3
        assert ids == [
            "wave_1",
            "other_0",
            "other_1",
            "wave_weuro_0",
            "wave_weuro_1",
            "wave_weuro_2",
        ]

    def test_first_hit_never_evicted(self):
        catalog = [_ds("other_glob_1"), _ds("wave_dutch_2", DUTCH)]
        catalog += [_ds("wave_weuro_3", WEURO)]
        assert _rerank(catalog, "wave", 2) == (["other_glob_1", "wave_dutch_2"], 0)

    def test_strong_hits_never_evicted(self):
        catalog = [
            _ds("wave_glob_1"),
            _ds("wave_weuro_2", WEURO),
            _ds("wave_glob_3"),
            _ds("wave_dutch_4", DUTCH),
            _ds("wave_weuro_5", WEURO),
        ]
        ids, moved = _rerank(catalog, "wave", 4)
        assert (ids, moved) == (_ids(catalog[:4]), 0)

    def test_no_regional_hit_displaces_one_strong_global(self):
        # Every hit is a strong match and none covers the bbox regionally:
        # the first candidate takes the lowest-ranked strong global hit's
        # place, never the page's first global hit.
        catalog = [
            _ds("wave_dutch_1", DUTCH),
            _ds("wave_glob_2"),
            _ds("wave_dutch_3", DUTCH),
            _ds("wave_glob_4"),
            _ds("wave_glob_5"),
            _ds("wave_dutch_6", DUTCH),
            _ds("wave_weuro_7", WEURO),
            _ds("wave_weuro_8", WEURO),
        ]
        ids, moved = _rerank(catalog, "wave", 6)
        assert moved == 1
        assert ids == [
            "wave_dutch_1",
            "wave_glob_2",
            "wave_dutch_3",
            "wave_glob_4",
            "wave_weuro_7",
            "wave_dutch_6",
        ]

    def test_single_global_is_kept(self):
        catalog = [
            _ds("wave_dutch_1", DUTCH),
            _ds("wave_glob_2"),
            _ds("wave_dutch_3", DUTCH),
            _ds("wave_weuro_4", WEURO),
        ]
        assert _rerank(catalog, "wave", 3) == (_ids(catalog[:3]), 0)

    def test_description_only_candidate_not_promoted(self):
        catalog = [
            _ds("gebco_2021", tags=["bathymetry"]),
            _ds("other_glob_2"),
            _ds("wave_weuro_3", WEURO, description="Depths from GEBCO."),
        ]
        assert _rerank(catalog, "gebco", 2) == (["gebco_2021", "other_glob_2"], 0)

    def test_short_catalog_unchanged(self):
        catalog = [_ds("other_1"), _ds("wave_weuro_2", WEURO)]
        assert _rerank(catalog, "wave", 2) == (["other_1", "wave_weuro_2"], 0)


def _search(mock_conn, datasources, **kwargs) -> dict[str, Any]:
    mock_conn.get_catalog.return_value = _mock_catalog(datasources)
    return json.loads(server.search_catalog(**kwargs))


class TestSearchCatalogRerank:
    CATALOG = [
        _ds("wave_glob_1"),
        _ds("other_glob_2"),
        _ds("wave_weuro_3", WEURO),
    ]

    def test_bbox_and_search_fetch_deeper_and_rerank(self, mock_conn):
        out = _search(
            mock_conn, list(self.CATALOG), search="wave", bbox=NORTH_SEA, limit=2
        )
        assert mock_conn.get_catalog.call_args.kwargs["limit"] == 60
        assert [r["id"] for r in out["results"]] == ["wave_glob_1", "wave_weuro_3"]
        assert out["count"] == 2
        assert out["reranked"] == 1
        # Counts describe the returned page, not the deeper candidate set.
        assert out["text_matches"] == 2
        assert "text_note" not in out
        assert "scope" not in out
        assert out["note"].startswith("Result count equals the limit (2)")

    def test_text_note_describes_reranked_page(self, mock_conn):
        catalog = [
            _ds("wave_glob_1"),
            _ds("other_glob_2"),
            _ds("other_glob_3"),
            _ds("wave_weuro_4", WEURO),
        ]
        out = _search(mock_conn, catalog, search="wave", bbox=NORTH_SEA, limit=3)
        assert [r["id"] for r in out["results"]] == [
            "wave_glob_1",
            "other_glob_2",
            "wave_weuro_4",
        ]
        assert out["text_matches"] == 2
        assert out["text_note"].startswith("2 of the 3 results contain")

    def test_limit_above_candidates(self, mock_conn):
        _search(mock_conn, [], search="wave", bbox=NORTH_SEA, limit=100)
        assert mock_conn.get_catalog.call_args.kwargs["limit"] == 100

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"search": "wave"},
            {"bbox": NORTH_SEA},
            {"search": "-wave", "bbox": NORTH_SEA},
        ],
    )
    def test_without_bbox_and_search_unchanged(self, mock_conn, kwargs):
        out = _search(mock_conn, list(self.CATALOG), limit=2, **kwargs)
        assert mock_conn.get_catalog.call_args.kwargs["limit"] == 2
        assert "reranked" not in out
        # The connector's own limit applies; nothing is truncated or moved.
        assert [r["id"] for r in out["results"]] == _ids(self.CATALOG)

    def test_no_bbox_keeps_catalog_wording(self, mock_conn):
        catalog = [_ds("wave_glob_1"), _ds("other_glob_2"), _ds("other_3")]
        out = _search(mock_conn, catalog, search="wave", limit=3)
        assert "reranked" not in out
        assert out["text_note"].startswith(
            "1 of the catalog's 3 closest results contain"
        )

    def test_unusable_bbox_keeps_limit(self, mock_conn):
        _search(mock_conn, [], search="wave", bbox=[0, 10, 5, 5], limit=5)
        assert mock_conn.get_catalog.call_args.kwargs["limit"] == 5

    def test_reranked_counts_only_shown(self, mock_conn, monkeypatch):
        catalog = [
            _ds("wave_glob_1"),
            _ds("other_glob_2"),
            _ds("other_glob_3"),
            _ds("wave_weuro_4", WEURO),
        ]
        # The budget admits two results: the moved one, in slot 3, is cut.
        monkeypatch.setattr(server, "_within_budget", lambda results, budget: 2)
        out = _search(mock_conn, catalog, search="wave", bbox=NORTH_SEA, limit=3)
        assert [r["id"] for r in out["results"]] == ["wave_glob_1", "other_glob_2"]
        assert out["omitted"] == 1
        assert "reranked" not in out
