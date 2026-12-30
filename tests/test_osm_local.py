"""Check travel direction and geometry on a synthetic local OSM segment."""

import sys
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from shapely.geometry import LineString, box

from routee.transit import osm_local
from routee.transit.osm_states import state_pbf_path


@pytest.mark.parametrize(
    ("oneway", "junction", "expected_edges"),
    [
        ("-1", None, [(2, 1)]),
        ("reverse", None, [(2, 1)]),
        (" ReVeRsE ", "roundabout", [(2, 1)]),
        ("yes", None, [(1, 2)]),
        ("no", None, [(1, 2), (2, 1)]),
        (None, None, [(1, 2), (2, 1)]),
        (None, "roundabout", [(1, 2)]),
    ],
)
def test_local_edge_direction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    oneway: str | None,
    junction: str | None,
    expected_edges: list[tuple[int, int]],
) -> None:
    """Build a graph from pyrosm-style rows without downloading an extract."""
    coords = [(0, 0), (1, 2), (3, 1)]
    nodes = pd.DataFrame({"id": [1, 2], "lon": [0, 3], "lat": [0, 1]})
    ways = pd.DataFrame(
        [
            {
                "id": 42,
                "u": 1,
                "v": 2,
                "oneway": oneway,
                "junction": junction,
                "length": 123.5,
                "highway": "primary",
                "geometry": LineString(coords),
            }
        ]
    )
    pyrosm = Mock()
    pyrosm.OSM.return_value.get_network.return_value = nodes, ways
    monkeypatch.setitem(sys.modules, "pyrosm", pyrosm)
    monkeypatch.setattr(osm_local, "states_for_polygon", lambda *_: ["utah"])
    state_pbf_path("utah", tmp_path).touch()

    graph = osm_local.graph_from_local_pbf(
        box(-1, -1, 4, 3), tmp_path, download_missing=False
    )

    assert sorted(graph.edges()) == expected_edges
    for u, v, attrs in graph.edges(data=True):
        assert attrs["oneway"] is (len(expected_edges) == 1)
        assert attrs["osmid"] == 42
        assert attrs["length"] == 123.5
        assert attrs["highway"] == "primary"
        assert list(attrs["geometry"].coords) == (coords if u == 1 else coords[::-1])
