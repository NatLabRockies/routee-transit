import unittest
from unittest.mock import MagicMock, patch

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from routee.transit.gtfs_processing import (
    add_stop_flags_to_shape,
    build_corridor_polygon,
    copy_transit_config,
    estimate_trip_timestamps,
    extend_trip_traces,
    upsample_shape,
)


class TestGTFSProcessing(unittest.TestCase):
    def test_upsample_shape(self) -> None:
        # Create a simple shape with 2 points
        df = pd.DataFrame(
            {
                "shape_pt_lat": [40.0, 40.1],
                "shape_pt_lon": [-105.0, -105.1],
                "shape_id": ["S1", "S1"],
            }
        )

        upsampled = upsample_shape(df)

        # In upsample_shape, the timestamp is used as index then reset_index(drop=True) is called
        # so it's not in the columns anymore, but it's used for resampling.
        # Let's verify shape_dist_traveled is present and interpolated.
        self.assertIn("shape_dist_traveled", upsampled.columns)
        self.assertEqual(upsampled["shape_id"].iloc[0], "S1")
        # Ensure it's roughly 1Hz (depends on distance and 30km/h assumption)
        # Distance is roughly 14km, at 30km/h (8.33 m/s) it should be around 1700 samples
        self.assertGreater(len(upsampled), 1000)

    def test_add_stop_flags_to_shape(self) -> None:
        trip_shape_df = pd.DataFrame(
            {
                "trip_id": ["T1", "T1", "T1"],
                "shape_pt_lon": [-105.0, -105.05, -105.1],
                "shape_pt_lat": [40.0, 40.05, 40.1],
                "coordinate_id": [0, 1, 2],
            }
        )

        stop_times_ext = pd.DataFrame(
            {
                "trip_id": ["T1", "T1"],
                "stop_lon": [-105.0, -105.1],
                "stop_lat": [40.0, 40.1],
            }
        )

        result = add_stop_flags_to_shape(trip_shape_df, stop_times_ext)

        self.assertIn("with_stop", result.columns)
        self.assertEqual(result.iloc[0]["with_stop"], 1)
        self.assertEqual(result.iloc[1]["with_stop"], 0)
        self.assertEqual(result.iloc[2]["with_stop"], 1)

    def test_estimate_trip_timestamps(self) -> None:
        df = pd.DataFrame(
            {
                "shape_dist_traveled": [0, 500, 1000],
                "start_time": ["08:00:00", "08:00:00", "08:00:00"],
                "end_time": ["08:10:00", "08:10:00", "08:10:00"],
            }
        )

        result = estimate_trip_timestamps(df)

        self.assertIn("timestamp", result.columns)
        self.assertIn("hour", result.columns)
        self.assertIn("minute", result.columns)

        # 50% distance should be 50% time (08:05:00)
        self.assertEqual(result.iloc[1]["timestamp"], pd.Timedelta(hours=8, minutes=5))

    @patch("routee.transit.gtfs_processing.mp.Pool")
    def test_extend_trip_traces(self, mock_pool_cls: MagicMock) -> None:
        # Setup mock Feed
        mock_feed = MagicMock()
        mock_feed.stop_times = pd.DataFrame(
            {"trip_id": ["T1"], "stop_sequence": [1], "stop_id": ["S1"]}
        )
        mock_feed.stops = pd.DataFrame(
            {"stop_id": ["S1"], "stop_lat": [40.0], "stop_lon": [-105.0]}
        )

        trips_df = pd.DataFrame(
            {
                "trip_id": ["T1"],
                "shape_id": ["SH1"],
                "start_time": ["08:00:00"],
                "end_time": ["08:10:00"],
            }
        )

        matched_shapes_df = pd.DataFrame(
            {"shape_id": ["SH1", "SH1"], "shape_dist_traveled": [0, 1000]}
        )

        # Mocking the pool.map to just return the input list
        mock_pool = MagicMock()
        mock_pool_cls.return_value.__enter__.return_value = mock_pool
        mock_pool.map.side_effect = lambda func, items: [func(item) for item in items]

        result = extend_trip_traces(
            trips_df, matched_shapes_df, mock_feed, n_processes=1
        )

        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn("timestamp", result.columns)
        self.assertEqual(result.iloc[0]["trip_id"], "T1")


class TestBuildCorridorPolygon(unittest.TestCase):
    def _shapes(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "shape_id": ["a", "a"],
                "shape_pt_lon": [-105.0, -105.01],
                "shape_pt_lat": [39.7, 39.71],
            }
        )

    def test_corridor_covers_shape(self) -> None:
        poly = build_corridor_polygon(self._shapes())
        self.assertTrue(poly.contains(Point(-105.0, 39.7)))

    def test_empty_shapes_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_corridor_polygon(pd.DataFrame(columns=["shape_id"]))

    def test_depot_geodataframe_covers_both_od_endpoints(self) -> None:
        # A depot frame is a GeoDataFrame whose *active* geometry is only the stop
        # side, but it declares the depot on a separate geometry_destination column.
        # Both endpoints must land inside the corridor — the corridor is built from the
        # declared O-D columns, never the frame's active geometry or bounding box, so
        # the far depot is never dropped.
        depot = gpd.GeoDataFrame(
            {
                "geometry_origin": [Point(-105.0, 39.7)],
                "geometry_destination": [Point(-104.5, 39.4)],
            },
            geometry=[Point(-105.0, 39.7)],
            crs="EPSG:4326",
        )
        poly = build_corridor_polygon(self._shapes(), extra_geoms=[depot])
        self.assertTrue(poly.contains(Point(-105.0, 39.7)))
        self.assertTrue(poly.contains(Point(-104.5, 39.4)))

    def test_extra_geom_without_od_columns_raises(self) -> None:
        # An extra geom must explicitly declare its O-D endpoints. A frame carrying only
        # an active geometry (and no geometry_origin/geometry_destination) is rejected
        # loudly rather than silently buffering its bounding box.
        plain = gpd.GeoDataFrame(
            {"id": [1]},
            geometry=[Point(-104.5, 39.4)],
            crs="EPSG:4326",
        )
        with self.assertRaises(ValueError):
            build_corridor_polygon(self._shapes(), extra_geoms=[plain])

    def test_none_extra_geom_raises(self) -> None:
        # A None entry signals a caller bug — fail loudly instead of silently skipping.
        with self.assertRaises(TypeError):
            build_corridor_polygon(self._shapes(), extra_geoms=[None])

    def test_non_dataframe_extra_geom_raises(self) -> None:
        # A non-(Geo)DataFrame entry is a contract violation, not something to skip.
        with self.assertRaises(TypeError):
            build_corridor_polygon(self._shapes(), extra_geoms=[Point(-105.0, 39.7)])

    def test_empty_extra_geom_raises(self) -> None:
        # An empty but well-formed frame should never reach here (callers omit empties);
        # surfacing it loudly catches an upstream problem rather than shrinking the
        # corridor silently.
        empty = gpd.GeoDataFrame(
            {"geometry_origin": [], "geometry_destination": []},
            geometry="geometry_origin",
            crs="EPSG:4326",
        )
        with self.assertRaises(ValueError):
            build_corridor_polygon(self._shapes(), extra_geoms=[empty])


class TestCopyTransitConfig(unittest.TestCase):
    def test_copy_transit_config_filters_both_energy_and_stop_penalty_models(
        self,
    ) -> None:
        import tempfile
        from pathlib import Path
        from typing import Any

        import tomlkit

        with tempfile.TemporaryDirectory() as tmpdir:
            params = MagicMock()
            params.output_directory = Path(tmpdir)

            copy_transit_config(params, vehicle_models=["Transit_Bus_Battery_Electric"])

            output_path = Path(tmpdir) / "transit_energy.toml"
            self.assertTrue(output_path.exists())
            config: dict[str, Any] = tomlkit.loads(
                output_path.read_text(encoding="utf-8")
            ).unwrap()
            models: list[dict[str, Any]] = config["search"]["traversal"]["models"]

            energy_models = [m for m in models if m.get("type") == "energy"]
            stop_models = [m for m in models if m.get("type") == "transit_stop_penalty"]
            self.assertEqual(len(energy_models), 1)
            self.assertEqual(len(stop_models), 1)
            self.assertEqual(
                list(energy_models[0]["vehicle_input_files"]),
                ["vehicles/Transit_Bus_Battery_Electric.json"],
            )
            self.assertEqual(
                list(stop_models[0]["vehicle_input_files"]),
                ["vehicles/Transit_Bus_Battery_Electric.json"],
            )


if __name__ == "__main__":
    unittest.main()
