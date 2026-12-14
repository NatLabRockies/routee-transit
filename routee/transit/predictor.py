"""
Transit energy prediction from GTFS data.

This module provides the main GTFSEnergyPredictor class, which encapsulates
the complete workflow for predicting transit bus energy consumption from GTFS data.
"""

from __future__ import annotations

import filecmp
import json
import logging
import multiprocessing as mp
import shutil
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, cast

if TYPE_CHECKING:
    from nrel.routee.compass.io.generate_dataset import HookParameters

import geopandas as gpd
import pandas as pd
import tomlkit
from gtfsblocks import Feed, filter_blocks_by_route
from nrel.routee.compass.io.generate_dataset import GeneratePipelinePhase
from nrel.routee.compass.map_matching.utils import match_result_to_geopandas

from routee.transit.compass_app import TransitCompassApp
from routee.transit.compass_config import (
    copy_custom_vehicle_models,
    copy_transit_config,
    read_configured_vehicle_models,
    sanitize_grade_table,
)
from routee.transit.deadhead_router import (
    create_deadhead_shapes,
    gtfs_time_to_query_time,
)
from routee.transit.depot_deadhead import (
    create_depot_deadhead_stops,
    create_depot_deadhead_trips,
    infer_depot_trip_endpoints,
)
from routee.transit.gtfs_processing import (
    build_corridor_polygon,
    extend_trip_traces,
    load_gtfs_feed,
    timedelta_to_gtfs_time,
    upsample_shape,
    write_gtfs_stops,
)
from routee.transit.mid_block_deadhead import (
    create_mid_block_deadhead_stops,
    create_mid_block_deadhead_trips,
)
from routee.transit.ntd import load_ntd_facilities, match_agency_to_ntd
from routee.transit.osm_local import graph_from_local_pbf, local_pbf_dir
from routee.transit.osm_network import graph_from_polygon_with_retry
from routee.transit.results import (
    BLOCK_ROUTE_LIST_COLUMNS,
    aggregate_block_predictions,
    build_route_shapes,
    build_trip_dates,
    usable_block_ids,
)
from routee.transit.speed_model import (
    DEFAULT_SPEED_MODEL_DIR,
    SPEED_TRACE_MODEL_CONFIG,
    insert_transit_speed_config,
    patch_vehicle_speed_feature,
    write_transit_speed_model,
)
from routee.transit.thermal_energy import add_HVAC_energy
from routee.transit.tods_export import write_tods_deadhead
from routee.transit.vehicle_specs import (
    GGE_PER_GALLON_DIESEL,
    KWH_PER_GALLON_DIESEL,
    KWH_PER_GGE,
    load_vehicle_specs,
    save_vehicle_specs_csv,
)

logger = logging.getLogger(__name__)

MI_PER_KM = 0.6213712
MILES_PER_GALLON_TO_KWH = KWH_PER_GGE  # backward-compatible alias


def _speed_model_cache_is_valid(cache_dir: Path, speed_model_dir: Path) -> bool:
    """Return whether a cached CompassApp contains the requested speed model."""
    source_model = speed_model_dir / "tuned_rf_speed_model.onnx"
    source_manifest = speed_model_dir / "tuned_rf_speed_model_manifest.json"
    cached_model = cache_dir / "transit_speed_model.onnx"
    cached_manifest = cache_dir / "transit_speed_model_manifest.json"
    edge_traces = cache_dir / "transit_speed_edge_traces.bin"
    traces = cache_dir / "transit_speed_traces.bin"

    required = (
        source_model,
        source_manifest,
        cached_model,
        cached_manifest,
        edge_traces,
        traces,
    )
    if not all(path.is_file() for path in required):
        return False
    if not filecmp.cmp(source_model, cached_model, shallow=False):
        return False
    if not filecmp.cmp(source_manifest, cached_manifest, shallow=False):
        return False

    if (
        edge_traces.stat().st_size == 0
        or edge_traces.stat().st_size % 4
        or traces.stat().st_size == 0
        or traces.stat().st_size % (12 * 4)
    ):
        return False

    config = tomlkit.loads((cache_dir / "transit_energy.toml").read_text())
    models = config.get("search", {}).get("traversal", {}).get("models", [])
    return (
        any(
            model.get("type") == "transit_speed" and model.get("format_version") == 2
            for model in models
        )
        and not any(model.get("type") == "speed" for model in models)
        and any(
            model.get("type") == "transit_energy"
            and model.get("speed_feature_name") == "transit_speed"
            for model in models
        )
    )


def _clear_cache_dir(cache_dir: Path) -> None:
    """Move a stale CompassApp cache aside via a parent-directory rename and clean it up.

    Renaming within the same parent directory only requires write/execute permission on
    ``cache_dir.parent``, unlike ``shutil.rmtree(cache_dir)`` which requires write/execute
    permission on every directory inside ``cache_dir``. On shared multi-user HPC
    directories where another user created ``cache_dir`` with ``0755`` subdirectories,
    moving the directory aside first lets Compass rebuild cleanly at ``cache_dir`` even
    when deleting the stale copy fails with ``PermissionError``.

    TODO(NatLabRockies/routee-compass#610): Temporary workaround until
    https://github.com/NatLabRockies/routee-compass/pull/610 (switching ``shutil.copy``
    to ``shutil.copyfile`` in ``generate_dataset.py``) is included in a released
    ``nrel.routee.compass`` version and bumped in ``pyproject.toml``. Once released,
    remove this helper (and the ``shutil``/``uuid`` imports), remove the pre-rebuild
    cache-clearing block in ``GTFSEnergyPredictor.load_compass_app`` so
    ``TransitCompassApp.from_graph(..., overwrite=clear_existing_cache)`` overwrites
    files in place, and remove the stale-cache rename/deletion tests in
    ``tests/test_speed_model.py``.
    """
    stale_dir = cache_dir.with_name(f"{cache_dir.name}.stale.{uuid.uuid4().hex}")
    cache_dir.rename(stale_dir)
    try:
        shutil.rmtree(stale_dir)
    except PermissionError as exc:
        logger.warning(
            f"Moved stale CompassApp cache to {stale_dir} but could not delete it "
            f"due to permissions ({exc}); remove it manually as the original owner"
        )


# Vehicle model configuration: maps model names to their CompassApp traversal summary fields.
# "gge_per_unit" converts one unit of the fuel into gasoline gallon equivalents (GGE),
# enabling a common MPGe efficiency metric across all powertrain types.
# To add CNG: gge_per_unit = 1.0 (if energy is already reported in GGE)
# To add hydrogen fuel cell: gge_per_unit ≈ 1.019 per kg (DOE AFDC)
VEHICLE_MODELS: dict[str, dict[str, str | float]] = {
    # Stock models shipped with RouteE-Compass (Diesel reports gallons).
    "Transit_Bus_Battery_Electric": {
        "energy_field": "trip_energy_electric",
        "unit": "kWh",
        "gge_per_unit": 1.0 / KWH_PER_GGE,
    },
    "Transit_Bus_Diesel": {
        "energy_field": "trip_energy_liquid",
        "unit": "gallons_diesel",
        "gge_per_unit": GGE_PER_GALLON_DIESEL,
    },
    # Custom models bundled with RouteE-Transit. The powertrain models output
    # energy in kWh; ``kwh_per_output_unit`` converts that raw kWh into the
    # reported fuel ``unit`` at prediction time (BEVs stay in kWh; combustion
    # buses convert to gallons diesel / GGE so downstream code sees fuel units).
    "Transit_Bus_Electric_40ft_300kWh": {
        "energy_field": "trip_energy_electric",
        "unit": "kWh",
        "gge_per_unit": 1.0 / KWH_PER_GGE,
    },
    "Transit_Bus_Electric_60ft_600kWh": {
        "energy_field": "trip_energy_electric",
        "unit": "kWh",
        "gge_per_unit": 1.0 / KWH_PER_GGE,
    },
    # --- Superseded by gradeit02-trained replacements below. Commented out
    # (not deleted) so the old generic bundled models can be restored by
    # uncommenting these and commenting out/removing the gradeit02 block.
    # "Transit_Bus_Diesel_40ft": {
    #     "energy_field": "trip_energy_liquid",
    #     "unit": "gallons_diesel",
    #     "gge_per_unit": GGE_PER_GALLON_DIESEL,
    #     "kwh_per_output_unit": KWH_PER_GALLON_DIESEL,
    # },
    # "Transit_Bus_Diesel_60ft": {
    #     "energy_field": "trip_energy_liquid",
    #     "unit": "gallons_diesel",
    #     "gge_per_unit": GGE_PER_GALLON_DIESEL,
    #     "kwh_per_output_unit": KWH_PER_GALLON_DIESEL,
    # },
    # "Transit_Bus_CNG_40ft": {
    #     "energy_field": "trip_energy_liquid",
    #     "unit": "kWh",
    #     "gge_per_unit": 1.0 / KWH_PER_GGE,
    # },
    # "Transit_Bus_CNG_60ft": {
    #     "energy_field": "trip_energy_liquid",
    #     "unit": "kWh",
    #     "gge_per_unit": 1.0 / KWH_PER_GGE,
    # },
    # "Transit_Bus_Hybrid_40ft": {
    #     "energy_field": "trip_energy_liquid",
    #     "unit": "gallons_diesel",
    #     "gge_per_unit": GGE_PER_GALLON_DIESEL,
    #     "kwh_per_output_unit": KWH_PER_GALLON_DIESEL,
    # },
    # "Transit_Bus_Hybrid_60ft": {
    #     "energy_field": "trip_energy_liquid",
    #     "unit": "gallons_diesel",
    #     "gge_per_unit": GGE_PER_GALLON_DIESEL,
    #     "kwh_per_output_unit": KWH_PER_GALLON_DIESEL,
    # },
    # --- gradeit02-trained replacements (routee/transit/resources/vehicle_models_gradeit02) ---
    "Transit_Bus_Diesel_40ft": {
        "energy_field": "trip_energy_liquid",
        "unit": "gallons_diesel",
        "gge_per_unit": GGE_PER_GALLON_DIESEL,
        "kwh_per_output_unit": KWH_PER_GALLON_DIESEL,
    },
    "Transit_Bus_Diesel_60ft": {
        "energy_field": "trip_energy_liquid",
        "unit": "gallons_diesel",
        "gge_per_unit": GGE_PER_GALLON_DIESEL,
        "kwh_per_output_unit": KWH_PER_GALLON_DIESEL,
    },
    "Transit_Bus_CNG_40ft": {
        "energy_field": "trip_energy_liquid",
        "unit": "gallons_gasoline",
        "gge_per_unit": 1.0,
        "kwh_per_output_unit": KWH_PER_GGE,
    },
    "Transit_Bus_CNG_60ft": {
        "energy_field": "trip_energy_liquid",
        "unit": "gallons_gasoline",
        "gge_per_unit": 1.0,
        "kwh_per_output_unit": KWH_PER_GGE,
    },
    "Transit_Bus_Diesel_Hybrid_40ft": {
        "energy_field": "trip_energy_liquid",
        "unit": "gallons_diesel",
        "gge_per_unit": GGE_PER_GALLON_DIESEL,
        "kwh_per_output_unit": KWH_PER_GALLON_DIESEL,
    },
    "Transit_Bus_Diesel_Hybrid_60ft": {
        "energy_field": "trip_energy_liquid",
        "unit": "gallons_diesel",
        "gge_per_unit": GGE_PER_GALLON_DIESEL,
        "kwh_per_output_unit": KWH_PER_GALLON_DIESEL,
    },
    "Transit_Bus_Electric_40ft_440kWh": {
        "energy_field": "trip_energy_electric",
        "unit": "kWh",
        "gge_per_unit": 1.0 / KWH_PER_GGE,
    },
    "Transit_Bus_Electric_40ft_550kWh": {
        "energy_field": "trip_energy_electric",
        "unit": "kWh",
        "gge_per_unit": 1.0 / KWH_PER_GGE,
    },
    "Transit_Bus_Electric_40ft_660kWh": {
        "energy_field": "trip_energy_electric",
        "unit": "kWh",
        "gge_per_unit": 1.0 / KWH_PER_GGE,
    },
    "Transit_Bus_Electric_60ft_660kWh": {
        "energy_field": "trip_energy_electric",
        "unit": "kWh",
        "gge_per_unit": 1.0 / KWH_PER_GGE,
    },
    "Transit_Bus_Electric_60ft_770kWh": {
        "energy_field": "trip_energy_electric",
        "unit": "kWh",
        "gge_per_unit": 1.0 / KWH_PER_GGE,
    },
    "Transit_Bus_Electric_60ft_880kWh": {
        "energy_field": "trip_energy_electric",
        "unit": "kWh",
        "gge_per_unit": 1.0 / KWH_PER_GGE,
    },
    "Coach_Bus_Diesel_45ft": {
        "energy_field": "trip_energy_liquid",
        "unit": "gallons_diesel",
        "gge_per_unit": GGE_PER_GALLON_DIESEL,
        "kwh_per_output_unit": KWH_PER_GALLON_DIESEL,
    },
    "Coach_Bus_Electric_45ft_389kWh": {
        "energy_field": "trip_energy_electric",
        "unit": "kWh",
        "gge_per_unit": 1.0 / KWH_PER_GGE,
    },
}


class GTFSEnergyPredictor:
    """
    Predict transit bus energy consumption from GTFS data.

    This class provides a complete workflow for RouteE-Transit, including:
    - Loading and filtering GTFS data
    - Adding deadhead trips (between trips and to/from depot)
    - Matching shapes to road networks (OpenStreetMap by default)
    - Adding road grade information
    - Predicting energy consumption with RouteE-Powertrain models
    - Adding HVAC energy impacts

    The class is designed to be easily extended via inheritance. For example, a
    subclass can override network matching methods to use a different road-network
    source instead of OSM.

    Typical usage:
        >>> predictor = GTFSEnergyPredictor(
        ...     gtfs_path="data/gtfs",
        ...     vehicle_models=["Transit_Bus_Electric_40ft_300kWh"],
        ... )
        >>> results = predictor.run(date="2023-08-02", routes=["205"])

    Step-by-step usage (revenue service only; deadhead requires ``run()``):
        >>> predictor.load_gtfs_data()
        >>> predictor.filter_trips(date="2023-08-02", routes=["205"])
        >>> predictor.add_trip_times()
        >>> predictor.load_compass_app()
        >>> results = predictor.predict_energy(add_hvac=True)

    For extending with custom network data:
        >>> class CustomNetworkPredictor(GTFSEnergyPredictor):
        ...     def _match_shapes_to_network(self, upsampled_shapes):
        ...         # Custom network matching logic
        ...         return matched_shapes

    Attributes:
        gtfs_path (Path): Path to GTFS feed directory
        n_processes (int): Number of parallel processes to use
        feed (Feed | None): Loaded GTFS feed object
        trips (pd.DataFrame): Trips DataFrame (initially all, can be filtered)
        shapes (pd.DataFrame): Shapes DataFrame for loaded trips
        matched_shapes (pd.DataFrame): Shapes matched to road network
        routee_inputs (pd.DataFrame): Link-level features for RouteE
        energy_predictions (dict[str, pd.DataFrame]): Energy predictions by vehicle model
    """

    def __init__(
        self,
        gtfs_path: str | Path,
        n_processes: int | None = None,
        compass_app: TransitCompassApp | None = None,
        output_dir: str | Path | None = None,
        vehicle_models: list[str] | None = None,
        overwrite: bool = True,
        feed_id: str | None = None,
        dataset_id: str | None = None,
        speed_model_dir: str | Path | None = None,
        explode_block_routes: bool = False,
    ) -> None:
        """
        Initialize the GTFSEnergyPredictor.

        Args:
            gtfs_path: Path to directory containing GTFS feed files.
                Depot locations are derived from the NTD Facility Inventory
                bundled with this package.  Only bus-operating agencies and
                depot-type facilities (maintenance/depot, combined
                admin+maintenance, service & inspection) are used; rail-only
                facilities are excluded.
            n_processes: Number of parallel processes for processing. Defaults to CPU count.
            compass_app: An optional pre-initialized CompassApp instance.
            output_dir: Directory for saving results and caching the CompassApp graph.
                If None, results are not persisted to disk.
            vehicle_models: List of vehicle model names to use for energy prediction
                (e.g., ``["Transit_Bus_Electric_40ft_300kWh", "Transit_Bus_Diesel_40ft"]``).
                If None, all supported models are used.
            overwrite: If True (default), regenerate the CompassApp graph and results
                even if cached outputs already exist in ``output_dir``.
            speed_model_dir: Optional directory containing a 12-bin speed model
                bundle (``tuned_rf_speed_model.onnx`` and its manifest) from
                ``scripts/gtfs_realtime/fit_poc_speed_model.py``. When omitted,
                uses the bundled random-forest model. A supplied directory
                overrides that model for specialized applications.
            explode_block_routes: If True, block results carry one row per
                block and revenue route with scalar ``route_id`` and
                ``agency_id`` columns, repeating the block's energy totals on
                each row. Intended for consumers such as relational databases
                that cannot store the default ``route_ids``/``agency_ids``
                lists.
        """
        self.gtfs_path = Path(gtfs_path)
        self.n_processes = n_processes if n_processes is not None else mp.cpu_count()
        self.app = compass_app
        self.output_dir = Path(output_dir) if output_dir else None
        self.vehicle_models = vehicle_models
        self.overwrite = overwrite
        self.feed_id = feed_id
        self.dataset_id = dataset_id
        self.speed_model_dir = (
            Path(speed_model_dir) if speed_model_dir else DEFAULT_SPEED_MODEL_DIR
        )
        self.explode_block_routes = explode_block_routes

        # Internal state - populated by various methods
        self.feed: Feed | None = None
        self.trips: pd.DataFrame = pd.DataFrame()
        self.shapes: pd.DataFrame = pd.DataFrame()
        self.matched_shapes: pd.DataFrame = pd.DataFrame()
        self.routee_inputs: pd.DataFrame = pd.DataFrame()
        # Lower-case weekday name for the analysis service date, derived in run()
        # from its ``date`` argument; used to stamp deadhead routing queries for
        # time-of-day traversal models. None when no date filter is applied.
        self._service_weekday: str | None = None
        # The specific service date used to filter trips (as a Timestamp), or None
        # when no date filter was applied.  Passed to add_HVAC_energy() so that
        # single-date runs only model HVAC for that one day.
        self._service_date: pd.Timestamp | None = None
        self.energy_predictions: dict[str, pd.DataFrame] = {}
        self._bbox: tuple[float, float, float, float] | None = None

        # Deadhead data accumulated during routing — used for TODS export
        self._deadhead_trips: pd.DataFrame = pd.DataFrame()
        self._deadhead_stop_times: pd.DataFrame = pd.DataFrame()
        self._deadhead_stops: pd.DataFrame = pd.DataFrame()
        # Road-network edges of deadhead shapes that were routed over the Compass
        # graph. These shapes already lie on the network, so they are reused in
        # place of map matching results rather than being matched again.
        self._deadhead_route_edges: pd.DataFrame = pd.DataFrame()
        # Snapshot of GTFS stops before any deadhead stops are added — used to
        # filter stops_supplement.txt to only genuinely new stops.
        self._gtfs_stops: pd.DataFrame = pd.DataFrame()
        # FTA depot GeoDataFrame captured during depot deadhead preparation —
        # used to write depot_metadata.csv alongside the TODS files.
        self._fta_depots: pd.DataFrame = pd.DataFrame()

        logger.info(f"Initialized GTFSEnergyPredictor for {self.gtfs_path}")

    def add_trip_times(self) -> None:
        """Add trip time columns to self.trips"""
        # Make sure trips are available
        if self.feed is None:
            raise ValueError("Must call load_gtfs_data() before add_trip_times()")
        # Add trip durations
        st_incl = self.feed.stop_times[
            self.feed.stop_times["trip_id"].isin(self.trips["trip_id"].unique())
        ]
        trip_times = st_incl.groupby("trip_id").agg(
            start_time=("arrival_time", "min"), end_time=("arrival_time", "max")
        )
        trip_times["trip_duration_minutes"] = (
            trip_times["end_time"] - trip_times["start_time"]
        ).dt.total_seconds() / 60

        # Convert start/end times to GTFS-style strings
        trip_times["start_time"] = trip_times["start_time"].apply(
            timedelta_to_gtfs_time
        )
        trip_times["end_time"] = trip_times["end_time"].apply(timedelta_to_gtfs_time)

        self.trips = self.trips.merge(
            trip_times[["start_time", "end_time", "trip_duration_minutes"]],
            left_on="trip_id",
            right_index=True,
        )

    def run(
        self,
        *,
        # Filtering options
        date: str | None = None,
        routes: list[str] | None = None,
        # Processing options
        add_mid_block_deadhead: bool = False,
        add_depot_deadhead: bool = False,
        # Energy prediction options
        add_hvac: bool = True,
        scale_to_year: bool = False,
        save_results: bool = True,
        include_stop_penalty: bool = True,
    ) -> pd.DataFrame:
        """
        Run the complete energy prediction pipeline with a single method call.

        This is a convenience method that chains together all processing steps:
        1. Load GTFS data
        2. Optionally filter trips (`date`, `routes`)
        3. Optionally add deadhead trips (`add_mid_block_deadhead`, `add_depot_deadhead`)
        4. Run map matching and predict energy consumption using CompassApp
        5. Optionally save results (`save_results`)

        For more control over individual steps, use the individual methods
        (load_gtfs_data, filter_trips, add_mid_block_deadhead, etc.).

        Parameters
        ----------
        date : str, optional
            Filter trips to a specific service date (format: "YYYY-MM-DD" or "YYYY/MM/DD").
            If None, all trips across all service dates are included.
        routes : list[str], optional
            Filter trips to specific route IDs. If None, all routes are included.
        add_mid_block_deadhead : bool, default=False
            Whether to add deadhead trips between consecutive revenue trips.
            When True and ``routes`` is specified, block-level filtering is used
            to ensure only blocks that exclusively serve the selected routes are
            included (required for correct deadhead estimation).
        add_depot_deadhead : bool, default=False
            Whether to add deadhead trips from/to depots at start/end of blocks.
            Uses the NTD facility inventory bundled with this package.
            When True and ``routes`` is specified, block-level filtering is used
            (see ``add_mid_block_deadhead``).
        add_hvac : bool, default=True
            Whether to add HVAC energy consumption based on ambient temperature.
        scale_to_year : bool, default=False
            When True (and no `date` filter is applied), project the feed's typical
            weekday service patterns onto every uncovered date in a full one-year
            window so the output spans an entire year regardless of feed coverage.
            Synthesized rows are flagged with
            ``trip_is_within_gtfs_scope=False`` in the trip-level output.
        save_results : bool, default=True
            Whether to save results to files.
        include_stop_penalty : bool, default=True
            Whether to include the GTFS-stop kinetic-energy penalty
            (deceleration/re-acceleration at each stop) in energy predictions.

        Returns
        -------
        pd.DataFrame
            Daily trip-level energy predictions for each vehicle model. Daily
            block summaries are available through get_block_predictions().

        Examples
        --------
        Simple usage - predict energy for all trips:

        >>> predictor = GTFSEnergyPredictor(
        ...     gtfs_path="data/gtfs",
        ...     vehicle_models=["Transit_Bus_Electric_40ft_300kWh", "Transit_Bus_Diesel_40ft"],
        ... )
        >>> results = predictor.run()

        Filter to specific date and routes:

        >>> predictor = GTFSEnergyPredictor(
        ...     gtfs_path="data/gtfs",
        ...     vehicle_models=["Transit_Bus_Electric_40ft_300kWh"],
        ...     output_dir="reports/saltlake",
        ... )
        >>> results = predictor.run(date="2023-08-02", routes=["205", "209"])

        Minimal processing (no deadhead, no HVAC):

        >>> predictor = GTFSEnergyPredictor(
        ...     gtfs_path="data/gtfs",
        ...     vehicle_models=["Transit_Bus_Electric_40ft_300kWh"],
        ... )
        >>> results = predictor.run(
        ...     add_mid_block_deadhead=False,
        ...     add_depot_deadhead=False,
        ...     add_hvac=False,
        ...     save_results=False,
        ... )
        """

        # Step 1: Load GTFS data
        self.load_gtfs_data()

        # Step 2: Filter trips if requested
        # Use block-level filtering when deadhead trips are requested, because
        # deadhead estimation requires complete blocks.  Otherwise, use the
        # more intuitive trip-level filtering.
        needs_deadhead = add_mid_block_deadhead or add_depot_deadhead

        # Resolve the service-day weekday from the analysis date (accepts
        # "YYYY-MM-DD" or "YYYY/MM/DD") so deadhead routing queries can be stamped
        # with start_weekday for time-of-day traversal models.
        if date is not None:
            self._service_weekday = (
                pd.Timestamp(date.replace("/", "-")).day_name().lower()
            )
            self._service_date = pd.Timestamp(date.replace("/", "-"))
        else:
            self._service_weekday = None
            self._service_date = None

        if date is not None or routes is not None:
            self.filter_trips(
                date=date,
                routes=routes,
                use_block_filter=needs_deadhead and routes is not None,
            )

        # Add start time, end time, and duration of each trip
        self.add_trip_times()

        # Step 3: Prepare deadhead metadata (gather O-D pairs without routing)
        # This allows us to compute the full bounding box before loading CompassApp
        extra_geoms: list[gpd.GeoDataFrame | pd.DataFrame] = []
        mid_block_metadata = None
        depot_metadata = None

        if add_mid_block_deadhead:
            mid_block_metadata = self._prepare_mid_block_deadhead()
            if mid_block_metadata is not None:
                extra_geoms.append(mid_block_metadata["deadhead_ods"])

        if add_depot_deadhead:
            depot_metadata = self._prepare_depot_deadhead()
            if depot_metadata is not None:
                extra_geoms.extend(
                    [
                        depot_metadata["first_stops_gdf"],
                        depot_metadata["last_stops_gdf"],
                    ]
                )

        # Step 4: Load CompassApp once with comprehensive bounding box
        self.load_compass_app(extra_geoms=extra_geoms if extra_geoms else None)

        # Step 5: Route deadhead trips using the loaded app
        if mid_block_metadata is not None:
            self._route_mid_block_deadhead(mid_block_metadata)

        if depot_metadata is not None:
            self._route_depot_deadhead(depot_metadata)

        # Step 6: Predict energy using CompassApp
        self.predict_energy(
            add_hvac=add_hvac,
            scale_to_year=scale_to_year,
            include_stop_penalty=include_stop_penalty,
        )

        # Step 7: Save results if requested
        if save_results:
            self.save_results()

        # Return trip-level predictions
        return self.get_trip_predictions()

    def load_gtfs_data(self) -> "GTFSEnergyPredictor":
        """
        Load GTFS data from the feed directory.

        This method reads the complete GTFS feed. Use filter_trips() afterwards
        if you want to restrict to specific dates or routes.

        Returns:
            Self for method chaining
        """
        logger.info("Loading GTFS data...")

        # Load feed with required columns
        req_cols = {
            "stop_times": [
                "arrival_time",
                "departure_time",
                "stop_id",
            ],
        }
        # route_color is optional in GTFS, but gtfsblocks treats requested
        # columns as required AND drops any column it wasn't told about. So ask
        # for it only when the feed supplies it: requesting it unconditionally
        # rejects valid feeds, and never requesting it loses the colors.
        routes_file = self.gtfs_path / "routes.txt"
        if routes_file.is_file():
            header = pd.read_csv(routes_file, nrows=0).columns
            if "route_color" in header:
                req_cols["routes"] = ["route_color"]

        self.feed = load_gtfs_feed(self.gtfs_path, columns=req_cols)

        agencies = self.feed.agency.agency_name.unique().tolist()
        logger.info(
            f"Feed includes {len(agencies)} agencies: {agencies}. "
            f"Total trips: {len(self.feed.trips)}, "
            f"shapes: {self.feed.shapes.shape_id.nunique()}"
        )

        # Initialize with all trips and shapes
        service_ids = self.feed.trips.service_id.unique().tolist()
        self.trips = self.feed.get_trips_from_sids(service_ids)
        self.trips["trip_type"] = "service"

        shape_ids = self.trips.shape_id.unique()
        self.shapes = self.feed.shapes[self.feed.shapes.shape_id.isin(shape_ids)]

        # Snapshot of original stops before deadhead routing adds new ones
        self._gtfs_stops = self.feed.stops.copy()

        logger.info(f"Loaded {len(self.trips)} trips and {len(shape_ids)} shapes")
        return self

    def load_compass_app(
        self,
        buffer_deg: float = 0.01,
        deadhead_buffer_deg: float = 0.05,
        n_processes: int | None = None,
        extra_geoms: list[gpd.GeoDataFrame | pd.DataFrame] | None = None,
    ) -> None:
        """
        Initialize the CompassApp using a buffered corridor polygon of the loaded shapes.

        Instead of downloading the entire rectangular bounding box of all
        shapes (which wastes memory for long/diagonal routes), this method
        builds a corridor polygon by buffering the actual shape geometries.
        The polygon is passed to ``graph_from_polygon_with_retry`` so only road
        network data near the transit routes is downloaded.

        Args:
            buffer_deg: Buffer in degrees to add around each shape geometry.
                Default 0.01 (~1.1 km). Increase if map matching fails for
                shapes near the corridor edge.
            deadhead_buffer_deg: Buffer in degrees to add around deadhead
                and extra geometries (depot locations, O-D segments).
                Default 0.05 (~5.5 km). Larger than buffer_deg because
                Compass must route these paths itself rather than
                map-matching from known GTFS shapes.
            n_processes: Number of processes for parallelism.
            extra_geoms: Optional list of GeoDataFrames or DataFrames with
                geometry to include in the download polygon.
        """
        if n_processes is not None:
            self.n_processes = n_processes

        if self.shapes.empty:
            raise ValueError(
                "Must load GTFS data (and shapes) before initializing CompassApp"
            )

        # Build a buffered corridor polygon from GTFS shapes (+ extra geometries).
        # Shared corridor builder so alternative network-download pipelines
        # can cover the same area.
        corridor_polygon = build_corridor_polygon(
            self.shapes, extra_geoms, buffer_deg, deadhead_buffer_deg
        )

        # Compute bounding box for cache-invalidation checks
        bounds = corridor_polygon.bounds  # (minx, miny, maxx, maxy)
        new_bbox = (bounds[0], bounds[1], bounds[2], bounds[3])

        if self._bbox is not None and (
            new_bbox[0] < self._bbox[0]
            or new_bbox[1] < self._bbox[1]
            or new_bbox[2] > self._bbox[2]
            or new_bbox[3] > self._bbox[3]
        ):
            if not self.overwrite:
                logger.warning(
                    "Some geometries are outside the current CompassApp polygon. "
                    "Routing may fail. Set overwrite=True in GTFSEnergyPredictor to reload the map."
                )

        # Check for existing CompassApp in output_dir
        cache_dir = None
        rebuild_cache = False
        phases = [
            GeneratePipelinePhase.GRAPH,
            GeneratePipelinePhase.CONFIG,
            GeneratePipelinePhase.POWERTRAIN,
        ]

        # Determine which vehicle models to load
        compass_vehicle_models = self.vehicle_models
        if compass_vehicle_models is None:
            compass_vehicle_models = list(VEHICLE_MODELS.keys())

        # Define GTFS stop mapping hook
        if self.feed is not None:

            def gtfs_hook(params: HookParameters) -> None:
                write_gtfs_stops(params, feed=cast(Feed, self.feed))

            def config_hook(params: HookParameters) -> None:
                copy_transit_config(
                    params.output_directory, vehicle_models=compass_vehicle_models
                )

            def custom_vehicle_hook(params: HookParameters) -> None:
                copy_custom_vehicle_models(
                    params.output_directory, vehicle_models=compass_vehicle_models
                )

            def grade_hook(params: HookParameters) -> None:
                sanitize_grade_table(params.output_directory, params.edges)

            hooks: list[Callable[[HookParameters], None]] = [
                gtfs_hook,
                config_hook,
                custom_vehicle_hook,
                grade_hook,
            ]

            if self.speed_model_dir is not None:
                speed_model_dir = self.speed_model_dir

                def speed_model_hook(params: HookParameters) -> None:
                    onnx_path = speed_model_dir / "tuned_rf_speed_model.onnx"
                    manifest_path = (
                        speed_model_dir / "tuned_rf_speed_model_manifest.json"
                    )
                    transit_energy_toml_path = (
                        params.output_directory / "transit_energy.toml"
                    )
                    model_blocks = write_transit_speed_model(
                        params,
                        feed=cast(Feed, self.feed),
                        onnx_model_path=onnx_path,
                        manifest_path=manifest_path,
                    )
                    insert_transit_speed_config(transit_energy_toml_path, model_blocks)
                    patch_vehicle_speed_feature(
                        params.output_directory / "vehicles", compass_vehicle_models
                    )

                hooks.append(speed_model_hook)
        else:
            raise RuntimeError("GTFS Feed must be set before calling load_compass_app")

        if self.output_dir is not None:
            cache_dir = self.output_dir / "compass_app"
            config_file = "transit_energy.toml"
            config_path = cache_dir / config_file

            if config_path.exists() and not self.overwrite:
                cache_has_requested_speed_model = _speed_model_cache_is_valid(
                    cache_dir, self.speed_model_dir
                )
                if not cache_has_requested_speed_model:
                    rebuild_cache = True
                    logger.info(
                        "Cached CompassApp is missing or has a stale transit "
                        "speed model; rebuilding the cache"
                    )
                elif self.app is None:
                    # Self-heal: if the cached config predates a requested
                    # vehicle model (e.g. a model was added after the graph was
                    # generated), refresh the cheap config + vehicle files in
                    # place. The road graph is unchanged, so there's no need to
                    # re-download OSM or rebuild the dataset.
                    configured = read_configured_vehicle_models(config_path)
                    missing = set(compass_vehicle_models) - configured
                    if missing:
                        logger.info(
                            f"Cached CompassApp is missing vehicle models "
                            f"{sorted(missing)}; refreshing config and vehicle "
                            f"files without rebuilding the graph"
                        )
                        copy_transit_config(
                            cache_dir, vehicle_models=compass_vehicle_models
                        )
                        copy_custom_vehicle_models(
                            cache_dir, vehicle_models=compass_vehicle_models
                        )
                        insert_transit_speed_config(
                            config_path,
                            [SPEED_TRACE_MODEL_CONFIG.copy()],
                        )
                        patch_vehicle_speed_feature(
                            cache_dir / "vehicles", compass_vehicle_models
                        )

                    logger.info(f"Loading existing CompassApp from {cache_dir}")
                    self.app = cast(
                        TransitCompassApp,
                        TransitCompassApp.from_config_file(
                            config_path, parallelism=self.n_processes
                        ),
                    )
                    self._bbox = new_bbox
                    return

        # Skip rebuilding if an app is already loaded in memory and the cache is valid.
        reuse_loaded_app = (
            self.app is not None and not self.overwrite and not rebuild_cache
        )
        if reuse_loaded_app:
            return

        # TODO(NatLabRockies/routee-compass#610): Workaround for nrel.routee.compass
        # using shutil.copy() in generate_dataset.py, which calls chmod() on existing
        # destination files and raises PermissionError (EPERM) on shared multi-user HPC
        # directories if files are owned by another user. Moving the cache directory
        # aside via a parent-directory rename avoids both that EPERM and PermissionError
        # from shutil.rmtree() on 0755 subdirectories owned by another user.
        #
        # Once https://github.com/NatLabRockies/routee-compass/pull/610 is released and
        # adopted in pyproject.toml (so Compass uses shutil.copyfile() instead), remove
        # this `if cache_dir is not None and clear_existing_cache:` block and
        # `_clear_cache_dir()`, keeping only `overwrite=clear_existing_cache` in
        # `TransitCompassApp.from_graph(...)` below so Compass overwrites files in place
        # (and drop the stale-cache rename/deletion assertions in
        # tests/test_speed_model.py).
        clear_existing_cache = self.overwrite or rebuild_cache
        if cache_dir is not None and clear_existing_cache:
            if cache_dir.exists():
                logger.info(f"Clearing CompassApp cache at {cache_dir}")
                _clear_cache_dir(cache_dir)
            elif rebuild_cache:
                logger.warning(
                    f"Expected existing CompassApp cache at {cache_dir} for rebuild, "
                    f"but directory no longer exists; proceeding with fresh build"
                )
            else:
                logger.debug(
                    f"overwrite=True requested, but no existing cache at {cache_dir} to clear"
                )

        logger.info(
            f"Building CompassApp from corridor polygon "
            f"(bounds: {new_bbox}, buffer: {buffer_deg}°, deadhead_buffer: {deadhead_buffer_deg}°)"
        )

        pbf_dir = local_pbf_dir()
        if pbf_dir is not None:
            logger.info(f"Building graph from local OSM extracts in {pbf_dir}")
            graph = graph_from_local_pbf(corridor_polygon, pbf_dir)
        else:
            graph = graph_from_polygon_with_retry(
                corridor_polygon,
                network_type="drive",
            )
        # Release any previous graph before constructing its replacement.
        self.app = None
        self.app = cast(
            TransitCompassApp,
            TransitCompassApp.from_graph(
                graph,
                cache_dir=cache_dir,
                phases=phases,
                parallelism=self.n_processes,
                hooks=hooks,
                # Without this, from_graph() defaults to compass's own bundled
                # "osm_default_energy.toml" (generic passenger-car vehicles),
                # silently ignoring our custom vehicles/traversal models
                # (transit_energy, transit_speed, GTFS stop penalties, etc.)
                # written by copy_transit_config/insert_transit_speed_config.
                config_file="transit_energy.toml",
                overwrite=clear_existing_cache,
            ),
        )
        self._bbox = new_bbox
        logger.info("CompassApp initialized")

    def filter_trips(
        self,
        date: str | None = None,
        routes: list[str] | None = None,
        use_block_filter: bool = False,
    ) -> "GTFSEnergyPredictor":
        """
        Filter trips by date and/or routes.

        This method can be called after load_gtfs_data() to restrict the analysis
        to specific dates or routes. Can be called multiple times to refine filters.

        Parameters
        ----------
        date : str, optional
            Date to filter trips (format: "YYYY-MM-DD" or datetime object).
            If None, keeps all currently loaded trips.
        routes : list[str], optional
            List of route_short_name values to filter by.
            If None, keeps all currently loaded routes.
        use_block_filter : bool, default=False
            When True, uses block-level filtering via
            ``filter_blocks_by_route`` with ``route_method="exclusive"``.
            This means entire blocks are excluded if any trip in the block
            belongs to a route not in ``routes``. This is appropriate when
            deadhead trips are being estimated, because we need complete
            blocks.  When False (the default), trips are filtered purely
            at the trip level so that individual trips on the requested
            routes are always included regardless of what other routes
            share the same block.

        Returns
        -------
        GTFSEnergyPredictor
            Self for method chaining.

        Raises
        ------
        RuntimeError
            If GTFS data hasn't been loaded yet.
        ValueError
            If no trips match the specified filters.
        """
        if self.feed is None or self.trips.empty:
            raise RuntimeError("Must call load_gtfs_data() before filtering trips")

        logger.info(f"Filtering trips (date={date}, routes={routes})...")

        # Filter by date
        if date is not None:
            sids = self.feed.get_service_ids_from_date(date)
            self.trips = self.trips[self.trips["service_id"].isin(sids)].copy()
            self._service_date = pd.Timestamp(date.replace("/", "-"))
            self._service_weekday = self._service_date.day_name().lower()

            if len(self.trips) == 0:
                raise ValueError(f"Feed does not contain any bus trips on {date}")

        # Filter by routes
        if routes is not None:
            if use_block_filter:
                pre_filter_trips = self.trips
                assigned = usable_block_ids(self.trips)
                assigned_trips = self.trips.loc[assigned]
                if not assigned_trips.empty:
                    assigned_trips = filter_blocks_by_route(
                        trips=assigned_trips,
                        routes=routes,
                        route_column="route_short_name",
                        route_method="exclusive",
                    )
                unassigned_trips = self.trips.loc[
                    ~assigned & self.trips["route_short_name"].isin(routes)
                ]
                self.trips = pd.concat([assigned_trips, unassigned_trips])
                if len(self.trips) == 0:
                    # Check whether trip-level filtering would have kept any
                    # trips.  This tells the user whether the issue is that
                    # no trips match the routes at all, or that block-level
                    # filtering is too restrictive.
                    trip_level_count = int(
                        pre_filter_trips["route_short_name"].isin(routes).sum()
                    )
                    if trip_level_count > 0:
                        raise ValueError(
                            f"No trips remain after block-level route filtering, "
                            f"but {trip_level_count} trip(s) match at the trip "
                            f"level. This can happen when blocks contain trips "
                            f"from routes not in the requested set (e.g. "
                            f"interlined routes). Consider running without "
                            f"deadhead trips to use trip-level filtering, or "
                            f"add the additional routes to the 'routes' "
                            f"parameter."
                        )
                    raise ValueError("No trips found for the selected routes and date.")
            else:
                self.trips = self.trips[
                    self.trips["route_short_name"].isin(routes)
                ].copy()
                if len(self.trips) == 0:
                    raise ValueError("No trips found for the selected routes and date.")

        # Update shapes to match filtered trips
        shape_ids = self.trips.shape_id.unique()
        self.shapes = self.feed.shapes[self.feed.shapes.shape_id.isin(shape_ids)]

        logger.info(f"Filtered to {len(self.trips)} trips and {len(shape_ids)} shapes")

        return self

    def _prepare_mid_block_deadhead(self) -> dict[str, Any] | None:
        """
        Prepare mid-block deadhead metadata without routing.

        This method gathers O-D pairs for mid-block deadhead trips but does not
        perform routing. This allows the bounding box to be computed before
        loading CompassApp.

        Returns:
            Dictionary with deadhead trip metadata, or None if no deadhead needed
        """
        if self.feed is None or self.trips.empty or self.shapes.empty:
            raise RuntimeError(
                "Must call load_gtfs_data() before adding deadhead trips"
            )

        logger.info("Preparing mid-block deadhead trips...")

        # Create between-trip deadhead trips
        assigned_trips = self.trips.loc[usable_block_ids(self.trips)]
        if assigned_trips.empty:
            logger.warning("No usable block IDs; skipping mid-block deadhead inference")
            return None
        deadhead_trips = create_mid_block_deadhead_trips(
            assigned_trips, self.feed.stop_times
        )

        if deadhead_trips.empty:
            logger.info("No mid-block deadhead trips needed")
            return None

        # Create stops and stop_times for deadhead trips
        deadhead_stop_times, deadhead_stops, deadhead_ods = (
            create_mid_block_deadhead_stops(self.feed, deadhead_trips)
        )

        # Remove ODs with same origin and destination (no travel needed)
        deadhead_ods = deadhead_ods[
            deadhead_ods.geometry_origin != deadhead_ods.geometry_destination
        ]

        if deadhead_ods.empty:
            logger.info("No mid-block deadhead O-D pairs after filtering")
            return None

        return {
            "deadhead_trips": deadhead_trips,
            "deadhead_stop_times": deadhead_stop_times,
            "deadhead_stops": deadhead_stops,
            "deadhead_ods": deadhead_ods,
        }

    def _deadhead_routing_model(self) -> str:
        """Return a loaded vehicle model name to use for deadhead path routing.

        Deadhead routing only optimizes ``trip_time`` (energy is not part of the
        objective), so any model loaded into the CompassApp works; per-model
        energy is computed later in ``predict_energy``. Using the first requested
        vehicle model guarantees the name exists in the loaded app.
        """
        if self.vehicle_models:
            return self.vehicle_models[0]
        return next(iter(VEHICLE_MODELS))

    def _route_mid_block_deadhead(self, metadata: dict[str, Any]) -> None:
        """
        Route mid-block deadhead trips using the loaded CompassApp.

        Args:
            metadata: Dictionary from _prepare_mid_block_deadhead()
        """
        assert self.app is not None, "CompassApp must be loaded before routing"

        deadhead_trips = metadata["deadhead_trips"]
        deadhead_stop_times = metadata["deadhead_stop_times"]
        deadhead_stops = metadata["deadhead_stops"]
        deadhead_ods = metadata["deadhead_ods"]

        logger.info("Routing mid-block deadhead trips...")

        # Generate shapes for unique O-D pairs using the shared speed traces.
        deadhead_shapes, od_mapping, route_edges = create_deadhead_shapes(
            app=self.app,
            df=deadhead_ods,
            start_weekday=self._service_weekday,
            model_name=self._deadhead_routing_model(),
        )
        self._add_deadhead_route_edges(route_edges)

        # Assign shape_id to each trip based on O-D mapping
        # The od_mapping has block_id which matches trip_id for mid-block deadhead
        trip_to_shape = od_mapping.set_index("block_id")["shape_id"].to_dict()
        deadhead_trips["shape_id"] = deadhead_trips["trip_id"].map(trip_to_shape)

        # Filter deadhead trips to only those with generated shapes
        deadhead_trips = deadhead_trips[
            deadhead_trips["shape_id"].isin(deadhead_shapes["shape_id"].unique())
        ]

        # Add trip start time, end time, and duration to deadhead trips
        deadhead_trip_times = (
            deadhead_stop_times.groupby("trip_id")
            .agg(start_time=("arrival_time", "min"), end_time=("arrival_time", "max"))
            .reset_index()
        )

        deadhead_trip_times["trip_duration_minutes"] = (
            pd.to_timedelta(
                deadhead_trip_times["end_time"] - deadhead_trip_times["start_time"]
            ).dt.total_seconds()
            / 60
        ).round(2)

        # Convert start/end times to GTFS-style strings
        deadhead_trip_times["start_time"] = deadhead_trip_times["start_time"].apply(
            timedelta_to_gtfs_time
        )
        deadhead_trip_times["end_time"] = deadhead_trip_times["end_time"].apply(
            timedelta_to_gtfs_time
        )

        deadhead_trips = deadhead_trips.merge(
            deadhead_trip_times[
                ["trip_id", "start_time", "end_time", "trip_duration_minutes"]
            ],
            on="trip_id",
            how="left",
        )

        # Accumulate deadhead data for TODS export
        self._deadhead_trips = pd.concat(
            [self._deadhead_trips, deadhead_trips], ignore_index=True
        )
        self._deadhead_stop_times = pd.concat(
            [self._deadhead_stop_times, deadhead_stop_times], ignore_index=True
        )
        self._deadhead_stops = pd.concat(
            [self._deadhead_stops, deadhead_stops], ignore_index=True
        )

        # Update internal state
        assert self.feed is not None, "GTFS feed must be loaded"
        self.trips = pd.concat([self.trips, deadhead_trips], ignore_index=True)
        self.shapes = pd.concat([self.shapes, deadhead_shapes], ignore_index=True)
        self.feed.trips = pd.concat(
            [self.feed.trips, deadhead_trips], ignore_index=True
        )
        self.feed.shapes = pd.concat(
            [self.feed.shapes, deadhead_shapes], ignore_index=True
        )
        self.feed.stop_times = pd.concat(
            [self.feed.stop_times, deadhead_stop_times], ignore_index=True
        )
        self.feed.stops = pd.concat(
            [df for df in [self.feed.stops, deadhead_stops] if not df.empty],
            ignore_index=True,
        )

        logger.info(f"Added {len(deadhead_trips)} mid-block deadhead trips")

    def _prepare_depot_deadhead(self) -> dict[str, Any] | None:
        """
        Prepare depot deadhead metadata without routing.

        This method gathers depot endpoints for deadhead trips but does not
        perform routing. This allows the bounding box to be computed before
        loading CompassApp.

        Returns:
            Dictionary with depot deadhead metadata, or None if no deadhead needed
        """
        if self.feed is None or self.trips.empty or self.shapes.empty:
            raise RuntimeError(
                "Must call load_gtfs_data() before adding deadhead trips"
            )

        logger.info("Preparing depot deadhead trips...")

        # Create depot deadhead trip records
        assigned_trips = self.trips.loc[usable_block_ids(self.trips)]
        if assigned_trips.empty:
            logger.warning("No usable block IDs; skipping depot deadhead inference")
            return None
        deadhead_trips = create_depot_deadhead_trips(
            assigned_trips, self.feed.stop_times
        )

        if deadhead_trips.empty:
            logger.info("No depot deadhead trips needed")
            return None

        # Match each agency name to an NTD ID using fuzzy name + location matching
        # and load the union of all matched agencies' facilities.
        all_stops = self.feed.stops
        feed_lat = float(all_stops["stop_lat"].mean()) if not all_stops.empty else 0.0
        feed_lon = float(all_stops["stop_lon"].mean()) if not all_stops.empty else 0.0

        matched_ntd_ids: list[str] = []
        agency_df = self.feed.agency
        has_agency_id = "agency_id" in agency_df.columns
        routes_has_agency_id = "agency_id" in self.feed.routes.columns

        for _, agency_row in agency_df.dropna(subset=["agency_name"]).iterrows():
            agency_name = agency_row["agency_name"]
            gtfs_agency_id = str(agency_row["agency_id"]) if has_agency_id else None

            # Compute the centroid of stops served by this agency's trips.
            # Note: self.feed.routes has route_id as its index, not a column.
            if gtfs_agency_id is not None and routes_has_agency_id:
                agency_route_ids = self.feed.routes.index[
                    self.feed.routes["agency_id"] == gtfs_agency_id
                ]
                agency_trip_ids = self.trips.loc[
                    self.trips["route_id"].isin(agency_route_ids), "trip_id"
                ]
                agency_stop_ids = self.feed.stop_times.loc[
                    self.feed.stop_times["trip_id"].isin(agency_trip_ids), "stop_id"
                ].unique()
                agency_stops = all_stops[all_stops["stop_id"].isin(agency_stop_ids)]
                if not agency_stops.empty:
                    agency_lat = float(agency_stops["stop_lat"].mean())
                    agency_lon = float(agency_stops["stop_lon"].mean())
                else:
                    agency_lat, agency_lon = feed_lat, feed_lon
            else:
                agency_lat, agency_lon = feed_lat, feed_lon

            try:
                ntd_match = match_agency_to_ntd(
                    agency_name,
                    agency_lat,
                    agency_lon,
                    agency_id=gtfs_agency_id,
                )
                ntd_id = ntd_match["NTD_ID"]
                if ntd_id not in matched_ntd_ids:
                    matched_ntd_ids.append(ntd_id)
                logger.info(
                    "Matched GTFS agency '%s' to NTD ID %s ('%s').",
                    agency_name,
                    ntd_id,
                    ntd_match["Agency_Name"],
                )
            except ValueError:
                logger.warning(
                    "Could not match GTFS agency '%s' to an NTD record; "
                    "its trips will fall back to the nearest available facility.",
                    agency_name,
                )

        # Only geocode the matched agencies' own facilities. The national
        # fallback uses facilities that already have coordinates: geocoding all
        # ~1,100 uncoordinated depots takes 20+ minutes at Nominatim's rate
        # limit and gets the IP throttled when several datasets run at once.
        try:
            if matched_ntd_ids:
                depots_gdf = load_ntd_facilities(ntd_ids=matched_ntd_ids)
            else:
                depots_gdf = load_ntd_facilities(geocode_missing=False)
        except (FileNotFoundError, ValueError):
            if matched_ntd_ids:
                logger.warning(
                    "No NTD facilities found for matched NTD IDs %s; "
                    "falling back to all bus facilities.",
                    matched_ntd_ids,
                )
                depots_gdf = load_ntd_facilities(geocode_missing=False)
            else:
                raise

        # Infer depot locations for each block's first and last stops
        first_stops_gdf, last_stops_gdf, depots_df = infer_depot_trip_endpoints(
            self.trips, self.feed, depots_gdf
        )

        # Create stop_times and stops for depot deadhead trips
        deadhead_stop_times, deadhead_stops = create_depot_deadhead_stops(
            first_stops_gdf, last_stops_gdf, deadhead_trips
        )

        return {
            "deadhead_trips": deadhead_trips,
            "deadhead_stop_times": deadhead_stop_times,
            "deadhead_stops": deadhead_stops,
            "first_stops_gdf": first_stops_gdf,
            "last_stops_gdf": last_stops_gdf,
            "fta_depots": depots_df,
        }

    def _route_depot_deadhead(self, metadata: dict[str, Any]) -> None:
        """
        Route depot deadhead trips using the loaded CompassApp.

        Args:
            metadata: Dictionary from _prepare_depot_deadhead()
        """
        assert self.app is not None, "CompassApp must be loaded before routing"

        deadhead_trips = metadata["deadhead_trips"]
        deadhead_stop_times = metadata["deadhead_stop_times"]
        deadhead_stops = metadata["deadhead_stops"]
        first_stops_gdf = metadata["first_stops_gdf"]
        last_stops_gdf = metadata["last_stops_gdf"]
        fta_depots = metadata.get("fta_depots")

        logger.info("Routing depot deadhead trips...")

        # Generate shapes for trips from depot to first stop.
        from_depot_shapes, from_depot_mapping, from_depot_edges = (
            create_deadhead_shapes(
                app=self.app,
                df=first_stops_gdf,
                start_weekday=self._service_weekday,
                model_name=self._deadhead_routing_model(),
            )
        )
        from_depot_shapes["shape_id"] = from_depot_shapes["shape_id"].apply(
            lambda x: f"from_depot_{x}"
        )
        from_depot_mapping["shape_id"] = from_depot_mapping["shape_id"].apply(
            lambda x: f"from_depot_{x}"
        )
        self._add_deadhead_route_edges(from_depot_edges, prefix="from_depot_")

        # Generate shapes for trips from last stop to depot
        to_depot_shapes, to_depot_mapping, to_depot_edges = create_deadhead_shapes(
            app=self.app,
            df=last_stops_gdf,
            start_weekday=self._service_weekday,
            model_name=self._deadhead_routing_model(),
        )
        to_depot_shapes["shape_id"] = to_depot_shapes["shape_id"].apply(
            lambda x: f"to_depot_{x}"
        )
        to_depot_mapping["shape_id"] = to_depot_mapping["shape_id"].apply(
            lambda x: f"to_depot_{x}"
        )
        self._add_deadhead_route_edges(to_depot_edges, prefix="to_depot_")

        # Combine all depot deadhead shapes
        deadhead_shapes = pd.concat(
            [from_depot_shapes, to_depot_shapes], ignore_index=True
        )

        # Assign shape_id to each trip based on O-D mapping
        # For pull-out trips: block_id -> from_depot shape
        # For pull-in trips: block_id -> to_depot shape
        from_depot_shape_map = from_depot_mapping.set_index("block_id")[
            "shape_id"
        ].to_dict()
        to_depot_shape_map = to_depot_mapping.set_index("block_id")[
            "shape_id"
        ].to_dict()

        deadhead_trips["shape_id"] = [
            from_depot_shape_map.get(b)
            if t == "pull-out"
            else to_depot_shape_map.get(b)
            for t, b in zip(deadhead_trips["trip_type"], deadhead_trips["block_id"])
        ]

        # Filter deadhead trips to only those with generated shapes
        deadhead_trips = deadhead_trips[
            deadhead_trips["shape_id"].isin(deadhead_shapes["shape_id"].unique())
        ]

        # Add trip start time, end time, and duration to deadhead trips
        deadhead_trip_times = (
            deadhead_stop_times.groupby("trip_id")
            .agg(start_time=("arrival_time", "min"), end_time=("arrival_time", "max"))
            .reset_index()
        )

        deadhead_trip_times["trip_duration_minutes"] = (
            pd.to_timedelta(
                deadhead_trip_times["end_time"] - deadhead_trip_times["start_time"]
            ).dt.total_seconds()
            / 60
        ).round(2)

        # Convert start/end times to GTFS-style strings
        deadhead_trip_times["start_time"] = deadhead_trip_times["start_time"].apply(
            timedelta_to_gtfs_time
        )
        deadhead_trip_times["end_time"] = deadhead_trip_times["end_time"].apply(
            timedelta_to_gtfs_time
        )

        deadhead_trips = deadhead_trips.merge(
            deadhead_trip_times[
                ["trip_id", "start_time", "end_time", "trip_duration_minutes"]
            ],
            on="trip_id",
            how="left",
        )

        # Accumulate deadhead data for TODS export
        self._deadhead_trips = pd.concat(
            [self._deadhead_trips, deadhead_trips], ignore_index=True
        )
        self._deadhead_stop_times = pd.concat(
            [self._deadhead_stop_times, deadhead_stop_times], ignore_index=True
        )
        self._deadhead_stops = pd.concat(
            [df for df in [self._deadhead_stops, deadhead_stops] if not df.empty],
            ignore_index=True,
        )
        if fta_depots is not None and self._fta_depots.empty:
            self._fta_depots = fta_depots

        # Update internal state
        assert self.feed is not None, "GTFS feed must be loaded"
        self.trips = pd.concat([self.trips, deadhead_trips], ignore_index=True)
        self.shapes = pd.concat([self.shapes, deadhead_shapes], ignore_index=True)
        self.feed.trips = pd.concat(
            [self.feed.trips, deadhead_trips], ignore_index=True
        )
        self.feed.shapes = pd.concat(
            [self.feed.shapes, deadhead_shapes], ignore_index=True
        )
        self.feed.stop_times = pd.concat(
            [self.feed.stop_times, deadhead_stop_times], ignore_index=True
        )
        self.feed.stops = pd.concat(
            [self.feed.stops, deadhead_stops], ignore_index=True
        )

        logger.info(f"Added {len(deadhead_trips)} depot deadhead trips")

    def _shape_start_times(self) -> dict[str, tuple[str, str]]:
        """
        Map each shape_id to a representative ``(start_time, start_weekday)`` pair.

        Time-of-day traversal models (e.g. a ``speed_time_of_day`` model)
        require ``start_time``/``start_weekday`` on every map-match and
        path-calculation query in order to select the correct speed profile. The
        departure time of day comes from ``self.trips["start_time"]`` (a GTFS
        ``HH:MM:SS`` string that may exceed ``24:00:00`` for past-midnight service);
        the service-day weekday comes from the analysis ``date`` resolved in
        ``run()``. When several trips share a shape_id, the earliest departure is
        used as the representative time for that shape.

        Shapes without a usable start time are simply omitted; callers fall back to
        a neutral default so the query still builds.
        """
        if self.trips.empty or "start_time" not in self.trips.columns:
            return {}

        start_times: dict[str, tuple[str, str]] = {}
        trips = self.trips[["shape_id", "start_time"]].dropna(subset=["shape_id"])
        for shape_id, group in trips.groupby("shape_id"):
            # Earliest GTFS departure for this shape, as a midnight offset.
            deltas = pd.to_timedelta(group["start_time"], errors="coerce").dropna()
            if deltas.empty:
                continue
            time_pair = gtfs_time_to_query_time(deltas.min(), self._service_weekday)
            if time_pair is not None:
                start_times[str(shape_id)] = time_pair
        return start_times

    @staticmethod
    def aggregate_inputs_by_link(trips_ext: pd.DataFrame) -> pd.DataFrame:
        """After map matching all trips, aggregate the data by road link."""
        df_by_link = (
            trips_ext.groupby(by=["trip_id", "shape_id", "road_id"])
            .agg(
                start_lat=pd.NamedAgg("shape_pt_lat", "first"),
                start_lon=pd.NamedAgg("shape_pt_lon", "first"),
                end_lat=pd.NamedAgg("shape_pt_lat", "last"),
                end_lon=pd.NamedAgg("shape_pt_lon", "last"),
                geom=pd.NamedAgg("geom", "first"),
                start_timestamp=pd.NamedAgg("timestamp", "first"),
                end_timestamp=pd.NamedAgg("timestamp", "last"),
                kilometers=pd.NamedAgg("kilometers", "mean"),
                travel_time_minutes=pd.NamedAgg("travel_time", "mean"),
            )
            .reset_index()
        )
        df_by_link["travel_time_minutes"] /= 60
        return df_by_link

    def get_link_level_inputs(self) -> "GTFSEnergyPredictor":
        """
        Match GTFS shapes to road network and prepare RouteE inputs.

        This method performs the following steps:
        1. Upsamples shapes to ~1 Hz GPS traces
        2. Matches shapes to OpenStreetMap road network
        3. Extends trips with stop and schedule information
        4. Aggregates data at road link level
        5. Optionally adds road grade information

        Returns:
            Self for method chaining

        Raises:
            RuntimeError: If GTFS data hasn't been loaded yet
        """
        if self.feed is None or self.trips.empty or self.shapes.empty:
            raise RuntimeError(
                "Must call load_gtfs_data() before matching shapes to network"
            )

        logger.info("Matching shapes to road network...")

        # Step 1-2: Upsample shapes to ~1 Hz and match to the network (no energy
        # model — just geometry + road attributes)
        matched_shapes = self._get_shape_link_results()
        self.matched_shapes = matched_shapes

        logger.info("Finished map matching")

        # Step 3: Extend trip data with stop and schedule information
        trips_ext = extend_trip_traces(
            trips_df=self.trips,
            matched_shapes_df=matched_shapes,
            feed=self.feed,
            add_stop_flag=False,
            n_processes=self.n_processes,
        )

        # Step 4: Aggregate data at road link level
        self.routee_inputs = self.aggregate_inputs_by_link(trips_ext)

        return self

    def _add_deadhead_route_edges(
        self, route_edges: pd.DataFrame, prefix: str = ""
    ) -> None:
        """Record routed deadhead edges so those shapes skip map matching."""
        if route_edges.empty:
            return
        route_edges = route_edges.drop(columns="match_id", errors="ignore")
        route_edges["shape_id"] = prefix + route_edges["shape_id"].astype(str)
        if not self._deadhead_route_edges.empty:
            existing = self._deadhead_route_edges[
                ~self._deadhead_route_edges["shape_id"].isin(route_edges["shape_id"])
            ]
            route_edges = pd.concat([existing, route_edges], ignore_index=True)
        self._deadhead_route_edges = route_edges

    def _get_shape_link_results(self) -> pd.DataFrame:
        """Get road-network edges for every shape in ``self.shapes``.

        Shapes with routed deadhead edges reuse them directly since they were
        produced by routing over the same graph. All other shapes (GTFS shapes
        and straight-line deadhead fallbacks) are sorted by
        ``shape_pt_sequence``, upsampled to ~1 Hz, and map matched.
        """
        shape_ids = self.shapes["shape_id"].astype(str)
        routed = self._deadhead_route_edges
        if not routed.empty:
            routed = routed[routed["shape_id"].isin(set(shape_ids))]
        routed_ids = set(routed["shape_id"]) if not routed.empty else set()

        # GTFS does not require shapes.txt rows to be ordered, and an unsorted
        # shape becomes a wildly zigzagging trace that can exhaust memory during
        # map matching.
        shapes_to_match = self.shapes[~shape_ids.isin(routed_ids)]
        shape_groups = [
            group.sort_values("shape_pt_sequence")
            for _, group in shapes_to_match.groupby("shape_id")
        ]
        logger.info(
            "Map matching %d shapes; reusing routed edges for %d deadhead shapes",
            len(shape_groups),
            len(routed_ids),
        )

        if not shape_groups:
            return routed.reset_index(drop=True)

        with mp.Pool(self.n_processes) as pool:
            upsampled_shapes = pool.map(upsample_shape, shape_groups)
        logger.debug(f"Upsampled {len(shape_groups)} shapes")

        matched = self._match_shapes_to_network(upsampled_shapes)
        if routed.empty:
            return matched
        if matched.empty:
            return routed.reset_index(drop=True)
        return pd.concat([matched, routed], ignore_index=True)

    def _match_shapes_to_network(
        self, upsampled_shapes: list[pd.DataFrame]
    ) -> pd.DataFrame:
        """
        Match upsampled shapes to the road network using CompassApp.

        This performs map matching to snap GPS traces to the road
        network and retrieve network attributes for each matched link.

        Args:
            upsampled_shapes: List of upsampled shape DataFrames

        Returns:
            DataFrame with matched shapes including network attributes
        """
        if self.app is None:
            raise RuntimeError(
                "CompassApp must be initialized before map matching. "
                "Call load_compass_app() first."
            )

        # Map matching needs a model_name present in the generated config's
        # vehicle set (copy_transit_config filters it to the requested models).
        # The vehicle doesn't affect the matched geometry, so use the first
        # configured model; per-vehicle energy is handled in predict_energy.
        if self.vehicle_models is not None:
            mm_model_name = self.vehicle_models[0]
        else:
            mm_model_name = list(VEHICLE_MODELS.keys())[0]

        # Representative departure time/weekday per shape, required by time-of-day
        # traversal models. Shapes without a known time fall back to midday so the
        # query still builds.
        shape_start_times = self._shape_start_times()
        default_time = ("12:00:00", self._service_weekday or "monday")

        # Build queries for all shapes
        shape_ids = [df["shape_id"].iloc[0] for df in upsampled_shapes]
        queries = [
            self._create_map_match_query(
                shape_df,
                model_name=mm_model_name,
                start_time=shape_start_times.get(str(sid), default_time),
            )
            for shape_df, sid in zip(upsampled_shapes, shape_ids)
        ]

        logger.info(f"Running map matching for {len(queries)} shapes...")

        # Run map matching with CompassApp (handles parallelism natively).
        results = self.app.map_match(queries)

        # Process results into a combined DataFrame
        return self._process_map_match_results(results, shape_ids)

    @staticmethod
    def _create_map_match_query(
        shape_df: pd.DataFrame,
        model_name: str | None = None,
        start_time: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        """
        Create a CompassApp map matching query from a GTFS shape DataFrame.

        Args:
            shape_df: DataFrame with columns 'shape_pt_lon', 'shape_pt_lat'
            model_name: Optional vehicle model name to use for map matching
                search parameters. Required when using energy config to override
                the default model_name.
            start_time: Optional ``(start_time, start_weekday)`` pair for the
                map matcher's internal path-recalculation traversal model. Map
                matching builds that model from ``search_parameters`` (not the
                top level), so these are nested there. Required by time-of-day
                models such as a ``speed_time_of_day`` model.

        Returns:
            Dictionary suitable for CompassApp.map_match
        """
        trace = [
            {"x": float(row["shape_pt_lon"]), "y": float(row["shape_pt_lat"])}
            for _, row in shape_df.iterrows()
        ]

        query: dict[str, Any] = {
            "trace": trace,
        }
        search_parameters: dict[str, Any] = {}
        if model_name is not None:
            search_parameters["model_name"] = model_name
        if start_time is not None:
            search_parameters["start_time"] = start_time[0]
            search_parameters["start_weekday"] = start_time[1]
        if search_parameters:
            query["search_parameters"] = search_parameters
        return query

    def _process_map_match_results(
        self, results: list[dict[str, Any]] | dict[str, Any], shape_ids: list[str]
    ) -> pd.DataFrame:
        """
        Process CompassApp map matching results into a DataFrame.

        Args:
            results: Map matching results from CompassApp
            shape_ids: List of shape IDs corresponding to results

        Returns:
            DataFrame with matched shape data including geometry and energy
        """
        # Use match_result_to_geopandas to get link-level data
        gdf = match_result_to_geopandas(results)

        if gdf.empty:
            # match_result_to_geopandas silently drops any result carrying an
            # "error" key, so an empty gdf usually means every query errored.
            # Surface a breakdown of why so failures aren't invisible.
            results_list = [results] if isinstance(results, dict) else results
            n_total = len(results_list)
            errored = [r for r in results_list if isinstance(r, dict) and "error" in r]
            no_path = [
                r
                for r in results_list
                if isinstance(r, dict)
                and "error" not in r
                and r.get("matched_path") is None
            ]
            logger.warning(
                "No map matching results returned: %d/%d queries errored, "
                "%d succeeded but had no matched_path",
                len(errored),
                n_total,
                len(no_path),
            )
            # Log a few distinct error messages so the root cause is visible.
            distinct_errors: dict[str, int] = {}
            for r in errored:
                msg = str(r.get("error"))
                distinct_errors[msg] = distinct_errors.get(msg, 0) + 1
            for msg, count in sorted(
                distinct_errors.items(), key=lambda kv: kv[1], reverse=True
            )[:5]:
                logger.warning("  map-match error (x%d): %s", count, msg)
            return pd.DataFrame()

        # Add shape_id to each result
        if isinstance(results, dict):
            results = [results]

        # Build shape_id mapping from match_id
        shape_id_map = {i: sid for i, sid in enumerate(shape_ids)}
        gdf["shape_id"] = gdf["match_id"].map(shape_id_map)

        # edge_distance is in miles (from compass config with distance_unit = "miles")
        # Keep as-is for powertrain which expects miles
        return cast(pd.DataFrame, gdf)

    @staticmethod
    def _extract_edge_states(
        route: dict[str, Any], shape_id: str
    ) -> list[dict[str, Any]]:
        """Flatten per-edge state (speed, energy, etc.) from a GeoJSON route output.

        Requires ``route = "geo_json"`` on the ``traversal`` output plugin
        (the package default), which emits one GeoJSON Feature per traversed
        edge with a ``properties.state`` dict of every named state variable
        (e.g. ``edge_speed``, ``transit_speed`` when configured, per-edge
        energy fields) at that edge — the true per-link values, as opposed to
        the trip-level ``traversal_summary`` aggregate.
        """
        path = route.get("path", {})
        features = path.get("features", []) if isinstance(path, dict) else []
        records: list[dict[str, Any]] = []
        for feature in features:
            props = feature.get("properties", {})
            edge_id = props.get("edge_id")
            if edge_id is None:
                continue
            record: dict[str, Any] = {"shape_id": shape_id, "edge_id": int(edge_id)}
            state = props.get("state", {})
            if isinstance(state, dict):
                record.update(state)
            records.append(record)
        return records

    def predict_energy(
        self,
        add_hvac: bool = False,
        scale_to_year: bool = False,
        include_stop_penalty: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """
        Predict energy consumption by map matching once, then running
        CompassApp.run_calculate_path for each vehicle model.

        This method:
        1. Runs map matching ONCE to get road-level attributes (distance, speed, grade)
        2. Extracts edge_ids from the map-matched paths
        3. Runs CompassApp.run_calculate_path for each vehicle model with model_name
        4. Expands trips to service dates for every model and aggregates blocks

        This is much more efficient than the previous approach of running
        map matching per vehicle model, since map matching is computationally
        expensive and the road attributes are the same regardless of vehicle type.

        Energy modeling is handled entirely by RouteE-Compass's powertrain
        traversal models, eliminating the need for the nrel.routee.powertrain package.

        Args:
            add_hvac: Whether to add HVAC energy consumption to trip-level results
            scale_to_year: Whether to project the feed's typical weekday service onto
                uncovered dates so trip results span a full year
            include_stop_penalty: Whether to include the GTFS-stop kinetic-energy
                penalty at each stop location

        Returns:
            Dictionary with keys:
                - 'link': DataFrame with link-level predictions for all models
                - 'trip': DataFrame with trip-level predictions for all models
                - '<model_name>_link': Link-level predictions for specific model
                - '<model_name>_trip': Trip-level predictions for specific model
                - 'block': Daily block-level predictions for all models
                - '<model_name>_block': Daily block predictions for specific model

        Raises:
            RuntimeError: If GTFS data hasn't been loaded yet
            ValueError: If vehicle model is not supported
        """

        if self.feed is None or self.trips.empty or self.shapes.empty:
            raise RuntimeError("Must call load_gtfs_data() before predicting energy")

        if self.vehicle_models is None:
            vehicle_models_list = list(VEHICLE_MODELS.keys())
        else:
            vehicle_models_list = list(self.vehicle_models)

        # Validate vehicle models
        for model in vehicle_models_list:
            if model not in VEHICLE_MODELS:
                raise ValueError(
                    f"Unsupported vehicle model: {model}. "
                    f"Supported models: {list(VEHICLE_MODELS.keys())}"
                )

        logger.info(
            f"Predicting energy for {len(vehicle_models_list)} vehicle model(s)..."
        )
        self.energy_predictions = {}
        trip_dates = build_trip_dates(
            self.feed,
            self.trips,
            service_date=self._service_date,
            scale_to_year=scale_to_year,
        )

        if self.app is None:
            self.load_compass_app()

        # Get edge-level results ONCE (map matching, or routed deadhead edges)
        link_results = self._get_shape_link_results()
        if link_results.empty:
            logger.warning("No map matching results — cannot predict energy")
            return self.energy_predictions

        self.matched_shapes = link_results

        # Extract edge_ids per shape from map-matched results
        shapes_edge_ids: dict[str, list[dict[str, int]]] = {}
        for shape_id, group in link_results.groupby("shape_id"):
            edges: list[dict[str, int]] = []
            for _, row in group.iterrows():
                edge_entry: dict[str, int] = {"edge_id": int(row["edge_id"])}
                if "edge_list_id" in row and pd.notna(row["edge_list_id"]):
                    edge_entry["edge_list_id"] = int(row["edge_list_id"])
                edges.append(edge_entry)
            shapes_edge_ids[str(shape_id)] = edges

        # HVAC demand depends only on the schedule and weather, so compute it
        # once and reuse it for every electric model.
        hvac_energy: pd.DataFrame | None = None
        if add_hvac and any(
            VEHICLE_MODELS[name]["energy_field"] == "trip_energy_electric"
            for name in vehicle_models_list
        ):
            logger.info("Adding HVAC energy impacts...")
            hvac_energy = add_HVAC_energy(
                self.feed,
                self.trips,
                self.output_dir,
                service_date=self._service_date,
                scale_to_year=scale_to_year,
            )

        # Run run_calculate_path for each vehicle model
        all_link_results: list[pd.DataFrame] = []
        all_trip_results: list[pd.DataFrame] = []

        for model_name in vehicle_models_list:
            logger.info(f"Running energy prediction via CompassApp for: {model_name}")

            model_config = VEHICLE_MODELS[model_name]
            energy_field = model_config["energy_field"]

            # Build queries with model_name parameter. Time-of-day traversal
            # models need start_time/start_weekday (top-level here) to select the
            # correct speed profile when evaluating the matched path's energy.
            shape_start_times = self._shape_start_times()
            default_time = ("12:00:00", self._service_weekday or "monday")
            shape_id_list = list(shapes_edge_ids.keys())
            queries = []
            for sid in shape_id_list:
                query: dict[str, Any] = {
                    "path": shapes_edge_ids[sid],
                    "model_name": model_name,
                    "weights": {"trip_time": 1.0},
                    "include_stop_penalty": include_stop_penalty,
                }
                start_time, start_weekday = shape_start_times.get(
                    str(sid), default_time
                )
                query["start_time"] = start_time
                query["start_weekday"] = start_weekday
                queries.append(query)

            # Run calculate path via CompassApp
            assert self.app is not None, "CompassApp must be loaded"
            results = self.app.run_calculate_path(queries)
            if isinstance(results, dict):
                results = [results]

            # Process results: extract energy from traversal_summary, and
            # per-edge state (speed, energy, etc. — including transit_speed
            # when a speed_model_dir/transit_speed model is configured) from
            # the per-edge GeoJSON route output (route="geo_json" in
            # transit_energy.toml).
            energy_records: list[dict[str, Any]] = []
            edge_state_records: list[dict[str, Any]] = []
            for sid, result in zip(shape_id_list, results):
                if "error" in result:
                    logger.warning(
                        f"run_calculate_path error for shape {sid}, "
                        f"model {model_name}: {result['error']}"
                    )
                    continue

                route = result.get("route", {})
                summary = route.get("traversal_summary", {})

                # Extract energy value from traversal summary. Powertrain models
                # report kWh; convert to the reported fuel unit (gallons diesel,
                # GGE, ...) so downstream consumers get consistent fuel units.
                energy_entry = summary.get(energy_field, {})
                energy_value = energy_entry.get("value", 0.0)
                kwh_per_output_unit = float(
                    model_config.get("kwh_per_output_unit", 1.0)
                )
                energy_used = float(energy_value) / kwh_per_output_unit

                # Extract distance
                distance_entry = summary.get("edge_distance", {})
                distance_value = distance_entry.get("value", 0.0)

                energy_records.append(
                    {
                        "shape_id": sid,
                        "energy_used": energy_used,
                        "miles": float(distance_value),
                        "vehicle": model_name,
                        "energy_unit": model_config["unit"],
                    }
                )
                edge_state_records.extend(self._extract_edge_states(route, sid))

            if not energy_records:
                logger.warning(f"No energy results for model {model_name}")
                continue

            energy_by_shape = pd.DataFrame(energy_records)

            # Build link-level results (map-match data + vehicle label)
            model_link_results = link_results.copy()
            model_link_results["vehicle"] = model_name
            # Merge shape-level energy onto link results for per-link context
            model_link_results = model_link_results.merge(
                energy_by_shape[["shape_id", "energy_used", "energy_unit"]],
                on="shape_id",
                how="left",
            )

            # Merge per-edge state (speed, per-edge energy, etc.) — actual
            # per-link values from Compass, as opposed to the trip-level
            # energy_used/miles above which are constant across a shape's links.
            # Joined on traversal order (in addition to edge_id) since a shape
            # can revisit the same edge_id more than once (e.g. loop routes).
            if edge_state_records:
                edge_states_df = pd.DataFrame(edge_state_records)
                edge_states_df["path_seq"] = edge_states_df.groupby(
                    "shape_id"
                ).cumcount()
                model_link_results["path_seq"] = model_link_results.groupby(
                    "shape_id"
                ).cumcount()
                # link_results already carries its own state columns from the
                # map matcher's internal path recalculation (using the fixed
                # representative mm_model_name, not necessarily this model) —
                # stale/wrong for this vehicle. Drop them so they don't collide
                # with (and get _x/_y suffixed against) the authoritative
                # per-vehicle values in edge_states_df.
                stale_state_cols = (
                    set(model_link_results.columns) & set(edge_states_df.columns)
                ) - {"shape_id", "edge_id", "path_seq"}
                model_link_results = model_link_results.drop(
                    columns=list(stale_state_cols)
                )
                model_link_results = model_link_results.merge(
                    edge_states_df,
                    on=["shape_id", "edge_id", "path_seq"],
                    how="left",
                ).drop(columns="path_seq")

            # Map shapes to trips
            shape_to_trips = self.trips[["trip_id", "shape_id"]].drop_duplicates()
            trip_results = energy_by_shape.merge(shape_to_trips, on="shape_id").drop(
                columns=["shape_id"]
            )
            trip_results = trip_results.merge(
                trip_dates, on="trip_id", validate="one_to_many"
            )

            # Optionally add HVAC to trip-level results (electric vehicles only).
            # Gate on the electric energy field rather than the unit, since
            # combustion models may also report energy in kWh.
            if (
                hvac_energy is not None
                and model_config["energy_field"] == "trip_energy_electric"
            ):
                trip_results = trip_results.merge(
                    hvac_energy.drop(columns="trip_is_within_gtfs_scope"),
                    on=["trip_id", "date"],
                    how="left",
                    validate="one_to_one",
                )
                missing_hvac = trip_results["hvac_energy_kWh"].isna()
                if missing_hvac.any():
                    logger.warning(
                        "HVAC energy missing for %d of %d electric trips; "
                        "energy_used reflects powertrain energy only for these.",
                        int(missing_hvac.sum()),
                        len(trip_results),
                    )

                trip_results["energy_used"] += trip_results["hvac_energy_kWh"].fillna(0)

            # Add all base GTFS trip data to the results
            trip_results = trip_results.merge(self.trips, on="trip_id")

            # Compute MPGe (miles per gallon equivalent) — a common efficiency
            # metric across all fuel types using EPA GGE conversion factors
            gge_per_unit = float(model_config["gge_per_unit"])
            gge_consumed = trip_results["energy_used"] * gge_per_unit
            trip_results["mpge"] = trip_results["miles"] / gge_consumed
            # Replace inf/negative with NaN for trips with zero or invalid energy
            trip_results.loc[gge_consumed <= 0, "mpge"] = float("nan")

            # Drop columns that are not useful in trip-level output
            trip_results = trip_results.drop(
                columns=["service_id", "route_desc", "route_type"],
                errors="ignore",
            )

            # Store results
            self.energy_predictions[f"{model_name}_link"] = model_link_results
            self.energy_predictions[f"{model_name}_trip"] = trip_results
            all_link_results.append(model_link_results)
            all_trip_results.append(trip_results)

        # Combine all models
        if all_link_results:
            self.energy_predictions["link"] = pd.concat(
                all_link_results, ignore_index=True
            )
        if all_trip_results:
            self.energy_predictions["trip"] = pd.concat(
                all_trip_results, ignore_index=True
            )
            daily_trips = self.energy_predictions["trip"]
            unassigned = daily_trips.loc[~usable_block_ids(daily_trips)]
            if not unassigned.empty:
                logger.warning(
                    "Excluded %d trips without block IDs from block results",
                    unassigned["trip_id"].nunique(),
                )
            self.energy_predictions["block"] = aggregate_block_predictions(
                daily_trips,
                vehicle_specs=load_vehicle_specs(vehicle_models_list),
                explode_routes=self.explode_block_routes,
            )
            for model_name in vehicle_models_list:
                trip_key = f"{model_name}_trip"
                if trip_key in self.energy_predictions:
                    self.energy_predictions[f"{model_name}_block"] = (
                        self.energy_predictions["block"]
                        .loc[self.energy_predictions["block"]["vehicle"] == model_name]
                        .reset_index(drop=True)
                    )

        logger.info("Energy prediction complete")
        return self.energy_predictions

    def get_link_predictions(self, vehicle_model: str | None = None) -> pd.DataFrame:
        """
        Get link-level energy predictions.

        Args:
            vehicle_model: Specific model name, or None for all models

        Returns:
            DataFrame with predictions, or None if not yet computed
        """
        key = f"{vehicle_model}_link" if vehicle_model else "link"
        if key not in self.energy_predictions:
            raise KeyError(
                f"No link-level predictions found for '{key}'. "
                "Call predict_energy() before accessing results."
            )
        return self.energy_predictions[key]

    def get_trip_predictions(self, vehicle_model: str | None = None) -> pd.DataFrame:
        """
        Get trip-level energy predictions.

        Args:
            vehicle_model: Specific model name, or None for all models

        Returns:
            DataFrame with predictions

        Raises:
            KeyError: If predictions have not been generated yet
        """
        key = f"{vehicle_model}_trip" if vehicle_model else "trip"
        if key not in self.energy_predictions:
            raise KeyError(
                f"No trip-level predictions found for '{key}'. "
                "Call predict_energy() before accessing results."
            )
        return self.energy_predictions[key]

    def get_block_predictions(self, vehicle_model: str | None = None) -> pd.DataFrame:
        """Get daily block demand with and without modeled deadhead.

        Parameters
        ----------
        vehicle_model : str or None
            Specific model name, or None for all models.

        Returns
        -------
        pd.DataFrame
            Block predictions, empty if no modeled trips have usable block IDs.

        Raises
        ------
        KeyError
            If predictions for the requested model have not been generated.
        """
        key = f"{vehicle_model}_block" if vehicle_model else "block"
        if key not in self.energy_predictions:
            raise KeyError(
                f"No block-level predictions found for '{key}'. "
                "Call predict_energy() before accessing results."
            )
        return self.energy_predictions[key]

    def save_results(
        self,
        output_dir: str | Path | None = None,
        save_geometry: bool = True,
        save_inputs: bool = False,
        save_tods: bool = True,
        save_trip_level: bool = True,
        save_link_level: bool = True,
        save_block_level: bool = True,
        save_route_shapes: bool = True,
        save_vehicle_specs: bool = True,
    ) -> None:
        """
        Save prediction results to CSV files.

        Args:
            output_dir: Directory to save results. If None, uses self.output_dir,
                defaulting to the current working directory if that is also None.
            save_geometry: Whether to save link geometry separately. Has no
                effect if ``save_link_level`` is False.
            save_inputs: Whether to save RouteE input features
            save_tods: Whether to write TODS supplement files for deadhead trips.
                Files are written to a ``tods/`` subdirectory. Has no effect if
                no deadhead trips were added.
            save_trip_level: Whether to export daily trip energy predictions.
            save_link_level: Whether to export link energy predictions.
            save_block_level: Whether to export daily block energy predictions.
            save_route_shapes: Whether to export per-route energy summaries on
                each route's most common shape as ``routes.geojson``.
            save_vehicle_specs: Whether to export the vehicle capacity summary
                that block feasibility flags are derived from. Batch pipelines
                that call this once per dataset under a shared root directory
                should pass False here and write one shared ``vehicles.csv`` at
                that root instead, via :func:`routee.transit.vehicle_specs.save_vehicle_specs_csv`.

        Raises:
            RuntimeError: If no predictions have been generated yet
        """
        if not self.energy_predictions:
            raise RuntimeError("No predictions to save. Call predict_energy() first.")

        if output_dir:
            output_path = Path(output_dir)
        elif self.output_dir:
            output_path = self.output_dir
        else:
            output_path = Path.cwd()

        output_path.mkdir(parents=True, exist_ok=True)

        # Save link-level predictions
        if save_link_level and "link" in self.energy_predictions:
            link_df = self.energy_predictions["link"].copy()

            # Optionally save geometry separately
            if save_geometry and "geom" in link_df.columns:
                geom_df = pd.concat([link_df["road_id"], link_df.pop("geom")], axis=1)
                geom_df = geom_df.drop_duplicates(subset="geom")
                geom_path = output_path / "link_geometry.csv"
                geom_df.to_csv(geom_path, index=False)
                logger.info(f"Saved link geometry to {geom_path}")

            link_path = output_path / "link_energy_predictions.csv"
            link_df.to_csv(link_path, index=False)
            logger.info(f"Saved link predictions to {link_path}")

        # Save trip-level predictions
        if save_trip_level and "trip" in self.energy_predictions:
            trip_df = self.energy_predictions["trip"].copy()
            # If feed_id and dataset_id are supplied, add these columns
            if self.dataset_id is not None:
                trip_df["dataset_id"] = self.dataset_id

            if self.feed_id is not None:
                trip_df["feed_id"] = self.feed_id

            trip_path = output_path / "trip_energy_predictions.csv"
            trip_df.to_csv(trip_path, index=False, date_format="%Y-%m-%d")
            logger.info(f"Saved trip predictions to {trip_path}")

        if save_block_level and "block" in self.energy_predictions:
            block_df = self.energy_predictions["block"].copy()
            for column in BLOCK_ROUTE_LIST_COLUMNS:
                if column in block_df:
                    block_df[column] = block_df[column].map(json.dumps)
            block_path = output_path / "block_energy_predictions.csv"
            block_df.to_csv(block_path, index=False, date_format="%Y-%m-%d")
            logger.info(f"Saved block predictions to {block_path}")

        if save_route_shapes and "trip" in self.energy_predictions:
            routes_gdf = build_route_shapes(
                self.trips, self.shapes, self.energy_predictions["trip"]
            )
            routes_path = output_path / "routes.geojson"
            routes_gdf.to_file(routes_path, driver="GeoJSON")
            logger.info(f"Saved {len(routes_gdf)} route shapes to {routes_path}")

        if save_vehicle_specs:
            specs_path = save_vehicle_specs_csv(
                self.vehicle_models or list(VEHICLE_MODELS.keys()),
                output_path / "vehicles.csv",
            )
            logger.info(f"Saved vehicle specifications to {specs_path}")

        # Save RouteE inputs
        if save_inputs and not self.routee_inputs.empty:
            inputs_df = self.routee_inputs.copy()
            if "geom" in inputs_df.columns:
                inputs_df = inputs_df.drop(columns="geom")
            inputs_path = output_path / "routee_inputs.csv"
            inputs_df.to_csv(inputs_path, index=False)
            logger.info(f"Saved RouteE inputs to {inputs_path}")

        # Save TODS supplement files for inferred deadhead trips
        if save_tods and not self._deadhead_trips.empty:
            assert self.feed is not None, "GTFS feed must be loaded"
            tods_dir = output_path / "tods"
            write_tods_deadhead(
                deadhead_trips=self._deadhead_trips,
                deadhead_stop_times=self._deadhead_stop_times,
                deadhead_stops=self._deadhead_stops,
                shapes=self.shapes,
                gtfs_stops=self._gtfs_stops,
                output_dir=tods_dir,
                fta_depots=self._fta_depots if not self._fta_depots.empty else None,
            )
            logger.info(f"Saved TODS supplement files to {tods_dir}")
