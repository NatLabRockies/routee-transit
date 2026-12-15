from pathlib import Path

__all__ = [
    "GTFSEnergyPredictor",
    "build_corridor_polygon",
    "create_deadhead_shapes",
    "gtfs_time_to_query_time",
    "add_HVAC_energy",
    "write_tods_deadhead",
    "sample_inputs_path",
    "ntd_path",
    "load_ntd_facilities",
    "match_agency_to_ntd",
    "NTDAgencyMatch",
]

from .deadhead_router import create_deadhead_shapes, gtfs_time_to_query_time
from .gtfs_processing import build_corridor_polygon
from .ntd import (
    NTDAgencyMatch,
    load_ntd_facilities,
    match_agency_to_ntd,
)
from .osmnx_patches import patch_osmnx_elevation_squeeze_bug
from .predictor import GTFSEnergyPredictor
from .thermal_energy import add_HVAC_energy
from .tods_export import write_tods_deadhead

# Must run before any graph build (TransitCompassApp.from_graph -> osmnx's
# add_node_elevations_raster), which forks worker processes that inherit
# whatever is already patched at that point.
patch_osmnx_elevation_squeeze_bug()


def package_root() -> Path:
    """Return the path to the routee.transit package"""
    return Path(__file__).parent


def sample_inputs_path() -> Path:
    """Return the path to the sample inputs directory"""
    return package_root() / "resources" / "sample_inputs"


def ntd_path() -> Path:
    """Return the path to the bundled NTD resources directory"""
    return package_root() / "resources" / "ntd"
