"""Monkeypatches for known third-party library bugs.

Each patch checks for the exact bug signature before touching library
internals, so an upstream fix (newer osmnx version) won't silently mask a
different regression.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable

    import pandas as pd


def _query_raster_fixed(
    nodes: pd.DataFrame, filepath: str | Path, band: int
) -> Iterable[tuple[Any, float]]:
    """Fixed replacement for ``osmnx.elevation._query_raster``.

    Must be a module-level function (not a closure) so multiprocessing can
    pickle it by reference when osmnx dispatches it to worker processes via
    ``Pool.starmap_async`` — a nested function raises ``Can't get local
    object`` when the workers try to unpickle it.
    """
    import rasterio

    with rasterio.open(filepath) as raster:
        values = np.array(tuple(raster.sample(nodes.to_numpy(), band)), dtype=float)
        values = np.atleast_1d(values.squeeze())
        values[values == raster.nodata] = np.nan
        return zip(nodes.index, values, strict=True)


_query_raster_fixed._routee_transit_patched = True  # type: ignore[attr-defined]


def patch_osmnx_elevation_squeeze_bug() -> None:
    """Fix osmnx's ``elevation._query_raster`` 0-d squeeze bug.

    ``np.array(...).squeeze()`` collapses a single-node, single-band raster
    sample (shape ``(1, 1)``) all the way down to a 0-d scalar, and the
    following ``zip(nodes.index, values, strict=True)`` then raises
    ``TypeError: iteration over a 0-d array``. This hits any dataset where a
    multiprocessing elevation chunk happens to contain exactly one node —
    ``osmnx.add_node_elevations_raster`` is called with no ``cpus`` arg (see
    ``nrel.routee.compass``'s ``io/utils.py``), so chunk sizes/boundaries vary
    run to run, meaning the same dataset can hit this on one run and not the
    next. Replaces ``_query_raster`` with an otherwise-identical
    implementation that keeps the result at least 1-D.
    """
    import osmnx.elevation as ox_elevation

    if getattr(ox_elevation._query_raster, "_routee_transit_patched", False):
        return

    ox_elevation._query_raster = _query_raster_fixed
