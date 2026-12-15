"""Convert exploded block_energy_predictions.csv files to the compressed
route_ids/agency_ids list schema, without rerunning any analysis.

Only reads/writes each dataset's results/ folder, so it runs on Kestrel or a
local copy of the database and doesn't need the RouteE-Transit Rust build.

Naming convention: the exploded (one row per block and revenue route) source
is kept as block_energy_predictions_expanded.csv, and the compressed (one row
per block, route_ids/agency_ids lists) result takes the default
block_energy_predictions.csv name. Idempotent: reruns look for an
already-renamed _expanded source before falling back to the legacy
unsuffixed name, so this is safe to run again (e.g. after a new analysis run
that only produced the legacy exploded name).

Usage (from the repo root):
    pixi run -e hpc python scripts/results_qc/compress_block_results.py \\
        /path/to/routee-transit-db [--datasets mdb-117 mdb-205]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Hashable

import pandas as pd

from routee.transit.results import (
    BLOCK_ROUTE_LIST_COLUMNS,
    compress_exploded_block_routes,
)

logger = logging.getLogger("compress_block_results")

EXPANDED_NAME = "block_energy_predictions_expanded.csv"
COMPRESSED_NAME = "block_energy_predictions.csv"

# GTFS IDs are strings per spec, but numeric-looking ones (e.g. agency_id "1")
# get silently read back as float64 (and re-saved as "1.0") if a blank value
# anywhere in the column makes pandas infer a numeric dtype instead.
ID_DTYPES: dict[Hashable, Any] = {"block_id": str, "route_id": str, "agency_id": str}


def convert_one(results_dir: Path) -> bool:
    """Convert one dataset's results/ folder; returns False if nothing to do."""
    expanded_path = results_dir / EXPANDED_NAME
    legacy_path = results_dir / COMPRESSED_NAME
    if expanded_path.exists():
        src = expanded_path
    elif legacy_path.exists():
        legacy_path.rename(expanded_path)
        src = expanded_path
    else:
        return False

    exploded = pd.read_csv(src, dtype=ID_DTYPES)
    compressed = compress_exploded_block_routes(exploded)
    for column in BLOCK_ROUTE_LIST_COLUMNS:
        compressed[column] = compressed[column].map(json.dumps)
    compressed.to_csv(results_dir / COMPRESSED_NAME, index=False)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db_root", type=Path)
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Specific dataset_id(s) to convert; default: all with block results",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    n_converted = 0
    for dataset_dir in sorted(p for p in args.db_root.iterdir() if p.is_dir()):
        if args.datasets and dataset_dir.name not in args.datasets:
            continue
        if convert_one(dataset_dir / "results"):
            n_converted += 1
            logger.info("Converted %s", dataset_dir.name)

    logger.info(
        "Converted %d dataset(s); %s is now compressed, %s holds the exploded source",
        n_converted,
        COMPRESSED_NAME,
        EXPANDED_NAME,
    )


if __name__ == "__main__":
    main()
