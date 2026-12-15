"""Correct CNG energy_used/energy_unit in already-saved results, in place.

Historically `Transit_Bus_CNG_40ft`/`60ft` reported `energy_used` in raw kWh
(the powertrain model's native output) mislabeled as `energy_unit="kWh"`,
instead of converting it to the vehicle's actual fuel unit (gallons_gasoline
/ GGE) like every other combustion model. `mpge` and the block
`feasible_*` flags are unaffected (both already compare in the model's own
native unit, so relabeling/rescaling `energy_used` after the fact doesn't
change either).

Only safe to run against a results set whose CNG `.bin` model is identical to
the one used to compute the intended "corrected" values elsewhere (diff the
archived `results/compass_app/vehicles/Transit_Bus_CNG_*.bin` files first) —
otherwise this just relabels a different model's output, which is not the
same as rerunning with the corrected code.

Usage (from the repo root):
    pixi run -e hpc python scripts/results_qc/fix_cng_units.py /path/to/routee-transit-db
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Hashable

import pandas as pd

logger = logging.getLogger("fix_cng_units")

KWH_PER_GGE = 33.7
CNG_VEHICLES = {"Transit_Bus_CNG_40ft", "Transit_Bus_CNG_60ft"}

TRIP_FILES = ["trip_energy_predictions.csv"]
BLOCK_FILES = ["block_energy_predictions.csv", "block_energy_predictions_expanded.csv"]

# GTFS IDs are strings per spec, but numeric-looking ones (e.g. agency_id "1")
# get silently read back as float64 (and re-saved as "1.0") if a blank value
# anywhere in the column makes pandas infer a numeric dtype instead.
ID_DTYPES: dict[Hashable, Any] = {
    "trip_id": str,
    "route_id": str,
    "block_id": str,
    "shape_id": str,
    "agency_id": str,
}


def fix_trip_file(path: Path) -> bool:
    df = pd.read_csv(path, dtype=ID_DTYPES)
    mask = df["vehicle"].isin(CNG_VEHICLES) & (df["energy_unit"] == "kWh")
    if not mask.any():
        return False
    df.loc[mask, "energy_used"] /= KWH_PER_GGE
    df.loc[mask, "energy_unit"] = "gallons_gasoline"
    df.to_csv(path, index=False, date_format="%Y-%m-%d")
    return True


def fix_block_file(path: Path) -> bool:
    df = pd.read_csv(path, dtype=ID_DTYPES)
    mask = df["vehicle"].isin(CNG_VEHICLES) & (df["energy_unit"] == "kWh")
    if not mask.any():
        return False
    for col in ("energy_used_without_deadhead", "energy_used_with_deadhead"):
        df.loc[mask, col] /= KWH_PER_GGE
    df.loc[mask, "energy_unit"] = "gallons_gasoline"
    df.to_csv(path, index=False, date_format="%Y-%m-%d")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db_root", type=Path)
    parser.add_argument("--datasets", nargs="*", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    n_fixed = 0
    for dataset_dir in sorted(p for p in args.db_root.iterdir() if p.is_dir()):
        if args.datasets and dataset_dir.name not in args.datasets:
            continue
        results_dir = dataset_dir / "results"
        fixed_any = False
        for name in TRIP_FILES:
            path = results_dir / name
            if path.exists() and fix_trip_file(path):
                fixed_any = True
        for name in BLOCK_FILES:
            path = results_dir / name
            if path.exists() and fix_block_file(path):
                fixed_any = True
        if fixed_any:
            n_fixed += 1
            logger.info("Fixed %s", dataset_dir.name)

    logger.info("Fixed CNG units in %d dataset(s)", n_fixed)


if __name__ == "__main__":
    main()
