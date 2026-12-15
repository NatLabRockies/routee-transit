"""Compare two batch-run database roots covering (mostly) the same datasets.

Intended for validating a code/config change by rerunning the same GTFS
inputs into a new db root and comparing against a prior run: status
transitions (did anything that used to succeed start failing, or vice
versa?), `results/` file/dir structure differences, and per-trip energy
differences for datasets that succeeded in both runs.

Only reads each dataset's `run_status.csv` and `results/` folder, so it needs
no RouteE-Transit build. See this folder's README.

Usage (from the repo root):
    uv run --project scripts/results_qc python scripts/results_qc/compare_db_runs.py \\
        /path/to/old-db-root /path/to/new-db-root --out reports/compare_run

Outputs under --out:
    status_transitions.csv   status in old vs new, per dataset_id
    structure_diff.csv       results/ files present in only one run, per dataset
    energy_unit_changes.csv  (dataset_id, vehicle) pairs where energy_unit differs
    energy_diff_summary.csv  per-vehicle aggregated energy_used % difference
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger("compare_db_runs")

# Large per-dataset caches that are expected to differ byte-for-byte on a
# fresh build (OSM graph exports, ONNX speed model, Census county shapefile
# cache) and aren't meaningful to diff file-by-file; only their presence as a
# directory is checked.
CACHE_DIRS = {"compass_app", "counties", "TMY", "tods"}


def load_run_status(db_root: Path) -> pd.DataFrame:
    path = db_root / "run_status.csv"
    if not path.exists():
        raise FileNotFoundError(f"run_status.csv not found under {db_root}")
    return pd.read_csv(path)[["dataset_id", "status"]]


def compare_status(old_root: Path, new_root: Path) -> pd.DataFrame:
    old = load_run_status(old_root).rename(columns={"status": "status_old"})
    new = load_run_status(new_root).rename(columns={"status": "status_new"})
    merged = old.merge(new, on="dataset_id", how="outer")
    merged["status_old"] = merged["status_old"].fillna("missing")
    merged["status_new"] = merged["status_new"].fillna("missing")
    merged["changed"] = merged["status_old"] != merged["status_new"]
    return merged.sort_values(["changed", "dataset_id"], ascending=[False, True])


def results_file_set(dataset_dir: Path) -> set[str]:
    """Relative paths under results/, with large cache dirs collapsed to their name."""
    results_dir = dataset_dir / "results"
    if not results_dir.is_dir():
        return set()
    paths: set[str] = set()
    for p in results_dir.rglob("*"):
        if p.is_dir():
            continue
        rel = p.relative_to(results_dir)
        top = rel.parts[0]
        if top in CACHE_DIRS:
            paths.add(f"{top}/")
        else:
            paths.add(str(rel))
    return paths


def compare_structure(
    old_root: Path, new_root: Path, dataset_ids: list[str]
) -> pd.DataFrame:
    rows = []
    for dataset_id in dataset_ids:
        old_files = results_file_set(old_root / dataset_id)
        new_files = results_file_set(new_root / dataset_id)
        only_old = sorted(old_files - new_files)
        only_new = sorted(new_files - old_files)
        if only_old or only_new:
            rows.append(
                {
                    "dataset_id": dataset_id,
                    "only_in_old": ";".join(only_old),
                    "only_in_new": ";".join(only_new),
                }
            )
    return pd.DataFrame(rows, columns=["dataset_id", "only_in_old", "only_in_new"])


def load_trip_predictions(dataset_dir: Path) -> pd.DataFrame | None:
    path = dataset_dir / "results" / "trip_energy_predictions.csv"
    if not path.exists():
        return None
    # trip_id is inferred as int64 in some datasets and object (string) in
    # others, which breaks the merge below ("merge on object and int64
    # columns"); force a consistent dtype for the merge keys.
    df = pd.read_csv(path, dtype={"trip_id": str, "vehicle": str})
    return df


def compare_energy(
    old_root: Path, new_root: Path, dataset_ids: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    unit_change_rows = []
    diff_frames = []
    key_cols = ["trip_id", "vehicle"]

    for dataset_id in dataset_ids:
        old_df = load_trip_predictions(old_root / dataset_id)
        new_df = load_trip_predictions(new_root / dataset_id)
        if old_df is None or new_df is None:
            continue

        merged = old_df[[*key_cols, "energy_used", "energy_unit"]].merge(
            new_df[[*key_cols, "energy_used", "energy_unit"]],
            on=key_cols,
            how="inner",
            suffixes=("_old", "_new"),
        )
        if merged.empty:
            continue

        unit_mismatch = merged[merged["energy_unit_old"] != merged["energy_unit_new"]]
        if not unit_mismatch.empty:
            per_vehicle = unit_mismatch.groupby("vehicle").agg(
                n_trips=("trip_id", "count"),
                unit_old=("energy_unit_old", "first"),
                unit_new=("energy_unit_new", "first"),
            )
            for vehicle, row in per_vehicle.iterrows():
                unit_change_rows.append(
                    {
                        "dataset_id": dataset_id,
                        "vehicle": vehicle,
                        "n_trips": row["n_trips"],
                        "unit_old": row["unit_old"],
                        "unit_new": row["unit_new"],
                    }
                )

        same_unit = merged[
            merged["energy_unit_old"] == merged["energy_unit_new"]
        ].copy()
        if not same_unit.empty:
            same_unit["dataset_id"] = dataset_id
            same_unit["pct_diff"] = (
                (same_unit["energy_used_new"] - same_unit["energy_used_old"])
                / same_unit["energy_used_old"].replace(0, pd.NA)
                * 100
            )
            diff_frames.append(same_unit)

    unit_changes = pd.DataFrame(
        unit_change_rows,
        columns=["dataset_id", "vehicle", "n_trips", "unit_old", "unit_new"],
    )

    if diff_frames:
        all_diffs = pd.concat(diff_frames, ignore_index=True)
        summary = (
            all_diffs.groupby("vehicle")
            .agg(
                n_trips=("trip_id", "count"),
                n_datasets=("dataset_id", "nunique"),
                mean_pct_diff=("pct_diff", "mean"),
                median_pct_diff=("pct_diff", "median"),
                max_abs_pct_diff=("pct_diff", lambda s: s.abs().max()),
            )
            .reset_index()
            .sort_values("max_abs_pct_diff", ascending=False)
        )
    else:
        summary = pd.DataFrame(
            columns=[
                "vehicle",
                "n_trips",
                "n_datasets",
                "mean_pct_diff",
                "median_pct_diff",
                "max_abs_pct_diff",
            ]
        )

    return unit_changes, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old_db_root", type=Path)
    parser.add_argument("new_db_root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("reports/compare_run"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)

    status = compare_status(args.old_db_root, args.new_db_root)
    status.to_csv(args.out / "status_transitions.csv", index=False)
    n_changed = int(status["changed"].sum())
    logger.info(
        "Status: %d dataset(s) total, %d changed status old->new",
        len(status),
        n_changed,
    )

    both_success = status[
        (status["status_old"] == "success") & (status["status_new"] == "success")
    ]["dataset_id"].tolist()
    logger.info(
        "%d dataset(s) succeeded in both runs; comparing those", len(both_success)
    )

    structure = compare_structure(args.old_db_root, args.new_db_root, both_success)
    structure.to_csv(args.out / "structure_diff.csv", index=False)
    logger.info("%d dataset(s) with a results/ file set difference", len(structure))

    unit_changes, energy_summary = compare_energy(
        args.old_db_root, args.new_db_root, both_success
    )
    unit_changes.to_csv(args.out / "energy_unit_changes.csv", index=False)
    energy_summary.to_csv(args.out / "energy_diff_summary.csv", index=False)
    logger.info(
        "%d (dataset, vehicle) pair(s) with an energy_unit change", len(unit_changes)
    )
    logger.info("Wrote reports to %s", args.out)


if __name__ == "__main__":
    main()
