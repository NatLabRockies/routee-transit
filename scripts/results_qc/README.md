# Results QC

Quality checks for the output of a batch run (see [`../hpc/`](../hpc/)) before
the results are shared for T3CO runs or the FTA app. It only reads each
dataset's `results/` folder, so it runs on Kestrel or on a local copy of the
database, and doesn't need the RouteE-Transit build.

## Usage

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from
the repo root:

```bash
uv run --project scripts/results_qc python scripts/results_qc/qc_national_results.py \
    /path/to/routee-transit-db-10-21-2026 --out reports/qc_national
```

On Kestrel you can use the `hpc` env instead, which already has these packages:
`pixi run -e hpc python scripts/results_qc/qc_national_results.py <db_root>`.

On a shared login node, submit it as a batch job instead of running directly
(concurrent runs have been observed to stall from I/O contention):
```bash
sbatch --export="ALL,DB_ROOT=/path/to/routee-transit-db,OUT_DIR=reports/qc_national" \
    scripts/results_qc/sbatch_qc_national_results.sh
```

To go faster on a large database:

- `--max_datasets 50` analyzes a random sample of 50 datasets (`--seed` picks a
  different sample).
- `--datasets mdb-117 mdb-205` analyzes only those datasets, by feed or dataset ID.
- `--skip_daily` skips the block files, which are the slowest part to read, and
  leaves out the by-day section.
- `--n_processes` sets how many datasets are read in parallel.

`<db_root>` is the batch database folder: it holds `feeds.csv` and one folder per
dataset, each with a `results/` subfolder. Outputs go to `--out`
(`reports/` is gitignored):

| file | contents |
| --- | --- |
| `qc_report.html` | Self-contained report with all plots and tables |
| `agency_vehicle_summary.csv` | One row per dataset and bus: annual miles, deadhead and HVAC shares, energy per mile (native units and kWh-equivalent), trip-rate percentiles |
| `trip_rate_histograms.csv` | Trip-level kWh-equivalent per mile histograms per bus, weighted by days run |
| `daily_energy_by_agency.csv.gz` | Daily energy and block count per dataset and bus, from the block results |
| `dataset_status.csv` | Run status per dataset, joined to feed name, state and region |
| `flags.csv` | Results that fail a plausibility check |

## Comparing two runs

`compare_db_runs.py` diffs two db roots covering the same datasets (e.g. to
validate a code change by rerunning the same GTFS inputs into a new root):

```bash
uv run --project scripts/results_qc python scripts/results_qc/compare_db_runs.py \
    /path/to/old-db-root /path/to/new-db-root --out reports/compare_run
```

On Kestrel, submit it as a batch job instead of running directly on the login
node (same rationale as `sbatch_qc_national_results.sh` above):
```bash
sbatch --export="ALL,OLD_DB_ROOT=/path/to/old-db-root,NEW_DB_ROOT=/path/to/new-db-root,OUT_DIR=reports/compare_run" \
    scripts/results_qc/sbatch_compare_db_runs.sh
```

| file | contents |
| --- | --- |
| `status_transitions.csv` | `run_status.csv` status in the old vs. new run, per dataset |
| `structure_diff.csv` | `results/` files present in only one run, per dataset (big caches like `compass_app/`/`counties/`/`TMY/`/`tods/` are only checked for presence, not diffed file-by-file) |
| `energy_unit_changes.csv` | `(dataset_id, vehicle)` pairs where `energy_unit` differs between runs |
| `energy_diff_summary.csv` | Per-vehicle `energy_used` % difference, for datasets that succeeded in both runs and report the same unit |

## Compressing block results

National batch runs write `block_energy_predictions.csv` in the exploded
schema (one row per block and revenue route, scalar `route_id`/`agency_id` —
see [`../hpc/`](../hpc/)'s `analyze_full_feed.py`). `compress_block_results.py`
converts it to the compressed schema (one row per block, `route_ids`/
`agency_ids` lists) without rerunning any analysis:

```bash
pixi run -e hpc python scripts/results_qc/compress_block_results.py /path/to/routee-transit-db
```

Per dataset, this renames the exploded source to
`block_energy_predictions_expanded.csv` and writes the compressed result as
`block_energy_predictions.csv` (the default/no-suffix name). Idempotent: a
rerun finds the already-renamed `_expanded` file and leaves it alone.

## What it checks

- **Energy per mile** for every bus, at the agency and trip level, on one
  kWh-equivalent axis (33.705 kWh per GGE) so all fuels compare directly.
- **Region**: agency rates by Census region, and maps of agency rates.
- **Day to day**: energy is computed once per GTFS shape per bus, so only
  electric-bus HVAC changes from day to day. The report divides daily electric
  energy by same-size diesel energy to remove service-level changes and show the
  seasonal HVAC signal by region. It also shows service level by day of week.
- **Deadhead and HVAC shares** of miles and energy.
- **Flags**: rates outside loose screening ranges, deadhead over 25% of miles,
  HVAC over 40% of energy, over 1% of trips with zero miles or bad MPGe, and
  ordering checks within an agency (60 ft above 40 ft, hybrid below diesel,
  electric below diesel). The thresholds are constants at the top of the
  script. They are screening bounds, not validation targets.
