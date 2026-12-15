#!/bin/bash
#
# Run compare_db_runs.py as a batch job instead of on a shared login node,
# where large per-dataset result scans have been observed to OOM/stall
# (same I/O-contention concern as sbatch_qc_national_results.sh).
#
# Submit from the repo root:
#   sbatch --export="ALL,OLD_DB_ROOT=/projects/teta/.../routee-transit-db-11-23-2026,NEW_DB_ROOT=/projects/teta/.../routee-transit-db-12-07-2026,OUT_DIR=reports/compare_11-23_vs_12-07" \
#       scripts/results_qc/sbatch_compare_db_runs.sh
#
#SBATCH --job-name=compare-db-runs
#SBATCH --account=teta
#SBATCH --partition=medmem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=compare-db-runs-%j.out

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}"
cd "$REPO_ROOT" || exit 1

PIXI_ENV="${ROUTEE_PIXI_ENV:-hpc}"

if [ -z "${OLD_DB_ROOT:-}" ] || [ -z "${NEW_DB_ROOT:-}" ]; then
    echo "ERROR: OLD_DB_ROOT and NEW_DB_ROOT must be set, e.g."
    echo "  sbatch --export=\"ALL,OLD_DB_ROOT=/path/to/old,NEW_DB_ROOT=/path/to/new,OUT_DIR=reports/compare_x\" $0"
    exit 1
fi
OUT_DIR="${OUT_DIR:-reports/compare_run}"

echo "[$(date '+%F %T')] Job ${SLURM_JOB_ID:-local} on $(hostname)"
echo "[$(date '+%F %T')] Old root: $OLD_DB_ROOT"
echo "[$(date '+%F %T')] New root: $NEW_DB_ROOT"
echo "[$(date '+%F %T')] Output:   $OUT_DIR"

pixi run -e "$PIXI_ENV" python scripts/results_qc/compare_db_runs.py \
    "$OLD_DB_ROOT" "$NEW_DB_ROOT" --out "$OUT_DIR"

echo "[$(date '+%F %T')] Done."
