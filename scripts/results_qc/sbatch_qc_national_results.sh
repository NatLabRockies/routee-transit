#!/bin/bash
#
# Run qc_national_results.py as a batch job instead of on a shared login node,
# where two concurrent runs were observed to stall indefinitely (likely I/O
# contention against /projects/teta from both reading hundreds of datasets'
# result files at once).
#
# Submit from the repo root, one job per database:
#   sbatch --export="ALL,DB_ROOT=/projects/teta/dmccabe/routee-transit-db-20261120,OUT_DIR=reports/qc_national_20261120" \
#       scripts/results_qc/sbatch_qc_national_results.sh
#
#SBATCH --job-name=routee-qc
#SBATCH --account=teta
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=shared
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=routee-qc-%j.out

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}"
cd "$REPO_ROOT" || exit 1

PIXI_ENV="${ROUTEE_PIXI_ENV:-hpc}"

if [ -z "${DB_ROOT:-}" ]; then
    echo "ERROR: DB_ROOT must be set, e.g."
    echo "  sbatch --export=\"ALL,DB_ROOT=/path/to/routee-transit-db,OUT_DIR=reports/qc_x\" $0"
    exit 1
fi
OUT_DIR="${OUT_DIR:-reports/qc_national}"
N_PROCESSES="${N_PROCESSES:-16}"

echo "[$(date '+%F %T')] Job ${SLURM_JOB_ID:-local} on $(hostname)"
echo "[$(date '+%F %T')] DB root: $DB_ROOT"
echo "[$(date '+%F %T')] Output:  $OUT_DIR"

pixi run -e "$PIXI_ENV" python scripts/results_qc/qc_national_results.py \
    "$DB_ROOT" --out "$OUT_DIR" --n_processes "$N_PROCESSES"

echo "[$(date '+%F %T')] Done."
