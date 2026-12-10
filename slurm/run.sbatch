#!/bin/bash
# Run any command of this repo as a CPU job on MIT ORCD Engaging. Submit from the repo root:
#   sbatch slurm/run.sbatch python scripts/comm_tests_v1.py --ckpts runs/mappo_s0/ckpt_2000.pt --opponents solo split
#   sbatch slurm/run.sbatch python scripts/eval_ckpt_v1.py --ckpts runs/mappo_s0/ckpt_2000.pt --opponent split
#   sbatch -c 4 slurm/run.sbatch python scripts/run_matchups.py --testset configs/testset_v0.yaml --out runs/baselines_v0
#   sbatch -p mit_quicktest -t 15 slurm/run.sbatch python -m pytest -q
# The analysis scripts start their own worker processes (--procs, default 8 or 16); keep -c at least that large.
#SBATCH -J fpv-run
#SBATCH -p mit_normal
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o runs/slurm_logs/%x_%j.out

type module >/dev/null 2>&1 || source /etc/profile
module load miniforge
source activate "${FPV_ENV:-fpv}" || exit 1
export PYTHONNOUSERSITE=True
set -eo pipefail

[ $# -gt 0 ] || { echo "usage: sbatch slurm/run.sbatch <command> [args...]"; exit 1; }
export OMP_NUM_THREADS=1  # one thread per worker process

echo "job ${SLURM_JOB_ID:-local} on $(hostname) | $(date) | $*"
"$@"
