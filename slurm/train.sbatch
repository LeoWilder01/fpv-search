#!/bin/bash
# MAPPO self-play training on MIT ORCD Engaging (CPU only). Submit from the repo root:
#   sbatch slurm/train.sbatch                      # seed 0 -> runs/mappo_s0
#   sbatch --array=0-3 slurm/train.sbatch          # seeds 0..3, one job each
#   RUN=v5 sbatch slurm/train.sbatch --lr 1e-4     # run name + extra/overriding train_mappo.py options
# Options given on the sbatch command line override the #SBATCH lines below, e.g. a preemptable
# 48 h job that is requeued automatically:  sbatch -p mit_preemptable --requeue -t 48:00:00 slurm/train.sbatch
# The trainer resumes from runs/<RUN>_s<SEED>/ckpt_last.pt, so after a time limit or a preemption
# submitting the same command again continues the run.
#SBATCH -J fpv-train
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 12:00:00
#SBATCH -o runs/slurm_logs/%x_%j.out

type module >/dev/null 2>&1 || source /etc/profile
module load miniforge
source activate "${FPV_ENV:-fpv}" || exit 1
export PYTHONNOUSERSITE=True
set -eo pipefail

[ -f scripts/train_mappo.py ] || { echo "submit this from the repo root"; exit 1; }

SEED=${SLURM_ARRAY_TASK_ID:-${SEED:-0}}
RUN=${RUN:-mappo}
THREADS=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$THREADS
OUT=runs/${RUN}_s${SEED}

echo "job ${SLURM_JOB_ID:-local} on $(hostname) | seed $SEED | threads $THREADS | out $OUT | $(date)"

# Settings of the current runs (README, "v4b"). Anything after the script name on the sbatch
# command line is appended here; a repeated option replaces the default.
python scripts/train_mappo.py --env v1 --heads hier --rnn gru \
    --updates 2000 --episodes_per_update 16 --eval_every 50 --eval_seeds 50 \
    --commit_max 60 --cov_reward 0.01 --cov_anneal 1000 1600 \
    --pool_frac 0.25 --base_frac 0.25 --base_opps solo split \
    --eval_opps solo split together split_eaves \
    --threads "$THREADS" --seed "$SEED" --out "$OUT" "$@"
