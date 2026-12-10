#!/bin/bash
# One-time setup on MIT ORCD Engaging. Run on a login node, from the repo root:
#   bash slurm/setup_env.sh
# Creates the conda environment "fpv" (override with FPV_ENV=name) with Python 3.11 and the
# packages of requirements.txt, and the log directory used by the job scripts.
type module >/dev/null 2>&1 || source /etc/profile
ENV_NAME=${FPV_ENV:-fpv}

[ -f requirements.txt ] || { echo "run this from the repo root"; exit 1; }

module load miniforge
if ! conda env list | grep -qE "^${ENV_NAME}[[:space:]]"; then
    mamba create -y -n "$ENV_NAME" python=3.11 || exit 1
fi
source activate "$ENV_NAME" || exit 1
export PYTHONNOUSERSITE=True

set -eo pipefail
# Training runs on CPU only, so the small CPU build of PyTorch is enough. When a GPU is needed
# (image encoder), reinstall with:  pip install --force-reinstall torch
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

mkdir -p runs/slurm_logs
python -c "import sys, torch; print('python', sys.version.split()[0], '| torch', torch.__version__)"
echo "Environment '$ENV_NAME' is ready. Next: sbatch -p mit_quicktest -t 15 slurm/run.sbatch python -m pytest -q"
