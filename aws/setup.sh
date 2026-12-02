#!/bin/bash
# One-time setup on a plain Linux machine without Slurm (e.g. an AWS EC2 instance, Ubuntu 24.04).
# Run from the repo root:   bash aws/setup.sh
# Creates the virtualenv ~/fpv-env (override with FPV_VENV=path), installs the CPU build of PyTorch and the
# requirements, and runs the tests.
set -eo pipefail
VENV=${FPV_VENV:-$HOME/fpv-env}
[ -f requirements.txt ] || { echo "run this from the repo root"; exit 1; }
python3 --version
if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV" || { sudo apt-get update -q && sudo apt-get install -y -q python3-venv && python3 -m venv "$VENV"; }
fi
source "$VENV/bin/activate"
pip install -q --upgrade pip
pip install -q torch --index-url https://download.pytorch.org/whl/cpu   # training runs on CPU only
pip install -q -r requirements.txt
python -m pytest -q
echo "Ready. Next: TAG=smoke bash aws/train_v5.sh 2"
