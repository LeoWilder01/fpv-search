#!/bin/bash
# v5 experiment: does the policy learn to use a teammate-only message when opponents eavesdrop?
# Starts four trainings in the background (they keep running after you log out), two seeds each of
#   key  : --private key   the private style is the shared-key cipher, always available
#   meet : --private meet  the private style needs a private meeting (as in v1-v4); the control
# Everything else is the v4b setting, except that the rule opponents in training are solo and split_eaves
# (an eavesdropper) instead of solo and split.
#
#   bash aws/train_v5.sh [UPDATES] [extra train_mappo.py options]      # from the repo root
#   TAG=smoke bash aws/train_v5.sh 2                                   # quick test: 2 updates + one evaluation
#   AUTO_STOP=1 bash aws/train_v5.sh                                   # full run (2000 updates), then power off
# Output: runs/<TAG><mode>_s<seed>/ (TAG defaults to v5). Progress: bash aws/status.sh
# Starting it again with the same TAG continues unfinished runs from their last checkpoint.
set -eo pipefail
VENV=${FPV_VENV:-$HOME/fpv-env}
[ -f scripts/train_mappo.py ] || { echo "run this from the repo root"; exit 1; }
source "$VENV/bin/activate"
UPDATES=${1:-2000}
TAG=${TAG:-v5}
THREADS=${THREADS:-4}
if pgrep -f "train_mappo.py.*runs/${TAG}(key|meet)_s" > /dev/null; then
    echo "trainings with TAG=$TAG are already running (bash aws/status.sh); not starting again"; exit 1
fi
for mode in key meet; do
    for seed in 0 1; do
        out=runs/${TAG}${mode}_s${seed}
        mkdir -p "$out"
        OMP_NUM_THREADS=$THREADS nohup python scripts/train_mappo.py --env v1 --heads hier --rnn gru \
            --updates "$UPDATES" --episodes_per_update 16 --eval_every 50 --eval_seeds 50 \
            --commit_max 60 --cov_reward 0.01 --cov_anneal 1000 1600 \
            --pool_frac 0.25 --base_frac 0.25 --base_opps solo split_eaves \
            --eval_opps solo split together split_eaves \
            --threads "$THREADS" --private "$mode" --seed "$seed" --out "$out" "${@:2}" >> "$out/stdout.log" 2>&1 &
        echo "started $out (pid $!)"
    done
done
if [ "${AUTO_STOP:-0}" = "1" ]; then
    # power the machine off when all four have ended (an EC2 instance then goes to "stopped")
    nohup bash -c "sleep 60; while pgrep -f 'train_mappo.py.*runs/${TAG}(key|meet)_s' > /dev/null; do sleep 60; done; sudo shutdown -h now" > /dev/null 2>&1 &
    echo "the machine will power off when the four trainings have ended"
fi
