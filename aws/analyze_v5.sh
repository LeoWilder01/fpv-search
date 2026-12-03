#!/bin/bash
# Analysis after aws/train_v5.sh has finished (plays games, trains nothing). From the repo root:
#   bash aws/analyze_v5.sh [TAG]          # TAG defaults to v5; results in runs/analysis_<TAG>/
# 1. summary.txt        means of the in-training evaluations and message statistics over updates 1000-2000
# 2. crossplay_*.txt    key teams against meet teams (and key-key, meet-meet as references), also with one side
#                       deaf to the other: who gains what from listening to the opponents
# 3. comm_tests.txt     each final checkpoint against rule teams, normal / deaf to teammate / deaf to opponents
set -eo pipefail
VENV=${FPV_VENV:-$HOME/fpv-env}
[ -f scripts/crossplay_v1.py ] || { echo "run this from the repo root"; exit 1; }
source "$VENV/bin/activate"
TAG=${1:-v5}
P=${PROCS:-$(nproc)}
N=${SEEDS:-50}   # held-out seeds per pairing (each played from both sides)
OUT=runs/analysis_${TAG}
mkdir -p "$OUT"
ck() { for s in 0 1; do for u in 1900 2000; do echo "runs/${TAG}$1_s${s}/ckpt_${u}.pt"; done; done; }
for f in $(ck key) $(ck meet); do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done

echo "== 1/3 summary"
python scripts/summarize_runs.py runs/${TAG}key_s0 runs/${TAG}key_s1 runs/${TAG}meet_s0 runs/${TAG}meet_s1 \
    --from ${FROM:-1000} --to ${TO:-2000} --out "$OUT/summary.json" | tee "$OUT/summary.txt"

echo "== 2/3 cross-play (about 10 minutes on 16 cores)"
python scripts/crossplay_v1.py --a $(ck key) --b $(ck meet) --seeds "$N" --procs "$P" --out "$OUT/crossplay_key_meet.json" | tee "$OUT/crossplay_key_meet.txt"
python scripts/crossplay_v1.py --a runs/${TAG}key_s0/ckpt_1900.pt runs/${TAG}key_s0/ckpt_2000.pt \
    --b runs/${TAG}key_s1/ckpt_1900.pt runs/${TAG}key_s1/ckpt_2000.pt --seeds "$N" --procs "$P" --out "$OUT/crossplay_key_key.json" | tee "$OUT/crossplay_key_key.txt"
python scripts/crossplay_v1.py --a runs/${TAG}meet_s0/ckpt_1900.pt runs/${TAG}meet_s0/ckpt_2000.pt \
    --b runs/${TAG}meet_s1/ckpt_1900.pt runs/${TAG}meet_s1/ckpt_2000.pt --seeds "$N" --procs "$P" --out "$OUT/crossplay_meet_meet.json" | tee "$OUT/crossplay_meet_meet.txt"

echo "== 3/3 message tests against rule teams (about 10 minutes)"
python scripts/comm_tests_v1.py --ckpts runs/${TAG}key_s0/ckpt_2000.pt runs/${TAG}key_s1/ckpt_2000.pt \
    runs/${TAG}meet_s0/ckpt_2000.pt runs/${TAG}meet_s1/ckpt_2000.pt --opponents solo split_eaves \
    --conditions normal deaf_mate deaf_opp --seeds "$N" --procs "$P" --out "$OUT/comm_tests.json" | tee "$OUT/comm_tests.txt"
echo "done: $OUT"
