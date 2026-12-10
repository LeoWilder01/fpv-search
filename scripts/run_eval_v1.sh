#!/usr/bin/env bash
# Evaluation standard v1 (docs/EVAL_STANDARD_v1.md): plays every game the standard asks for and writes the tables.
#   bash scripts/run_eval_v1.sh [procs] [seeds] [out]        defaults: 16 processes, 200 seeds, runs/eval_v1
# 200 seeds x 2 sides = 400 games per cell, the number the standard requires. Nothing is trained. An interrupted
# run continues where it stopped; after adding a line to configs/eval_v1_teams.txt only the new games are played.
set -euo pipefail
cd "$(dirname "$0")/.."
PROCS=${1:-16}; SEEDS=${2:-200}; OUT=${3:-runs/eval_v1}
PY=${PYTHON:-python}
TEAMS=$(sed 's/#.*//' configs/eval_v1_teams.txt | awk 'NF {print $1}' | tr '\n' ' ')
REF="checkpoints/mappo_v3_s0_u1800.pt checkpoints/mappo_v3_s1_u1950.pt checkpoints/mappo_v4b_s1_u1900.pt"
RULES="solo split together split_intercept"

# the v5 checkpoints are in the repository as a zip
if ! ls runs/v5*/ckpt_2000.pt >/dev/null 2>&1 && [ -f runs/v5_checkpoints_20261203.zip ]; then
    unzip -n -q runs/v5_checkpoints_20261203.zip 'v5*/ckpt_2000.pt' -d runs/
fi
for f in $TEAMS $REF; do [ -f "$f" ] || { echo "missing checkpoint: $f (see configs/eval_v1_teams.txt)"; exit 1; }; done

mkdir -p "$OUT"
{ echo "date     $(date -u +%FT%TZ)"; echo "commit   $(git rev-parse HEAD 2>/dev/null || echo unknown)$(git rev-parse HEAD >/dev/null 2>&1 && ! git diff --quiet && echo ' +local changes' || true)"
  echo "host     $(uname -srm)"; echo "python   $($PY -c 'import sys, torch, numpy; print(sys.version.split()[0], "torch", torch.__version__, "numpy", numpy.__version__)')"
  echo "seeds    $SEEDS (x2 sides)"; echo "teams    $TEAMS"; } > "$OUT/env.txt"

play() { $PY scripts/scorecard_v1.py --seeds "$SEEDS" --procs "$PROCS" --out "$OUT" "$@" | grep -E "to play|^  job" || true; }
echo "== 1/4 measures 1-6: rule opponents, training map";        play --a $TEAMS --b $RULES
echo "== 2/4 measure 7: messages blocked, against the listener"; play --a $TEAMS --b split_intercept --conditions a_deaf_mate b_deaf_opp
echo "== 3/4 measure 8: reference learned opponents";            play --a $TEAMS --b $REF
echo "== 4/4 measure 9: held-out map";                           play --a $TEAMS --b $RULES --maps birmingham_center

$PY scripts/scorecard_v1.py --report-only --out "$OUT" --by team  > "$OUT/scorecard_by_team.txt"
$PY scripts/scorecard_v1.py --report-only --out "$OUT" --by group > "$OUT/scorecard_by_group.txt"
$PY scripts/scorecard_summary_v1.py --out "$OUT" > "$OUT/scorecard_summary.txt"
echo "done: $(wc -l < "$OUT/games.jsonl") game rows in $OUT/games.jsonl; tables in $OUT/*.txt; environment in $OUT/env.txt"
