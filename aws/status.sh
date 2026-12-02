#!/bin/bash
# Progress of the trainings under runs/: last update and the latest evaluation of each.   bash aws/status.sh [TAG]
VENV=${FPV_VENV:-$HOME/fpv-env}
source "$VENV/bin/activate" 2>/dev/null
echo "running trainings: $(pgrep -fc 'scripts/train_mappo.py')"
python3 - "${1:-}" <<'PY'
import glob, json, sys
for d in sorted(glob.glob(f"runs/{sys.argv[1]}*/train_log.jsonl")):
    rows = [json.loads(l) for l in open(d) if l.strip()]
    if not rows:
        continue
    last = rows[-1]
    ev = next((r for r in reversed(rows) if "vs_solo" in r or "vs_split_eaves" in r), None)
    tgt = last.get("msg_TARGET_coord", 0) + last.get("msg_TARGET_street", 0) + last.get("msg_TARGET_private", 0)
    s = f"{d.split('/')[1]:16s} update {last['update']:4d}"
    if tgt > 0:
        s += f" | TARGET reports private {last.get('msg_TARGET_private', 0) / tgt:.2f}"
    if ev:
        s += f" | eval at {ev['update']}: " + "  ".join(f"{k[3:]} {v['win']:.2f}/{v['loss']:.2f}" for k, v in ev.items() if k.startswith("vs_"))
    print(s)
PY
