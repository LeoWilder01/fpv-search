"""Summary of training runs from their train_log.jsonl (no games are played).

For every run directory: the mean in-training evaluation (win / loss per opponent) and the mean message statistics
over a window of updates, then the same per group of runs (run name without the seed: v5key_s0, v5key_s1 -> v5key).

  python scripts/summarize_runs.py runs/v5key_s0 runs/v5key_s1 runs/v5meet_s0 runs/v5meet_s1 --from 1000 --to 2000

"eaves cost" = win vs split minus win vs split_eaves (the same seeds and games, except that the opponent also reads
the learned team's plain "TARGET x y" broadcasts). "TARGET style" = share of coord / street / private among the
TARGET messages sent in training games.
"""
import argparse
import collections
import json
import os
import re

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--from", dest="lo", type=int, default=1000)
ap.add_argument("--to", dest="hi", type=int, default=2000)
ap.add_argument("--out", default=None, help="also write the numbers to this JSON file")
args = ap.parse_args()


def load(d):
    rows = {}
    for l in open(os.path.join(d, "train_log.jsonl")):
        if l.strip():
            r = json.loads(l)
            rows[r["update"]] = r  # a resumed run can repeat updates: keep the last
    return [rows[u] for u in sorted(rows)]


def summarize(rows):
    w = [r for r in rows if args.lo <= r["update"] <= args.hi]
    ev = [r for r in w if any(k.startswith("vs_") for k in r)]
    out = {"last_update": rows[-1]["update"], "n_evals": len(ev), "n_updates": len(w)}
    for opp in sorted({k[3:] for r in ev for k in r if k.startswith("vs_")}):
        v = [r["vs_" + opp] for r in ev if "vs_" + opp in r]
        out["vs_" + opp] = {k: float(np.mean([x[k] for x in v])) for k in ("win", "loss", "draw")}
        out["vs_" + opp]["win_sd"] = float(np.std([x["win"] for x in v]))
    if "vs_split" in out and "vs_split_eaves" in out:
        out["eaves_cost"] = float(np.mean([r["vs_split"]["win"] - r["vs_split_eaves"]["win"] for r in ev]))
    s = {k: sum(r.get("msg_TARGET_" + k, 0.0) for r in w) for k in ("coord", "street", "private")}
    tot = sum(s.values()) or 1.0
    out["target_style"] = {k: v / tot for k, v in s.items()}
    for k in ("move_mate_target", "move_opp_target", "mean_t_end", "draw_frac", "msg_SILENT"):
        out[k] = float(np.mean([r[k] for r in w if k in r])) if any(k in r for r in w) else None
    return out


def line(name, o):
    opps = [k for k in o if k.startswith("vs_")]
    s = f"{name:14s} evals {o['n_evals']:2d} | " + "  ".join(f"{k[3:]} {o[k]['win']:.2f}/{o[k]['loss']:.2f}" for k in opps)
    if "eaves_cost" in o:
        s += f" | eaves cost {o['eaves_cost']:+.3f}"
    t = o["target_style"]
    s += f" | TARGET style c/s/p {t['coord']:.2f}/{t['street']:.2f}/{t['private']:.2f}"
    if o.get("move_opp_target") is not None:
        s += f" | to mate's {o['move_mate_target']:.4f} to opp's {o['move_opp_target']:.4f}"
    return s


res, groups = {}, collections.defaultdict(list)
print(f"means over updates {args.lo}-{args.hi}; per opponent: win/loss")
for d in args.runs:
    name = os.path.basename(os.path.normpath(d))
    res[name] = summarize(load(d))
    groups[re.sub(r"_s\d+$", "", name)].append(res[name])
    print(line(name, res[name]) + ("" if res[name]["last_update"] >= args.hi else f"   (run stopped at update {res[name]['last_update']})"))
print()
gres = {}
for g, rs in groups.items():
    o = {"n_evals": sum(r["n_evals"] for r in rs)}
    for k in rs[0]:
        if k.startswith("vs_"):
            o[k] = {q: float(np.mean([r[k][q] for r in rs])) for q in ("win", "loss", "draw")}
    for k in ("eaves_cost", "move_mate_target", "move_opp_target"):
        if rs[0].get(k) is not None:
            o[k] = float(np.mean([r[k] for r in rs]))
    o["target_style"] = {k: float(np.mean([r["target_style"][k] for r in rs])) for k in ("coord", "street", "private")}
    gres[g] = o
    print(line(f"{g} (x{len(rs)})", o))
if args.out:
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"window": [args.lo, args.hi], "runs": res, "groups": gres}, open(args.out, "w"), indent=1)
