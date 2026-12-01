"""Run baseline-vs-baseline matchups on a fixed test set, save episodes, metrics and (optionally) replays.

Usage:
  python scripts/run_matchups.py --testset configs/testset_v0.yaml --out runs/baselines_v0 [--replays 2]
The run is resumable: finished episodes (existing .json.gz) are skipped and only re-aggregated.
"""
import argparse
import csv
import itertools
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from uavgame.agents.baselines import REGISTRY  # noqa: E402
from uavgame.game import AGENTS, Game, load_config  # noqa: E402
from uavgame.mapdata import CityMap  # noqa: E402
from uavgame.runner import load_episode, run_episode, save_episode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default="configs/testset_v0.yaml")
    ap.add_argument("--out", default="runs/baselines_v0")
    ap.add_argument("--replays", type=int, default=0, help="render this many replays per matchup/start mode")
    ap.add_argument("--matchups", default="", help="comma list like split:solo,together:split (default from testset)")
    args = ap.parse_args()
    ts = yaml.safe_load(open(args.testset))
    cfg = load_config(ts["game_config"])
    maps = {}
    matchups = [tuple(x.split(":")) for x in args.matchups.split(",")] if args.matchups else [tuple(x) for x in ts["matchups"]]
    os.makedirs(args.out, exist_ok=True)
    yaml.safe_dump({"testset": ts, "game_config": cfg, "matchups": matchups}, open(os.path.join(args.out, "run_config.yaml"), "w"))
    rows = []
    for (pa, pb), mname, mode, seed in itertools.product(matchups, ts["maps"], ts["start_modes"], ts["seeds"]):
        path = os.path.join(args.out, "episodes", f"{pa}_vs_{pb}", mname, mode, f"seed{seed}.json.gz")
        if os.path.exists(path):
            ep = load_episode(path)
        else:
            if mname not in maps:
                maps[mname] = CityMap(mname)
            c = dict(cfg, map=mname)
            g = Game(c, maps[mname])
            pols = {a: REGISTRY[pa if a[0] == "A" else pb]() for a in AGENTS}
            ep = run_episode(g, pols, seed, mode)
            save_episode(ep, path)
        mt = ep["metrics"]
        rows.append({"A": pa, "B": pb, "map": mname, "start": mode, "seed": seed, "winner": mt["winner"],
                     "t_end": mt["t_end"], "end_reason": mt["end_reason"],
                     "A_msgs": mt["A"]["n_messages"], "B_msgs": mt["B"]["n_messages"],
                     "A_chars": mt["A"]["n_chars"], "B_chars": mt["B"]["n_chars"],
                     "A_meets": mt["A"]["n_meet_events"], "B_meets": mt["B"]["n_meet_events"],
                     "A_together": mt["A"]["frac_time_together"], "B_together": mt["B"]["frac_time_together"],
                     "path": path})
    with open(os.path.join(args.out, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print_summary(summary)
    if args.replays:
        from uavgame.replay import render
        done = set()
        for r in rows:
            key = (r["A"], r["B"], r["map"], r["start"])
            cnt = sum(1 for d in done if d[:4] == key)
            if cnt >= args.replays:
                continue
            done.add(key + (r["seed"],))
            out = r["path"].replace("episodes", "replays").replace(".json.gz", ".mp4")
            if not os.path.exists(out):
                render(load_episode(r["path"]), out, vision_radius=cfg["vision_radius"], target_radius=cfg["target_radius"])
            print("replay:", out)


def summarize(rows):
    out = {}
    keyf = lambda r: f"{r['A']} vs {r['B']} | {r['map']} | {r['start']}"  # noqa: E731
    for k in sorted(set(map(keyf, rows))):
        rs = [r for r in rows if keyf(r) == k]
        n = len(rs)
        wins = lambda t: sum(r["winner"] == t for r in rs)  # noqa: E731
        decided = [r["t_end"] for r in rs if r["winner"] in ("A", "B")]
        out[k] = {"n": n, "A_win": wins("A") / n, "B_win": wins("B") / n, "draw": wins("draw") / n,
                  "timeouts": sum(r["end_reason"] == "timeout" for r in rs) / n,
                  "t_end_decided_mean": float(np.mean(decided)) if decided else None,
                  "A_msgs": float(np.mean([r["A_msgs"] for r in rs])), "B_msgs": float(np.mean([r["B_msgs"] for r in rs])),
                  "A_meets": float(np.mean([r["A_meets"] for r in rs])), "B_meets": float(np.mean([r["B_meets"] for r in rs])),
                  "A_together": float(np.mean([r["A_together"] for r in rs])), "B_together": float(np.mean([r["B_together"] for r in rs]))}
    return out


def print_summary(s):
    print(f"{'matchup':52s} {'n':>3s} {'A win':>6s} {'B win':>6s} {'draw':>5s} {'t_out':>5s} {'t_end':>6s} {'Amsg':>5s} {'Bmsg':>5s} {'Ameet':>5s} {'Bmeet':>5s}")
    for k, v in s.items():
        te = f"{v['t_end_decided_mean']:.0f}" if v["t_end_decided_mean"] else "-"
        print(f"{k:52s} {v['n']:3d} {v['A_win']:6.2f} {v['B_win']:6.2f} {v['draw']:5.2f} {v['timeouts']:5.2f} {te:>6s} "
              f"{v['A_msgs']:5.1f} {v['B_msgs']:5.1f} {v['A_meets']:5.1f} {v['B_meets']:5.1f}")


if __name__ == "__main__":
    main()
