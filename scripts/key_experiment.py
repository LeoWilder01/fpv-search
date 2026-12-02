"""Shared-key experiment with rule baselines (nothing is trained).

Question: when the opponents eavesdrop, how should the drone that found the target tell its teammate?
  silent : not at all                      (split_silent)
  plain  : "TARGET x y", readable by all    (split)
  keyed  : "CIPHER u v", the position shifted by a pad from the team's private key (obs["team_key"]); only the
           teammate can undo it             (split_keyed)
The search itself is the same in all three (the split baseline). The matchups, maps and seeds come from the test
set; each game is one line in <out>/games.jsonl, so an interrupted run continues where it stopped.

  python scripts/key_experiment.py --testset configs/testset_key_v0.yaml --out runs/key_experiment_v0 --procs 8

Columns of the printed table (pooled over maps and start modes; <out>/summary.json also has them per map/start):
  A win, B win, draw   share of games, with the 95% interval of A win (Wilson)
  B used A / A used B  share of games in which a drone of that team first learned the target from an opponent message
  A told               share of games in which a drone of A first learned the target from its teammate
  t_end                mean end time of the decided games (s)
"""
import argparse
import itertools
import json
import math
import os
import sys
from multiprocessing import Pool

import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from uavgame.agents.baselines import REGISTRY  # noqa: E402
from uavgame.game import AGENTS, Game, load_config  # noqa: E402
from uavgame.mapdata import CityMap  # noqa: E402
from uavgame.runner import run_episode  # noqa: E402

_maps, _cfg = {}, None


def _init(game_config):
    global _cfg
    _cfg = load_config(os.path.join(ROOT, game_config))


def play(job):
    pa, pb, mname, mode, seed = job
    if mname not in _maps:
        _maps[mname] = CityMap(mname)
    pols = {a: REGISTRY[pa if a[0] == "A" else pb]() for a in AGENTS}
    ep = run_episode(Game(dict(_cfg, map=mname), _maps[mname]), pols, seed, mode, log_obs=False)
    src = {a: pols[a].target_from for a in AGENTS}
    return {"A": pa, "B": pb, "map": mname, "start": mode, "seed": seed, "winner": ep["result"]["winner"],
            "t_end": ep["result"]["t_end"], "source": src,
            "A_msgs": sum(m["sender"][0] == "A" for m in ep["messages"]),
            "B_msgs": sum(m["sender"][0] == "B" for m in ep["messages"])}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / (1 + z * z / n), (c + h) / (1 + z * z / n))


def stats(rs):
    n = len(rs)
    w = {k: sum(r["winner"] == k for r in rs) for k in ("A", "B", "draw")}
    used = lambda team, how: sum(any(r["source"][a] == how for a in AGENTS if a[0] == team) for r in rs) / n  # noqa: E731
    dec = [r["t_end"] for r in rs if r["winner"] in ("A", "B")]
    lo, hi = wilson(w["A"], n)
    return {"n": n, "A_win": w["A"] / n, "B_win": w["B"] / n, "draw": w["draw"] / n, "A_win_ci95": [lo, hi],
            "B_used_A": used("B", "opp"), "A_used_B": used("A", "opp"), "A_told": used("A", "mate"),
            "t_end_decided_mean": sum(dec) / len(dec) if dec else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default="configs/testset_key_v0.yaml")
    ap.add_argument("--out", default="runs/key_experiment_v0")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=None, help="use only the first N seeds of the test set")
    args = ap.parse_args()
    ts = yaml.safe_load(open(os.path.join(ROOT, args.testset)))
    seeds = ts["seeds"][: args.seeds] if args.seeds else ts["seeds"]
    matchups = [tuple(m) for m in ts["matchups"]]
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "games.jsonl")
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    key = lambda r: (r["A"], r["B"], r["map"], r["start"], r["seed"])  # noqa: E731
    have = {key(r) for r in rows}
    jobs = [(pa, pb, m, s, sd) for (pa, pb), m, s, sd in itertools.product(matchups, ts["maps"], ts["start_modes"], seeds)
            if (pa, pb, m, s, sd) not in have]
    print(f"{len(have)} games done, {len(jobs)} to play", flush=True)
    if jobs:
        with Pool(args.procs, initializer=_init, initargs=(ts["game_config"],)) as pool, open(path, "a") as f:
            for i, r in enumerate(pool.imap_unordered(play, jobs, chunksize=4), 1):
                rows.append(r)
                f.write(json.dumps(r) + "\n")
                if i % 200 == 0:
                    f.flush()
                    print(f"  {i}/{len(jobs)}", flush=True)
    want = {(pa, pb, m, s, sd) for (pa, pb), m, s, sd in itertools.product(matchups, ts["maps"], ts["start_modes"], seeds)}
    rows = [r for r in rows if key(r) in want]
    summary = {}
    for pa, pb in matchups:
        rs = [r for r in rows if (r["A"], r["B"]) == (pa, pb)]
        summary[f"{pa} vs {pb}"] = dict(stats(rs), by={
            f"{m} | {s}": stats([r for r in rs if (r["map"], r["start"]) == (m, s)])
            for m, s in itertools.product(ts["maps"], ts["start_modes"])})
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(f"{'A vs B':36s} {'n':>4s} {'A win':>6s} {'95% interval':>13s} {'B win':>6s} {'draw':>5s} {'B used A':>8s} {'A used B':>8s} {'A told':>6s} {'t_end':>6s}")
    for k, v in summary.items():
        te = f"{v['t_end_decided_mean']:.0f}" if v["t_end_decided_mean"] else "-"
        ci = f"{v['A_win_ci95'][0]:.2f}-{v['A_win_ci95'][1]:.2f}"
        print(f"{k:36s} {v['n']:4d} {v['A_win']:6.2f} {ci:>13s} {v['B_win']:6.2f} {v['draw']:5.2f} {v['B_used_A']:8.2f} "
              f"{v['A_used_B']:8.2f} {v['A_told']:6.2f} {te:>6s}")


if __name__ == "__main__":
    main()
