"""Games between two trained v1 checkpoints (analysis only; nothing is trained).

Every checkpoint of --a plays every checkpoint of --b on the held-out seeds (1000..), each seed twice with the
sides swapped. Each team runs with the MAEnv options of its own checkpoint, so a team trained with --private key
can meet one trained with --private meet. Checkpoints are grouped by run name without the seed (runs/v5key_s0 and
runs/v5key_s1 -> "v5key"); results are pooled per pair of groups.

Conditions:
  normal    : as trained
  a_deaf    : the --a team never receives the --b team's messages (what does a gain from listening to b?)
  b_deaf    : the --b team never receives the --a team's messages

  python scripts/crossplay_v1.py --a runs/v5key_s*/ckpt_2000.pt --b runs/v5meet_s*/ckpt_2000.pt --procs 16

Columns (from the --a team's side): win / loss / draw; "used opp" = share of games in which a drone of that team
flew to a target position reported by the opponents (move action "opponent's TARGET"); "knew via opp" = share of
games in which a drone first learned a target position from an opponent message; "TARGET style" = how that team's
drones wrote their first target report (coord / street / private).
"""
import numpy as np  # noqa: I001  (numpy before torch)
import argparse
import collections
import itertools
import json
import math
import os
import re
import sys
from multiprocessing import Pool

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from uavgame.game import AGENTS, load_config  # noqa: E402
from uavgame.mapdata import CityMap  # noqa: E402
from uavgame.policy import load_actor  # noqa: E402
from uavgame.rl_env_v1 import MOVE_OPP, MSG_ACTIONS, N_MOVE, N_MSG, OBS_DIM, MAEnv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--a", nargs="+", required=True)
ap.add_argument("--b", nargs="+", required=True)
ap.add_argument("--conditions", nargs="+", default=["normal", "a_deaf", "b_deaf"])
ap.add_argument("--seeds", type=int, default=50)
ap.add_argument("--map", default="cambridge_center")
ap.add_argument("--procs", type=int, default=16)
ap.add_argument("--out", default=os.path.join(ROOT, "runs/analysis_v5/crossplay.json"))
args = ap.parse_args()
cfg = load_config(os.path.join(ROOT, "configs/game_v0.yaml"))


def run_name(path):
    return os.path.basename(os.path.dirname(os.path.abspath(path)))


def group(path):
    return re.sub(r"_s\d+$", "", run_name(path))


def job(spec):
    ca, cb, cond = spec
    torch.set_num_threads(1)
    actors = {"a": load_actor(ca, OBS_DIM, N_MOVE, N_MSG), "b": load_actor(cb, OBS_DIM, N_MOVE, N_MSG)}
    assert actors["a"].env_kw["commit_max"] == actors["b"].env_kw["commit_max"], "checkpoints differ in commit_max"
    cmap = CityMap(args.map)
    rows = []
    for seed in range(1000, 1000 + args.seeds):
        for a_team in ("A", "B"):
            side = {a_team: "a", ("B" if a_team == "A" else "A"): "b"}  # team letter -> which checkpoint
            env = MAEnv(cfg, cmap, commit_max=actors["a"].env_kw["commit_max"],
                        private={t: actors[side[t]].env_kw["private"] for t in "AB"})
            obs, masks = env.reset(seed, "random")
            deaf = {t for t in "AB" if cond == side[t] + "_deaf"}
            hid = {x: actors[side[x[0]]].init_hidden(1) for x in AGENTS}
            used_opp = {"a": False, "b": False}
            via = {x: None for x in AGENTS}       # how the drone first got a target position
            style = {x: None for x in AGENTS}     # style of the drone's first TARGET message
            done = False
            while not done:
                acts = {}
                for x in AGENTS:
                    f = env.feat[x]
                    if via[x] is None:
                        via[x] = "self" if f.self_tgt is not None else "mate" if "TARGET" in f.rep["mate"] \
                            else "opp" if "TARGET" in f.rep["opp"] else None
                    o = torch.as_tensor(obs[x])[None]
                    mm, sm = (torch.as_tensor(m)[None] for m in masks[x])
                    with torch.no_grad():
                        (dm, ds), hid[x] = actors[side[x[0]]].step(o, hid[x], mm, sm)
                    mv, mg = int(dm.mode()), int(ds.mode())
                    if mv == MOVE_OPP:
                        used_opp[side[x[0]]] = True
                    if mg and style[x] is None and MSG_ACTIONS[mg][0] == "TARGET" and f._texts[mg] is not None \
                            and env.obs[x]["can_message_in"] <= 0:
                        style[x] = MSG_ACTIONS[mg][1]
                    acts[x] = env.to_game_action(x, mv, mg)
                env.obs, rew, done, info = env.game.step(acts)
                for x in AGENTS:
                    o_raw = env.obs[x]
                    if x[0] in deaf:
                        o_raw = dict(o_raw, inbox=[m for m in o_raw["inbox"] if m["sender"][0] == x[0]])
                        env.obs[x] = o_raw
                    env.feat[x].update(o_raw)
                if not done:
                    obs, masks = env.observe()
            w = info["winner"]
            rows.append({"res": "draw" if w == "draw" else ("win" if side[w] == "a" else "loss"), "t_end": env.game.t,
                         "used_opp": used_opp,
                         "via_opp": {s: any(via[x] == "opp" for x in AGENTS if side[x[0]] == s) for s in "ab"},
                         "style": {s: [style[x] for x in AGENTS if side[x[0]] == s and style[x]] for s in "ab"}})
    return ca, cb, cond, rows


def wilson(k, n, z=1.96):
    p = k / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / (1 + z * z / n), (c + h) / (1 + z * z / n)


if __name__ == "__main__":
    specs = [(a, b, c) for a, b in itertools.product(args.a, args.b) if os.path.abspath(a) != os.path.abspath(b)
             for c in args.conditions]
    print(f"{len(specs)} jobs x {2 * args.seeds} games", flush=True)
    with Pool(args.procs) as pool:
        out = pool.map(job, specs, chunksize=1)
    agg, by_run = collections.defaultdict(list), collections.defaultdict(list)
    for ca, cb, cond, rows in out:
        agg[(group(ca), group(cb), cond)] += rows
        by_run[(run_name(ca), run_name(cb), cond)] += rows
    summary = []
    print(f"{'a':10s} {'b':10s} {'cond':7s} {'n':>5s} {'a win':>6s} {'95% int.':>10s} {'loss':>5s} {'draw':>5s} | "
          f"{'a used opp':>10s} {'b used opp':>10s} | {'a knew via opp':>14s} {'b knew via opp':>14s} | TARGET style a (c/s/p)   b (c/s/p)")
    for (ga, gb, cond), rows in sorted(agg.items()):
        n = len(rows)
        cnt = collections.Counter(r["res"] for r in rows)
        lo, hi = wilson(cnt["win"], n)
        st = {}
        for s in "ab":
            c = collections.Counter(x for r in rows for x in r["style"][s])
            tot = sum(c.values()) or 1
            st[s] = [round(c[k] / tot, 2) for k in ("coord", "street", "private")]
        row = {"a": ga, "b": gb, "cond": cond, "n": n, "win": cnt["win"] / n, "loss": cnt["loss"] / n, "draw": cnt["draw"] / n,
               "win_ci95": [lo, hi], "t_end_mean": float(np.mean([r["t_end"] for r in rows])),
               "a_used_opp": float(np.mean([r["used_opp"]["a"] for r in rows])),
               "b_used_opp": float(np.mean([r["used_opp"]["b"] for r in rows])),
               "a_via_opp": float(np.mean([r["via_opp"]["a"] for r in rows])),
               "b_via_opp": float(np.mean([r["via_opp"]["b"] for r in rows])), "a_style": st["a"], "b_style": st["b"]}
        summary.append(row)
        print(f"{ga:10s} {gb:10s} {cond:7s} {n:5d} {row['win']:6.2f} {lo:5.2f}-{hi:4.2f} {row['loss']:5.2f} {row['draw']:5.2f} | "
              f"{row['a_used_opp']:10.2f} {row['b_used_opp']:10.2f} | {row['a_via_opp']:14.2f} {row['b_via_opp']:14.2f} | "
              f"{'/'.join(f'{v:.2f}' for v in st['a']):>22s}   {'/'.join(f'{v:.2f}' for v in st['b'])}")
    runs = []
    print("\nper pair of runs (the checkpoints of a run pooled):")
    for (ra, rb, cond), rows in sorted(by_run.items()):
        n = len(rows)
        cnt = collections.Counter(r["res"] for r in rows)
        runs.append({"a": ra, "b": rb, "cond": cond, "n": n, "win": cnt["win"] / n, "loss": cnt["loss"] / n, "draw": cnt["draw"] / n,
                     "a_used_opp": float(np.mean([r["used_opp"]["a"] for r in rows])),
                     "b_used_opp": float(np.mean([r["used_opp"]["b"] for r in rows]))})
        print(f"{ra:12s} {rb:12s} {cond:7s} {n:5d}  a win {cnt['win'] / n:.2f}  loss {cnt['loss'] / n:.2f}  draw {cnt['draw'] / n:.2f}"
              f" | a used opp {runs[-1]['a_used_opp']:.2f}  b used opp {runs[-1]['b_used_opp']:.2f}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"groups": summary, "runs": runs}, open(args.out, "w"), indent=1)
