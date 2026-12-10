"""Scorecard: the same set of measurements for any pair of teams (analysis only; nothing is trained).

A team is a trained v1 checkpoint (*.pt) or a rule baseline name (solo, split, together, split_eaves, ...). Every
--a team plays every --b team on the held-out seeds (1000..), each seed twice with the sides swapped. A trained team
runs with the MAEnv options of its checkpoint. One line per game goes to <out>/games.jsonl (an interrupted run
continues where it stopped; --report-only prints the tables again without playing), so new measures can be defined
later from the same games.

Conditions (--conditions):
  normal        as trained
  a_deaf_mate   the a team does not receive its teammate's messages        (what are its own messages worth?)
  a_deaf_opp    the a team does not receive the b team's messages          (what does a gain from listening?)
  b_deaf_opp    the b team does not receive the a team's messages          (what does b gain from a's messages?)

  python scripts/scorecard_v1.py --a checkpoints/*.pt runs/v5*/ckpt_2000.pt --b solo split together split_eaves
  python scripts/scorecard_v1.py --a runs/v5key_s0/ckpt_2000.pt --b split_eaves --conditions normal a_deaf_mate b_deaf_opp

What is measured per game, for each side (all times in game seconds):
  seen      first time a drone of the side sees the target itself (engine truth)
  report    first TARGET message of the side, and how it was written (coord / street / private)
  knows     for each drone: when it first had a target position and from where (self / mate / opp)
Tables (from the a side's view):
  win/loss/draw with the 95% interval of win; found = a saw the target; saw 1st = a saw it before b (of the games
  where someone saw it); t_seen = median time of a's first sighting; prompt = a reported within 10 s of its first
  sighting (of the games that went on for 10 s more); close = median time from a's first sighting to a's win;
  win|1st, win|2nd = a's win rate when a / b saw the target first; leak = a drone of b first learned the target from
  an a message; heard = a drone of a first learned it from a b message.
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
from uavgame.agents.base import public_rules  # noqa: E402
from uavgame.agents.baselines import REGISTRY  # noqa: E402
from uavgame.game import AGENTS, load_config  # noqa: E402
from uavgame.mapdata import CityMap  # noqa: E402
from uavgame.policy import load_actor  # noqa: E402
from uavgame.rl_env_v1 import MSG_ACTIONS, N_MOVE, N_MSG, OBS_DIM, MAEnv  # noqa: E402

CONDITIONS = ("normal", "a_deaf_mate", "a_deaf_opp", "b_deaf_opp")
JOB_SEEDS = 25  # seeds per job: a job's games are written when it ends, so this is the most an interruption can lose
MIRROR = {"normal": "normal", "a_deaf_opp": "b_deaf_opp", "b_deaf_opp": "a_deaf_opp"}  # the same game seen from the b side
PROMPT_S = 10.0


def name_of(spec):
    """checkpoints/mappo_v4b_s0_u2000.pt -> v4b_s0_u2000 ; runs/v5key_s0/ckpt_2000.pt -> v5key_s0_u2000 ; split -> split"""
    if not spec.endswith(".pt"):
        return spec
    base = os.path.basename(spec)[:-3]
    if base.startswith("ckpt_"):
        return f"{os.path.basename(os.path.dirname(os.path.abspath(spec)))}_u{int(base[5:])}"
    return re.sub(r"^mappo_", "", base)


def group_of(name):
    """v4b_s0_u2000 -> v4b (seeds and checkpoints of a setting pooled)"""
    return re.sub(r"_s\d+(_u\d+)?$", "", name)


_maps, _actors, _cfg = {}, {}, None


def _actor(spec):
    if spec not in _actors:
        _actors[spec] = load_actor(spec, OBS_DIM, N_MOVE, N_MSG)
    return _actors[spec]


def play(spec_a, spec_b, cond, mname, seed, a_team, start):
    cmap = _maps.setdefault(mname, CityMap(mname))
    spec = {a_team: spec_a, ("B" if a_team == "A" else "A"): spec_b}  # team letter -> team spec
    side = {a_team: "a", ("B" if a_team == "A" else "A"): "b"}
    learned = {t: spec[t].endswith(".pt") for t in "AB"}
    kw = [_actor(spec[t]).env_kw for t in "AB" if learned[t]]
    assert len({k["commit_max"] for k in kw}) <= 1, "the two checkpoints differ in commit_max"
    private = {t: (_actor(spec[t]).env_kw["private"] if learned[t] else "meet") for t in "AB"}
    env = MAEnv(dict(_cfg, map=mname), cmap, commit_max=kw[0]["commit_max"] if kw else None, private=private)
    obs, masks = env.reset(seed, start)
    rule = {x: REGISTRY[spec[x[0]]]() for x in AGENTS if not learned[x[0]]}
    for x, p in rule.items():
        p.reset(x, cmap, public_rules(env.cfg), np.random.default_rng([seed, AGENTS.index(x)]))
    hid = {x: _actor(spec[x[0]]).init_hidden(1) for x in AGENTS if learned[x[0]]}
    deaf_mate = {t for t in "AB" if cond == side[t] + "_deaf_mate"}
    deaf_opp = {t for t in "AB" if cond == side[t] + "_deaf_opp"}
    knows = {x: None for x in AGENTS}   # [t, "self" | "mate" | "opp"]
    report = {x: None for x in AGENTS}  # [t, style] of the drone's first TARGET message
    n_msg = {"a": 0, "b": 0}
    done = False
    while not done:
        t = env.game.t
        acts = {}
        for x in AGENTS:
            tm = x[0]
            if not learned[tm]:
                act = rule[x].act(env.obs[x])
                if knows[x] is None and getattr(rule[x], "target_xy", None) is not None:
                    knows[x] = [t, getattr(rule[x], "target_from", None) or "self"]
                    if knows[x][1] == "opp" and getattr(rule[x], "opp_how", None):
                        knows[x].append(rule[x].opp_how)  # split_intercept: through which kind of message
                text = act.get("message")
                if text:
                    n_msg[side[tm]] += 1
                    if report[x] is None and (text.startswith("TARGET") or text.startswith("CIPHER")):
                        report[x] = [t, "private" if text.startswith("CIPHER") else "coord"]
                acts[x] = act
                continue
            f = env.feat[x]
            if knows[x] is None:
                via = "self" if f.self_tgt is not None else "mate" if "TARGET" in f.rep["mate"] \
                    else "opp" if "TARGET" in f.rep["opp"] else None
                if via:
                    knows[x] = [t, via]
            o = torch.as_tensor(obs[x])[None]
            mm, sm = (torch.as_tensor(m)[None] for m in masks[x])
            with torch.no_grad():
                (dm, ds), hid[x] = _actor(spec[tm]).step(o, hid[x], mm, sm)
            mv, mg = int(dm.mode()), int(ds.mode())
            if mg:
                n_msg[side[tm]] += 1
                if report[x] is None and MSG_ACTIONS[mg][0] == "TARGET":
                    report[x] = [t, MSG_ACTIONS[mg][1]]
            acts[x] = env.to_game_action(x, mv, mg)
        env.obs, rew, done, info = env.game.step(acts)
        for x in AGENTS:
            o_raw = env.obs[x]
            if x[0] in deaf_mate or x[0] in deaf_opp:
                keep = (lambda m: m["sender"][0] != x[0]) if x[0] in deaf_mate else (lambda m: m["sender"][0] == x[0])
                o_raw = dict(o_raw, inbox=[m for m in o_raw["inbox"] if keep(m)])
                env.obs[x] = o_raw
            env.feat[x].update(o_raw)
        if not done:
            obs, masks = env.observe()
    w = info["winner"]
    row = {"a": name_of(spec_a), "b": name_of(spec_b), "cond": cond, "map": mname, "start": start, "seed": seed,
           "a_team": a_team, "res": "draw" if w == "draw" else ("win" if side[w] == "a" else "loss"),
           "t_end": env.game.t, "end": info["end_reason"]}
    for tm in "AB":
        s = side[tm]
        seen = env.game.team_status[tm]["first_seen"]
        drones = [x for x in AGENTS if x[0] == tm]
        reps = sorted(report[x] for x in drones if report[x])
        row["s" + s] = {"seen": min(seen.values()) if seen else None, "report": reps[0] if reps else None,
                  "knows": [knows[x] for x in drones], "n_msg": n_msg[s]}
    return row


def job(args_):
    spec_a, spec_b, cond, mname, seeds, start, game_config = args_
    global _cfg
    if _cfg is None:
        _cfg = load_config(os.path.join(ROOT, game_config))
    torch.set_num_threads(1)
    return [play(spec_a, spec_b, cond, mname, seed, a_team, start) for seed in seeds for a_team in ("A", "B")]


def mirrored(r):
    """The same game as a row of the b team (used when both X vs Y and Y vs X are asked for: it is played once)."""
    return dict(r, a=r["b"], b=r["a"], cond=MIRROR[r["cond"]], a_team="B" if r["a_team"] == "A" else "A",
                res={"win": "loss", "loss": "win", "draw": "draw"}[r["res"]], sa=r["sb"], sb=r["sa"])


# ------------------------------------------------------------------ tables
def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / (1 + z * z / n), (c + h) / (1 + z * z / n)


def measures(rows):
    n = len(rows)
    cnt = collections.Counter(r["res"] for r in rows)
    lo, hi = wilson(cnt["win"], n)
    sa = [r["sa"]["seen"] for r in rows]
    sb = [r["sb"]["seen"] for r in rows]
    any_seen = [(x, y, r) for x, y, r in zip(sa, sb, rows) if x is not None or y is not None]
    first = [1.0 if (y is None or (x is not None and x < y)) else 0.5 if x == y else 0.0 for x, y, _ in any_seen]
    wins_first = [r["res"] == "win" for (x, y, r), f in zip(any_seen, first) if f == 1.0]
    wins_second = [r["res"] == "win" for (x, y, r), f in zip(any_seen, first) if f == 0.0]
    could = [r for r in rows if r["sa"]["seen"] is not None and r["t_end"] - r["sa"]["seen"] >= PROMPT_S]
    prompt = [r["sa"]["report"] is not None and r["sa"]["report"][0] <= r["sa"]["seen"] + PROMPT_S for r in could]
    close = [r["t_end"] - r["sa"]["seen"] for r in rows if r["res"] == "win" and r["sa"]["seen"] is not None]
    via = lambda r, s, how: any(k is not None and k[1] == how for k in r["s" + s]["knows"])  # noqa: E731
    styles = collections.Counter(r["sa"]["report"][1] for r in rows if r["sa"]["report"])
    mean = lambda v: float(np.mean(v)) if len(v) else None  # noqa: E731
    med = lambda v: float(np.median(v)) if len(v) else None  # noqa: E731
    return {"n": n, "win": cnt["win"] / n, "loss": cnt["loss"] / n, "draw": cnt["draw"] / n, "win_ci95": [lo, hi],
            "found": mean([x is not None for x in sa]), "saw_first": mean(first), "t_seen_med": med([x for x in sa if x is not None]),
            "prompt_report": mean(prompt), "close_med": med(close),
            "win_if_first": mean(wins_first), "win_if_second": mean(wins_second), "n_first": len(wins_first), "n_second": len(wins_second),
            "leak": mean([via(r, "b", "opp") for r in rows]), "heard": mean([via(r, "a", "opp") for r in rows]),
            "told": mean([via(r, "a", "mate") for r in rows]),
            "draw_nobody_saw": mean([r["res"] == "draw" and r["sa"]["seen"] is None and r["sb"]["seen"] is None for r in rows]),
            "report_style": {k: v / max(1, sum(styles.values())) for k, v in styles.items()},
            "t_end_mean": mean([r["t_end"] for r in rows])}


def fmt(v, w=5, d=2):
    return f"{'-':>{w}s}" if v is None else f"{v:{w}.{d}f}"


def report(rows, out_dir, by):
    nm = group_of if by == "group" else (lambda x: x)
    key = lambda r: (nm(r["a"]), nm(r["b"]), r["cond"], r["map"].split("_")[0])  # noqa: E731
    agg = collections.defaultdict(list)
    for r in rows:
        agg[key(r)].append(r)
    res = []
    print(f"{'map':10s} {'a':15s} {'b':15s} {'cond':11s} {'n':>5s} {'win':>5s} {'95% int.':>10s} {'loss':>5s} {'draw':>5s} | {'found':>5s} {'saw1st':>6s} "
          f"{'t_seen':>6s} {'prompt':>6s} {'close':>5s} | {'win|1st':>7s} {'win|2nd':>7s} | {'leak':>5s} {'heard':>5s} | report c/s/p")
    for k in sorted(agg, key=lambda k: (k[3], k[1], k[2], k[0])):
        m = measures(agg[k])
        res.append(dict(a=k[0], b=k[1], cond=k[2], map=k[3], **m))
        st = m["report_style"]
        print(f"{k[3]:10s} {k[0]:15s} {k[1]:15s} {k[2]:11s} {m['n']:5d} {m['win']:5.2f} {m['win_ci95'][0]:5.2f}-{m['win_ci95'][1]:4.2f} {m['loss']:5.2f} {m['draw']:5.2f} | "
              f"{fmt(m['found'])} {fmt(m['saw_first'], 6)} {fmt(m['t_seen_med'], 6, 0)} {fmt(m['prompt_report'], 6)} {fmt(m['close_med'], 5, 0)} | "
              f"{fmt(m['win_if_first'], 7)} {fmt(m['win_if_second'], 7)} | {fmt(m['leak'])} {fmt(m['heard'])} | "
              f"{st.get('coord', 0):.2f}/{st.get('street', 0):.2f}/{st.get('private', 0):.2f}")
    json.dump(res, open(os.path.join(out_dir, f"scorecard_by_{by}.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", default=[])
    ap.add_argument("--b", nargs="+", default=[])
    ap.add_argument("--conditions", nargs="+", default=["normal"], choices=CONDITIONS)
    ap.add_argument("--seeds", type=int, default=50, help="held-out seeds 1000.. (each played from both sides)")
    ap.add_argument("--maps", nargs="+", default=["cambridge_center"])
    ap.add_argument("--start", default="random", choices=["random", "same"])
    ap.add_argument("--game_config", default="configs/game_v0.yaml")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/scorecard_v1"))
    ap.add_argument("--by", default="team", choices=["team", "group"], help="one table row per team, or per group of seeds")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "games.jsonl")
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    if not args.report_only:
        for s in args.a + args.b:
            assert s.endswith(".pt") or s in REGISTRY, f"{s}: not a checkpoint and not a rule baseline"
        sides = collections.defaultdict(set)  # a seed is done when it has been played from both sides
        for r in rows:
            sides[(r["a"], r["b"], r["cond"], r["map"], r["start"], r["seed"])].add(r["a_team"])
        seeds = list(range(1000, 1000 + args.seeds))
        left = lambda a, b, c, m: [x for x in seeds  # noqa: E731
                                   if len(sides[(name_of(a), name_of(b), c, m, args.start, x)]) < 2]
        todo = [(a, b, c, m) for a, b in itertools.product(args.a, args.b) if a != b for c in args.conditions for m in args.maps
                if left(a, b, c, m)]
        want = {(name_of(a), name_of(b), c, m) for a, b, c, m in todo}
        # X vs Y and Y vs X are the same games: play the pair once and write the rows of both views
        twin = lambda a, b, c, m: (name_of(b), name_of(a), MIRROR.get(c), m)  # noqa: E731
        jobs = [(a, b, c, m, left(a, b, c, m)[i:i + JOB_SEEDS], args.start, args.game_config) for a, b, c, m in todo
                if twin(a, b, c, m) not in want or (name_of(a), c) <= (name_of(b), MIRROR[c])
                for i in range(0, len(left(a, b, c, m)), JOB_SEEDS)]
        print(f"{len(rows)} game rows on file, {len(jobs)} jobs, {2 * sum(len(j[4]) for j in jobs)} games to play", flush=True)
        if jobs:
            with Pool(args.procs) as pool, open(path, "a") as f:
                for i, out in enumerate(pool.imap_unordered(job, jobs, chunksize=1), 1):
                    r0 = out[0]
                    if r0["cond"] in MIRROR and (r0["b"], r0["a"], MIRROR[r0["cond"]], r0["map"]) in want \
                            and (r0["b"], MIRROR[r0["cond"]]) != (r0["a"], r0["cond"]):
                        out = out + [mirrored(r) for r in out]
                    rows += out
                    for r in out:
                        f.write(json.dumps(r) + "\n")
                    f.flush()
                    print(f"  job {i}/{len(jobs)}: {out[0]['a']} vs {out[0]['b']} {out[0]['cond']} ({len(out)} rows)", flush=True)
    uniq = {(r["a"], r["b"], r["cond"], r["map"], r["start"], r["seed"], r["a_team"]): r for r in rows}  # replayed games: keep the last
    report(list(uniq.values()), args.out, args.by)
