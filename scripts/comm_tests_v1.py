"""Two cheap tests of the v1 message channel on trained checkpoints (analysis only; nothing is trained).

Conditions (learned team vs a baseline team, greedy, held-out seeds 1000.., both sides):
  normal        : as trained
  speak         : a learned drone that has seen the target is forced to send "TARGET x y" (coord) at its first
                  chance (once, like the split baseline); everything else is the policy's own choice
  speak_listen  : speak + a learned drone that has heard its teammate's TARGET (and not seen the target itself) is
                  forced to fly there (upper bound: what the scripted "tell + go" gives on top of the learned search)
  deaf_mate     : learned drones never receive their teammate's messages (receiver side only; the sender is unchanged)
  deaf_opp      : learned drones never receive the opponents' messages

Move commitment (v3+ checkpoints) is applied as in training. In "normal" games we also run a shadow copy of each learned drone's features fed the inbox WITHOUT teammate messages
(and one without opponent messages) and count how often the greedy move would differ (counterfactual, same states).

  python scripts/comm_tests_v1.py --ckpts runs/mappo_v1_s0/ckpt_3000.pt --opponents solo split
"""
import numpy as np  # noqa: I001  (numpy before torch)
import argparse
import collections
import copy
import json
import os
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
from uavgame.rl_env_v1 import MOVE_CONT, MOVE_MATE, MSG_ACTIONS, N_MOVE, N_MSG, OBS_DIM, MAEnv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpts", nargs="+", required=True)
ap.add_argument("--opponents", nargs="+", default=["solo", "split"])
ap.add_argument("--conditions", nargs="+", default=["normal", "speak", "speak_listen", "deaf_mate", "deaf_opp"])
ap.add_argument("--seeds", type=int, default=50)
ap.add_argument("--procs", type=int, default=16)
ap.add_argument("--out", default=os.path.join(ROOT, "runs/analysis_v1/comm_tests.json"))
args = ap.parse_args()
cfg = load_config(os.path.join(ROOT, "configs/game_v0.yaml"))
I_TGT = MSG_ACTIONS.index(("TARGET", "coord"))


def filt(o, keep):
    o = dict(o)
    o["inbox"] = [m for m in o["inbox"] if keep(m)]
    return o


def greedy(actor, f, o_raw, env, h):
    obs_v = f.vec(o_raw, env.game.t / cfg["timeout"])
    mm, sm = f.masks(o_raw, env.commit_max)  # with the checkpoint's move commitment (v3+), as in training
    with torch.no_grad():
        (dm, ds), h = actor.step(torch.as_tensor(obs_v)[None], h, torch.as_tensor(mm)[None], torch.as_tensor(sm)[None])
    return int(dm.mode()), int(ds.mode()), mm, sm, h


def job(spec):
    ckpt, opponent, cond = spec
    torch.set_num_threads(1)
    actor = load_actor(ckpt, OBS_DIM, N_MOVE, N_MSG)
    cmap = CityMap("cambridge_center")
    res = collections.Counter()
    S = collections.defaultdict(list)
    for seed in range(1000, 1000 + args.seeds):
        for lt in ("A", "B"):
            env = MAEnv(cfg, cmap, **actor.env_kw)
            env.reset(seed, "random")
            mine = [a for a in AGENTS if a[0] == lt]
            base = {a: REGISTRY[opponent]() for a in AGENTS if a[0] != lt}
            for a, p in base.items():
                p.reset(a, cmap, public_rules(cfg), np.random.default_rng([seed, AGENTS.index(a)]))
            # rebuild learned drones' features from the (possibly filtered) first observation
            keep = {"deaf_mate": lambda a: (lambda m: not (m["sender"][0] == a[0] and m["sender"] != a)),
                    "deaf_opp": lambda a: (lambda m: m["sender"][0] == a[0])}.get(cond)
            from uavgame.rl_env_v1 import DroneFeatV1
            for a in mine:
                env.feat[a] = DroneFeatV1(a, cmap, env.streets, env.private[a[0]])
                env.feat[a].update(filt(env.obs[a], keep(a)) if keep else env.obs[a])
            shadow = {}
            if cond == "normal":  # counterfactual copies: no teammate msgs / no opponent msgs
                for a in mine:
                    for tag, kp in (("nomate", lambda m, a=a: not (m["sender"][0] == a[0] and m["sender"] != a)),
                                    ("noopp", lambda m, a=a: m["sender"][0] == a[0])):
                        sf = DroneFeatV1(a, cmap, env.streets, env.private[a[0]])
                        sf.update(filt(env.obs[a], kp))
                        shadow[(a, tag)] = [sf, kp, actor.init_hidden(1)]
            hid = {a: actor.init_hidden(1) for a in mine}
            announced = {a: False for a in mine}
            first_chance = {a: False for a in mine}
            heard_t = {a: None for a in mine}
            arrive = {a: None for a in mine}
            done = False
            while not done:
                ga, t = {}, env.game.t
                for a in AGENTS:
                    if a[0] != lt:
                        ga[a] = base[a].act(env.obs[a])
                        continue
                    f = env.feat[a]
                    o_raw = env.obs[a]
                    mv, mg, mm, sm, hid[a] = greedy(actor, f, o_raw, env, hid[a])
                    if "TARGET" in f.rep["mate"] and heard_t[a] is None and f.self_tgt is None:
                        heard_t[a] = t
                    if heard_t[a] is not None and arrive[a] is None and env.game.in_zone(a):
                        arrive[a] = t - heard_t[a]
                    if heard_t[a] is not None and f.self_tgt is None and mm[MOVE_MATE]:
                        S["after_mate_target_pick_go"].append(mv == MOVE_MATE)
                    if cond in ("speak", "speak_listen") and f.self_tgt is not None and not announced[a] and sm[I_TGT]:
                        mg, announced[a] = I_TGT, True
                    if cond == "speak_listen" and f.self_tgt is None and mm[MOVE_MATE]:
                        mv = MOVE_MATE
                    if f.self_tgt is not None and sm[I_TGT]:
                        S["could_send_target_chose_target"].append(MSG_ACTIONS[mg][0] == "TARGET")
                        if not first_chance[a]:
                            first_chance[a] = True
                            S["first_chance_sent_target"].append(MSG_ACTIONS[mg][0] == "TARGET")
                    for tag in ("nomate", "noopp"):
                        if (a, tag) in shadow:
                            sf, kp, sh = shadow[(a, tag)]
                            smv, _, _, _, sh = greedy(actor, sf, o_raw, env, sh)
                            shadow[(a, tag)][2] = sh
                            S[f"cf_move_differs_{tag}"].append(smv != mv)
                            if f.free_now and mv != MOVE_CONT:  # the real drone starts a commitment: so does its copy
                                sf.event, sf.commit_t = False, t
                    ga[a] = env.to_game_action(a, mv, mg)
                env.obs, rew, done, info = env.game.step(ga)
                for a in AGENTS:
                    if a[0] == lt and keep:
                        env.feat[a].update(filt(env.obs[a], keep(a)))
                    else:
                        env.feat[a].update(env.obs[a])
                for a in mine:  # arrival can end the game, so check after the step
                    if heard_t[a] is not None and arrive[a] is None and env.game.in_zone(a):
                        arrive[a] = env.game.t - heard_t[a]
                for (a, tag), (sf, kp, _) in shadow.items():
                    sf.update(filt(env.obs[a], kp))
                    sf.claim["own"] = env.feat[a].claim["own"]  # own claim is the sender's own state, not heard
            w = info["winner"]
            r = "draw" if w == "draw" else ("win" if w == lt else "loss")
            res[r] += 1
            for a in mine:
                if heard_t[a] is not None:
                    S["mate_heard_arrive_s"].append(arrive[a] if arrive[a] is not None else np.nan)
                    S["mate_heard_never_arrive"].append(arrive[a] is None)
    n = sum(res.values())
    out = {"win": res["win"] / n, "loss": res["loss"] / n, "draw": res["draw"] / n, "n": n}
    for k, v in S.items():
        out[k] = round(float(np.nanmean(v)), 3) if len(v) and not np.all(np.isnan(np.asarray(v, float))) else None
        out[k + "_n"] = len(v)
    return ckpt, opponent, cond, out


specs = [(c, o, k) for c in args.ckpts for o in args.opponents for k in args.conditions]
with Pool(args.procs) as pool:
    rows = pool.map(job, specs)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump([{"ckpt": c, "opponent": o, "cond": k, **r} for c, o, k, r in rows], open(args.out, "w"), indent=1)
for c, o, k, r in rows:
    ex = {f"{x}(n={r[x + '_n']})": r[x] for x in (
        "first_chance_sent_target", "could_send_target_chose_target", "after_mate_target_pick_go",
        "mate_heard_never_arrive", "mate_heard_arrive_s", "cf_move_differs_nomate", "cf_move_differs_noopp")
        if r.get(x) is not None}
    print(f"{c.split('runs/')[-1]:30s} {o:6s} {k:13s} win {r['win']:.2f} loss {r['loss']:.2f} draw {r['draw']:.2f} {ex}")
