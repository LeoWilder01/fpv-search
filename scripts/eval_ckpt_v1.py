"""Re-evaluate v1 checkpoints vs a baseline on the held-out seeds, greedy and/or sampled actions (analysis only).

  python scripts/eval_ckpt_v1.py --ckpts runs/mappo_v1hg_s1/ckpt_0250.pt ... --opponent split --sample_reps 3
"""
import numpy as np  # noqa: I001  (numpy before torch)
import argparse, json, os, sys
from multiprocessing import Pool
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from uavgame.agents.base import public_rules  # noqa: E402
from uavgame.agents.baselines import REGISTRY  # noqa: E402
from uavgame.game import AGENTS, load_config  # noqa: E402
from uavgame.mapdata import CityMap  # noqa: E402
from uavgame.policy import load_actor  # noqa: E402
from uavgame.rl_env_v1 import N_MOVE, N_MSG, OBS_DIM, MAEnv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpts", nargs="+", required=True)
ap.add_argument("--opponent", default="split")
ap.add_argument("--seeds", type=int, default=50)
ap.add_argument("--sample_reps", type=int, default=3)
ap.add_argument("--procs", type=int, default=8)
args = ap.parse_args()
cfg = load_config(os.path.join(ROOT, "configs/game_v0.yaml"))


def job(spec):
    ckpt, mode, rep = spec
    torch.set_num_threads(1)
    actor = load_actor(ckpt, OBS_DIM, N_MOVE, N_MSG)
    cmap = CityMap("cambridge_center")
    torch.manual_seed(rep)
    res, t_end = {"win": 0, "loss": 0, "draw": 0}, []
    for seed in range(1000, 1000 + args.seeds):
        for lt in ("A", "B"):
            env = MAEnv(cfg, cmap, **actor.env_kw)
            obs, masks = env.reset(seed, "random")
            base = {a: REGISTRY[args.opponent]() for a in AGENTS if a[0] != lt}
            for a, p in base.items():
                p.reset(a, cmap, public_rules(cfg), np.random.default_rng([seed, AGENTS.index(a)]))
            hid = {a: actor.init_hidden(1) for a in AGENTS if a[0] == lt}
            done = False
            while not done:
                ga = {}
                for a in AGENTS:
                    if a[0] != lt:
                        ga[a] = base[a].act(env.obs[a]); continue
                    o = torch.as_tensor(obs[a])[None]
                    mm, sm = (torch.as_tensor(x)[None] for x in masks[a])
                    with torch.no_grad():
                        (dm, ds), hid[a] = actor.step(o, hid[a], mm, sm)
                    mv, mg = (dm.mode(), ds.mode()) if mode == "greedy" else (dm.sample(), ds.sample())
                    ga[a] = env.to_game_action(a, int(mv), int(mg))
                env.obs, rew, done, info = env.game.step(ga)
                for a in AGENTS:
                    env.feat[a].update(env.obs[a])
                if not done:
                    obs, masks = env.observe()
            w = info["winner"]
            res["draw" if w == "draw" else ("win" if w == lt else "loss")] += 1
            t_end.append(env.game.t)
    return ckpt, mode, rep, res, float(np.mean(t_end))


specs = [(c, "greedy", 0) for c in args.ckpts] + [(c, "sample", r) for c in args.ckpts for r in range(args.sample_reps)]
with Pool(args.procs) as pool:
    out = pool.map(job, specs)
agg = {}
for c, m, r, res, te in out:
    a = agg.setdefault((c, m), {"win": 0, "loss": 0, "draw": 0, "n": 0})
    for k in res:
        a[k] += res[k]
    a["n"] += sum(res.values())
for (c, m), a in agg.items():
    print(f"{c:42s} {m:6s} n={a['n']:3d}  win {a['win']/a['n']:.2f}  loss {a['loss']/a['n']:.2f}  draw {a['draw']/a['n']:.2f}")
print(json.dumps({f"{c}|{m}": a for (c, m), a in agg.items()}))
