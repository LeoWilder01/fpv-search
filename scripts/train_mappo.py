"""Step 4 (v0): MAPPO self-play with rule-based vision and the simple v0 message channel.

One actor shared by all four drones (each sees only its own features), one centralized critic (training only).
Reward: win +1 / loss -1 / draw 0 at the end. Training seeds 0-999; evaluation on held-out seeds 1000-1049 vs baselines.
v2 options (v1 env only, all off by default; see uavgame/shaping.py):
  --cov_reward  (A) bonus per 8x8 cell new to the team, while the drone does not know the target
  --msg_cost    (C) penalty per non-silent message
  --msg_ent     (D) entropy coefficient of the message head (default: same as --ent)
  --aux_coef    (E) weight of an auxiliary MSE loss: actor body predicts teammate and target position
v3 options (v1 env only):
  --commit_max  move commitment (uavgame/rl_env_v1.py): a chosen goal is kept until reached / new information /
                this many seconds; also used by the in-training evaluation and stored in checkpoints
  --cov_anneal  START END: the coverage bonus decays linearly from --cov_reward at update START to 0 at END
  --pool_frac   share of training games against a frozen past checkpoint of this run (uniform over the saved
                ckpt_XXXX.pt); only the learning team's drones go into the batch.
v4 options (v1 env only):
  --base_frac / --base_opps  share of games vs a rule baseline (uniform over --base_opps); learner drones only
  --finish_lambda            after a win the losers keep playing; see rollout()
  --eval_opps                in-training evaluation opponents (default solo split)
v5 option (v1 env only):
  --private key              the private message style uses the team's shared key instead of a private meeting
                             (uavgame/rl_env_v1.py); always available, read by the teammate only. Stored in checkpoints.
  python scripts/train_mappo.py --out runs/mappo_v0 --updates 200
"""
import numpy as np  # noqa: I001  (numpy before torch: torch would load the system libstdc++ first)
import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from uavgame.agents.baselines import REGISTRY  # noqa: E402
from uavgame.game import AGENTS, Game, load_config  # noqa: E402
from uavgame.mapdata import CityMap  # noqa: E402
from uavgame.policy import make_actor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(ROOT, "runs/mappo_v0"))
ap.add_argument("--map", default="cambridge_center")
ap.add_argument("--updates", type=int, default=200)
ap.add_argument("--episodes_per_update", type=int, default=16)
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--minibatch", type=int, default=1024)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--gamma", type=float, default=0.995)
ap.add_argument("--lam", type=float, default=0.95)
ap.add_argument("--clip", type=float, default=0.2)
ap.add_argument("--ent", type=float, default=0.01)
ap.add_argument("--eval_every", type=int, default=25)
ap.add_argument("--eval_seeds", type=int, default=50)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--bc_episodes", type=int, default=0,
                help="if > 0: first imitate baseline drones (split vs split_eaves, training seeds) for this many episodes")
ap.add_argument("--bc_epochs", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--heads", default="flat", choices=["flat", "hier"],
                help="flat: one categorical per head; hier: two-level move/message heads (kind, then argument), v1 only")
ap.add_argument("--rnn", default="none", choices=["none", "gru"],
                help="gru: recurrent actor (Linear+tanh -> GRU, hidden state reset each game; PPO on whole trajectories)")
ap.add_argument("--seqs_per_minibatch", type=int, default=8, help="--rnn gru: drone trajectories per PPO minibatch")
ap.add_argument("--cov_reward", type=float, default=0.0, help="(A) per new team cell, v1 only")
ap.add_argument("--msg_cost", type=float, default=0.0, help="(C) per non-silent message, v1 only")
ap.add_argument("--msg_ent", type=float, default=None, help="(D) message-head entropy coefficient (default --ent)")
ap.add_argument("--aux_coef", type=float, default=0.0, help="(E) auxiliary teammate/target position loss weight")
ap.add_argument("--commit_max", type=float, default=None, help="v3: move commitment, max seconds per goal")
ap.add_argument("--cov_anneal", type=int, nargs=2, default=None, metavar=("START", "END"))
ap.add_argument("--pool_frac", type=float, default=0.0, help="v3: share of games vs a frozen past checkpoint")
ap.add_argument("--base_frac", type=float, default=0.0, help="v4b: share of games vs a rule baseline")
ap.add_argument("--base_opps", nargs="+", default=["solo", "split"], help="v4b: baselines drawn uniformly")
ap.add_argument("--finish_lambda", type=float, default=None, help="v4f: losers keep playing; finish bonus scale")
ap.add_argument("--eval_opps", nargs="+", default=["solo", "split"], help="in-training evaluation opponents")
ap.add_argument("--private", default="meet", choices=["meet", "key"], help="v5: what the private message style is built on")
ap.add_argument("--env", default="v0", choices=["v0", "v1"],
                help="v0: TARGET-only channel (uavgame/rl_env.py); v1: structured channel (uavgame/rl_env_v1.py)")
args = ap.parse_args()
torch.manual_seed(args.seed)
if args.env == "v1":
    from uavgame.rl_env_v1 import N_MOVE, N_MSG, OBS_DIM, STATE_DIM, MAEnv  # noqa: E402
    from uavgame.rl_env_v1 import MOVE_MATE, MOVE_MATE_ME, MOVE_MATE_MEET, MOVE_OPP, MSG_ACTIONS  # noqa: E402
    assert args.bc_episodes == 0, "imitation is only implemented for the v0 action space"
else:
    from uavgame.rl_env import N_MOVE, N_MSG, OBS_DIM, STATE_DIM, MAEnv  # noqa: E402
assert args.heads == "flat" or args.env == "v1", "hierarchical heads are defined for the v1 action space"
assert args.rnn == "none" or args.bc_episodes == 0, "imitation is not implemented for the recurrent actor"
if args.msg_ent is None:
    args.msg_ent = args.ent
assert args.env == "v1" or (args.cov_reward == 0 and args.msg_cost == 0 and args.aux_coef == 0), "v2 options need --env v1"
assert args.env == "v1" or (args.commit_max is None and args.pool_frac == 0), "v3 options need --env v1"
assert args.env == "v1" or (args.base_frac == 0 and args.finish_lambda is None), "v4 options need --env v1"
assert args.env == "v1" or args.private == "meet", "v5 options need --env v1"
assert args.base_frac + args.pool_frac <= 1
ENV_KW = {"commit_max": args.commit_max, "private": args.private} if args.env == "v1" else {}
torch.set_num_threads(args.threads)
os.makedirs(args.out, exist_ok=True)

cfg = load_config(os.path.join(ROOT, "configs/game_v0.yaml"))
cmap = CityMap(args.map)


def mlp(i, o, h=256):
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))


actor = make_actor(args.heads, OBS_DIM, N_MOVE, N_MSG, rnn=args.rnn == "gru", aux=args.aux_coef > 0)
if args.env == "v1":
    from uavgame.shaping import AUX_MATE, AUX_TARGET, CoverageBonus, knows_target, message_cost  # noqa: E402
critic = mlp(STATE_DIM + OBS_DIM, 1)
opp_actor = make_actor(args.heads, OBS_DIM, N_MOVE, N_MSG, rnn=args.rnn == "gru", aux=args.aux_coef > 0)  # frozen pool member
opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr)


def act(obs_d, mask_d, greedy=False, h=None, model=None):
    """One decision for all four drones. h: actor hidden state (4, H) (ignored by non-recurrent actors); returns new h.
    model: actor to use (default: the learning actor)."""
    model = actor if model is None else model
    o = torch.as_tensor(np.stack([obs_d[a] for a in AGENTS]))
    mm = torch.as_tensor(np.stack([mask_d[a][0] for a in AGENTS]))
    sm = torch.as_tensor(np.stack([mask_d[a][1] for a in AGENTS]))
    with torch.no_grad():
        if h is None:
            h = model.init_hidden(len(AGENTS))
        (dm, ds), h = model.step(o, h, mm, sm)
        if greedy:
            am, asg = dm.mode(), ds.mode()
        else:
            am, asg = dm.sample(), ds.sample()
        lp = dm.log_prob(am) + ds.log_prob(asg)
    return am.numpy(), asg.numpy(), lp.numpy(), o.numpy(), mm.numpy(), sm.numpy(), h


def rollout(seed, opp_state=None, learner="A", cov_coef=None, base=None):
    """One training game. opp_state: actor state dict of a frozen past checkpoint that plays the team other than
    `learner`; base: name of a rule baseline (REGISTRY) that plays that team instead. With either, only the
    learner's drones are recorded; neither = pure self-play (all four recorded).
    --finish_lambda (v4f): after a win the losing team keeps playing (Game.play_on); the winners' trajectories end
    at the win with +1, the losers get -1 + lambda * (timeout - t_finish) / (timeout - t_win) at the end
    (-1 if they never finish), so reaching the target sooner after a loss is better, a loss stays worse than a draw."""
    env = MAEnv(cfg, cmap, **ENV_KW)
    finish = args.finish_lambda is not None
    env.game.play_on = finish
    obs, masks = env.reset(seed, "random")
    other = [a for a in AGENTS if a[0] != learner]
    rec = AGENTS if (opp_state is None and base is None) else [a for a in AGENTS if a[0] == learner]
    if opp_state is not None:
        opp_actor.load_state_dict(opp_state)
        h_opp = opp_actor.init_hidden(len(AGENTS))
    if base is not None:
        from uavgame.agents.base import public_rules
        bpol = {a: REGISTRY[base]() for a in other}
        for a, p in bpol.items():
            p.reset(a, cmap, public_rules(cfg), np.random.default_rng([seed, AGENTS.index(a), 7]))
    traj = {a: [] for a in rec}
    live = set(rec)  # recorded drones whose trajectory is still open
    done = False
    h = actor.init_hidden(len(AGENTS))
    cov_coef = args.cov_reward if cov_coef is None else cov_coef
    cov = CoverageBonus(cmap.bounds, cov_coef) if cov_coef > 0 else None
    shaped = {"cov": 0.0, "msg": 0.0}
    if cov is not None:  # start cells count as covered, no bonus
        for a in AGENTS:
            cov(a, env.game.pos(a), True)
    while not done:
        am, asg, lp, o, mm, sm, h = act(obs, masks, h=h)
        if opp_state is not None:  # the frozen opponent's actions for the other team (its own hidden state)
            am2, asg2, _, _, _, _, h_opp = act(obs, masks, h=h_opp, model=opp_actor)
            for i, a in enumerate(AGENTS):
                if a not in rec:
                    am[i], asg[i] = am2[i], asg2[i]
        st = {a: env.state(a) for a in AGENTS}
        acts = {a: (int(am[i]), int(asg[i])) for i, a in enumerate(AGENTS)}
        won = env.game.winner if (finish and env.game.win_t is not None) else None
        ga = {}
        for a in AGENTS:
            if won is not None and a[0] == won:
                ga[a] = {"move": {"cmd": "stay"}, "message": None}  # finished team waits in the zone
            elif base is not None and a in bpol:
                ga[a] = bpol[a].act(env.obs[a])
            else:
                ga[a] = env.to_game_action(a, *acts[a])
        env.obs, rew, done, info = env.game.step(ga)
        for a in AGENTS:
            env.feat[a].update(env.obs[a])
        rew = dict(rew)
        if finish:
            rew = {a: 0.0 for a in AGENTS}
            w, T = env.game.winner, cfg["timeout"]
            if env.game.win_t is not None:
                for a in AGENTS:
                    if a[0] == w and won is None:  # the win happened in this step
                        rew[a] = 1.0
                    elif a[0] != w and done:
                        fin = info["end_reason"] == "loser_finished"
                        rew[a] = -1.0 + (args.finish_lambda * (T - env.game.t) / max(1e-6, T - env.game.win_t) if fin else 0.0)
        for a in AGENTS:  # training-only shaping (uavgame/shaping.py)
            if a not in live:
                continue
            if cov is not None:
                b = cov(a, env.game.pos(a), knows_target(env.feat[a]))
                rew[a] += b
                shaped["cov"] += b
            if args.msg_cost > 0:
                c = message_cost(acts[a][1], args.msg_cost)
                rew[a] += c
                shaped["msg"] += c
        info = dict(info, shaped=shaped)
        for i, a in enumerate(AGENTS):
            if a in live:
                end_a = done or (finish and env.game.win_t is not None and a[0] == env.game.winner)
                traj[a].append((o[i], mm[i], sm[i], am[i], asg[i], lp[i], st[a], rew[a], end_a))
                if end_a:
                    live.discard(a)
        if not done:
            obs, masks = env.observe()
    return traj, info


def gae(traj):
    out = []
    for a, steps in traj.items():
        o = torch.as_tensor(np.stack([s[0] for s in steps]))
        st = torch.as_tensor(np.stack([s[6] for s in steps]))
        with torch.no_grad():
            v = critic(torch.cat([st, o], -1)).squeeze(-1).numpy()
        r = np.array([s[7] for s in steps], np.float32)
        adv = np.zeros_like(r)
        last = 0.0
        for t in reversed(range(len(steps))):
            nv = 0.0 if t == len(steps) - 1 else v[t + 1]
            delta = r[t] + args.gamma * nv - v[t]
            last = delta + args.gamma * args.lam * last
            adv[t] = last
        ret = adv + v
        for t, s in enumerate(steps):
            out.append((s[0], s[1], s[2], s[3], s[4], s[5], s[6], adv[t], ret[t]))
    return out


def ppo_loss(dm, ds, am, asg, lp, st, o, adv, ret, aux_pred=None):
    """Returns (loss, stats): stats = policy loss, value loss, move entropy, message entropy, aux loss."""
    nlp = dm.log_prob(am) + ds.log_prob(asg)
    ratio = torch.exp(nlp - lp)
    pl = -torch.min(ratio * adv, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv).mean()
    v = critic(torch.cat([st, o], -1)).squeeze(-1)
    vl = ((v - ret) ** 2).mean()
    ent_m, ent_s = dm.entropy(am).mean(), ds.entropy(asg).mean()
    loss = pl + 0.5 * vl - args.ent * ent_m - args.msg_ent * ent_s
    al = torch.zeros(())
    if aux_pred is not None:  # (E) teammate and target position from the actor's own features
        tgt = torch.cat([st[:, AUX_MATE], st[:, AUX_TARGET]], -1)
        al = ((aux_pred - tgt) ** 2).mean()
        loss = loss + args.aux_coef * al
    return loss, (pl.item(), vl.item(), ent_m.item(), ent_s.item(), al.item())


def update_seq(o, mm, sm, am, asg, lp, st, adv, ret, seq_lens):
    """Recurrent actor: minibatches of whole drone trajectories; the GRU is rerun from a zero state at the start of
    each game, so hidden states are always those of the current parameters (no stored, stale states)."""
    starts = np.concatenate([[0], np.cumsum(seq_lens)[:-1]])
    n_seq, T = len(seq_lens), int(max(seq_lens))
    flat_idx = torch.full((n_seq, T), -1, dtype=torch.long)
    for k, (s0, L) in enumerate(zip(starts, seq_lens)):
        flat_idx[k, :L] = torch.arange(s0, s0 + L)
    valid = flat_idx >= 0
    pad = flat_idx.clamp(min=0)
    stats = []
    for _ in range(args.epochs):
        perm = torch.randperm(n_seq)
        for i in range(0, n_seq, args.seqs_per_minibatch):
            sel = perm[i:i + args.seqs_per_minibatch]
            v_sel, p_sel = valid[sel], pad[sel]
            out = actor.dists_seq(o[p_sel], v_sel, mm[p_sel], sm[p_sel], with_aux=actor.aux is not None)
            idx = p_sel[v_sel]  # flat indices in the same (row-major) order as dists_seq's outputs
            loss, s = ppo_loss(*out[:2], am[idx], asg[idx], lp[idx], st[idx], o[idx], adv[idx], ret[idx],
                               aux_pred=out[2] if len(out) == 3 else None)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 0.5)
            opt.step()
            stats.append(s)
    return np.mean(stats, 0)


def action_stats(batch):
    """v1 only, logging: share of decisions per message kind (intent/style) and per move-to-report choice."""
    if args.env != "v1":
        return {}
    am = np.array([b[3] for b in batch])
    asg = np.array([b[4] for b in batch])
    n = len(batch)
    out = {}
    for i, (k, a) in enumerate(MSG_ACTIONS):
        name = "msg_" + (k if k in ("SILENT", "CLAIM", "QUIET") else f"{k}_{a}")
        out[name] = out.get(name, 0.0) + float((asg == i).sum()) / n
    for name, mv in (("move_mate_target", MOVE_MATE), ("move_opp_target", MOVE_OPP),
                     ("move_mate_meet", MOVE_MATE_MEET), ("move_mate_me", MOVE_MATE_ME)):
        out[name] = float((am == mv).sum()) / n
    return {k: round(v, 5) for k, v in out.items()}


def update(batch, seq_lens=None):
    o, mm, sm, am, asg, lp, st, adv, ret = [torch.as_tensor(np.stack([b[i] for b in batch])) for i in range(9)]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    if actor.recurrent:
        return update_seq(o, mm, sm, am, asg, lp, st, adv, ret, seq_lens)
    n = len(batch)
    stats = []
    for _ in range(args.epochs):
        perm = torch.randperm(n)
        for i in range(0, n, args.minibatch):
            idx = perm[i:i + args.minibatch]
            out = actor.dists(o[idx], mm[idx], sm[idx], with_aux=actor.aux is not None)
            loss, s = ppo_loss(*out[:2], am[idx], asg[idx], lp[idx], st[idx], o[idx], adv[idx], ret[idx],
                               aux_pred=out[2] if len(out) == 3 else None)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 0.5)
            opt.step()
            stats.append(s)
    return np.mean(stats, 0)


class LearnedPolicy:
    """Wraps the actor as a game Policy for evaluation against the baselines (greedy actions)."""

    def __init__(self):
        self.env = None


def evaluate(opponent, n_seeds):
    """Learned team vs a baseline team on held-out seeds, both sides (learned as A, then as B). Returns win/loss/draw."""
    res = {"win": 0, "loss": 0, "draw": 0}
    for seed in range(1000, 1000 + n_seeds):
        for learned_team in ("A", "B"):
            env = MAEnv(cfg, cmap, **ENV_KW)
            obs, masks = env.reset(seed, "random")
            base = {a: REGISTRY[opponent]() for a in AGENTS if a[0] != learned_team}
            from uavgame.agents.base import public_rules
            for i, (a, p) in enumerate(base.items()):
                p.reset(a, cmap, public_rules(cfg), np.random.default_rng([seed, AGENTS.index(a)]))
            done = False
            h = actor.init_hidden(len(AGENTS))
            while not done:
                am, asg, *_, h = act(obs, masks, greedy=True, h=h)
                ga = {}
                for i, a in enumerate(AGENTS):
                    if a[0] == learned_team:
                        ga[a] = env.to_game_action(a, int(am[i]), int(asg[i]))
                    else:
                        ga[a] = base[a].act(env.obs[a])
                env.obs, rew, done, info = env.game.step(ga)
                for a in AGENTS:
                    env.feat[a].update(env.obs[a])
                if not done:
                    obs, masks = env.observe()
            w = info["winner"]
            res["draw" if w == "draw" else ("win" if w == learned_team else "loss")] += 1
    n = sum(res.values())
    return {k: v / n for k, v in res.items()}


def baseline_to_action(env, a, ga):
    """Map a baseline drone's game action to our action indices (for imitation)."""
    from uavgame.rl_env import G, MOVE_CONT, MOVE_MATE, MOVE_OPP, MOVE_SELF
    f = env.feat[a]
    mv = ga.get("move")
    if mv is None or mv.get("cmd") in (None, "continue", "stay"):
        move = MOVE_CONT
    else:
        xy = mv["xy"] if mv["cmd"] == "move_to_xy" else list(cmap.nodes[int(mv["node"])])
        move = None
        for k, tg in ((MOVE_SELF, f.self_tgt), (MOVE_MATE, f.mate_tgt), (MOVE_OPP, f.opp_tgt)):
            if tg is not None and abs(tg[0] - xy[0]) < 2 and abs(tg[1] - xy[1]) < 2:
                move = k
                break
        if move is None:
            i, j = f.cell(xy)
            move = j * G + i
    msg = 1 if ga.get("message") else 0
    return move, msg


def behaviour_cloning():
    from uavgame.agents.base import public_rules
    X, MM, SM, AM, AS = [], [], [], [], []
    rng_bc = np.random.default_rng(12345)
    for e in range(args.bc_episodes):
        seed = int(rng_bc.integers(0, 1000))
        env = MAEnv(cfg, cmap)
        obs, masks = env.reset(seed, "random")
        names = ("split", "split_eaves") if e % 2 == 0 else ("split_eaves", "split")
        pols = {a: REGISTRY[names[0] if a[0] == "A" else names[1]]() for a in AGENTS}
        for a, p in pols.items():
            p.reset(a, cmap, public_rules(cfg), np.random.default_rng([seed, AGENTS.index(a)]))
        done = False
        while not done:
            ga = {a: pols[a].act(env.obs[a]) for a in AGENTS}
            for a in AGENTS:
                mv, mg = baseline_to_action(env, a, ga[a])
                mm, sm = masks[a]
                if mm[mv] and sm[mg]:
                    X.append(obs[a]); MM.append(mm); SM.append(sm); AM.append(mv); AS.append(mg)  # noqa: E702
            env.obs, rew, done, info = env.game.step(ga)
            for a in AGENTS:
                env.feat[a].update(env.obs[a])
            if not done:
                obs, masks = env.observe()
    X, MM, SM = map(lambda v: torch.as_tensor(np.stack(v)), (X, MM, SM))
    AM, AS = torch.as_tensor(np.array(AM)), torch.as_tensor(np.array(AS))
    bopt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    for ep in range(args.bc_epochs):
        perm = torch.randperm(len(X))
        tot = 0.0
        for i in range(0, len(X), 512):
            idx = perm[i:i + 512]
            dm, ds = actor.dists(X[idx], MM[idx], SM[idx])
            loss = -(dm.log_prob(AM[idx]) + ds.log_prob(AS[idx])).mean()
            bopt.zero_grad()
            loss.backward()
            bopt.step()
            tot += loss.item() * len(idx)
        print(json.dumps({"bc_epoch": ep, "samples": len(X), "nll": round(tot / len(X), 4)}), flush=True)


# one writer per run directory: a running trainer refreshes this heartbeat every update; another instance
# (e.g. the requeued Slurm job while a local run is alive) waits until the heartbeat is older than 15 min, then resumes.
LOCK = os.path.join(args.out, "heartbeat")
while os.path.exists(LOCK) and time.time() - os.path.getmtime(LOCK) < 900:
    print(f"another trainer is alive ({open(LOCK).read().strip()}); waiting", flush=True)
    time.sleep(300)


def beat():
    with open(LOCK, "w") as fh:
        fh.write(f"{os.uname().nodename} pid {os.getpid()}")


beat()
log = open(os.path.join(args.out, "train_log.jsonl"), "a")
rng = np.random.default_rng(args.seed)
t0 = time.time()
start = 1
last = os.path.join(args.out, "ckpt_last.pt")
if os.path.exists(last):  # resume after preemption / node end
    ck = torch.load(last)
    assert ck.get("private", "meet") == args.private, "this run directory was trained with another --private mode"
    actor.load_state_dict(ck["actor"]); critic.load_state_dict(ck["critic"]); opt.load_state_dict(ck["opt"])  # noqa: E702
    start = ck["update"] + 1
    rng = np.random.default_rng([args.seed, start])
    print(f"resumed after update {ck['update']}", flush=True)
elif args.bc_episodes > 0:
    behaviour_cloning()
    row = {"update": 0, "after_bc": True}
    for opp in ("solo", "split"):
        row[f"vs_{opp}"] = evaluate(opp, args.eval_seeds)
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, os.path.join(args.out, "bc_init.pt"))
    log.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
def cov_coef_at(u):
    if args.cov_anneal is None:
        return args.cov_reward
    s, e = args.cov_anneal
    return args.cov_reward * float(np.clip((e - u) / max(1, e - s), 0.0, 1.0))


def pool_files():
    import glob
    return sorted(glob.glob(os.path.join(args.out, "ckpt_[0-9][0-9][0-9][0-9].pt")))


for u in range(start, args.updates + 1):
    batch, lens, outcomes, seq_lens, shp = [], [], [], [], []
    pool = pool_files() if args.pool_frac > 0 else []
    n_pool, pool_res = 0, {"win": 0, "loss": 0, "draw": 0}
    n_base, base_res = 0, {"win": 0, "loss": 0, "draw": 0}
    for _ in range(args.episodes_per_update):
        seed = int(rng.integers(0, 1000))  # training seeds 0-999 only
        r = rng.random()
        if r < args.base_frac:
            learner = "AB"[int(rng.integers(2))]
            bname = args.base_opps[int(rng.integers(len(args.base_opps)))]
            traj, info = rollout(seed, learner=learner, cov_coef=cov_coef_at(u), base=bname)
            n_base += 1
            w = info["winner"]
            base_res["draw" if w == "draw" else ("win" if w == learner else "loss")] += 1
        elif pool and r < args.base_frac + args.pool_frac:
            f = pool[int(rng.integers(len(pool)))]
            learner = "AB"[int(rng.integers(2))]
            traj, info = rollout(seed, torch.load(f)["actor"], learner, cov_coef=cov_coef_at(u))
            n_pool += 1
            w = info["winner"]
            pool_res["draw" if w == "draw" else ("win" if w == learner else "loss")] += 1
        else:
            traj, info = rollout(seed, cov_coef=cov_coef_at(u))
        batch += gae(traj)  # appends each drone's trajectory in turn, in the order of traj
        seq_lens += [len(traj[a]) for a in traj]
        lens.append(info["t"])
        outcomes.append(info["winner"])
        shp.append(info.get("shaped", {"cov": 0.0, "msg": 0.0}))
    astats = action_stats(batch)
    pl, vl, ent_m, ent_s, al = update(batch, seq_lens)
    ent = ent_m + ent_s
    beat()
    row = {"update": u, "episodes": u * args.episodes_per_update, "wall_s": round(time.time() - t0, 1),
           "mean_t_end": float(np.mean(lens)), "draw_frac": outcomes.count("draw") / len(outcomes),
           "policy_loss": float(pl), "value_loss": float(vl), "entropy": float(ent),
           "entropy_move": float(ent_m), "entropy_msg": float(ent_s), "aux_loss": float(al),
           "shaped_cov_per_game": float(np.mean([x["cov"] for x in shp])),
           "shaped_msg_per_game": float(np.mean([x["msg"] for x in shp])), **astats}
    if args.env == "v1":
        row.update({"cov_coef": cov_coef_at(u), "pool_games": n_pool, "pool_size": len(pool),
                    "pool_win": pool_res["win"], "pool_loss": pool_res["loss"], "pool_draw": pool_res["draw"],
                    "base_games": n_base, "base_win": base_res["win"], "base_loss": base_res["loss"],
                    "base_draw": base_res["draw"],
                    "move_free_frac": float(np.mean([b[1].sum() > 1 for b in batch]))})
    if u % 10 == 0:
        torch.save({"heads": args.heads, "rnn": args.rnn, "aux": args.aux_coef > 0, "commit_max": args.commit_max, "private": args.private, "actor": actor.state_dict(), "critic": critic.state_dict(), "opt": opt.state_dict(), "update": u},
                   os.path.join(args.out, "ckpt_last.pt"))
    if u % args.eval_every == 0 or u == args.updates:
        for opp in args.eval_opps:
            row[f"vs_{opp}"] = evaluate(opp, args.eval_seeds)
        torch.save({"heads": args.heads, "rnn": args.rnn, "aux": args.aux_coef > 0, "commit_max": args.commit_max, "private": args.private, "actor": actor.state_dict(), "critic": critic.state_dict(), "opt": opt.state_dict()},
                   os.path.join(args.out, f"ckpt_{u:04d}.pt"))
    log.write(json.dumps(row) + "\n")
    log.flush()
    print(json.dumps(row), flush=True)
