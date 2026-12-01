"""Fixed-size observations / actions for MAPPO on top of the Game (step 4, v0).

Each drone is featurized ONLY from its own observations (its private memory is kept here, per drone).
Vision is the game's rule-based vision (40 m + line of sight); images come later.

Actions (per drone, every decision):
  move  : 0..G*G-1 -> go to grid cell centre (snapped to the nearest street)
          G*G+0 -> go to the target position I saw myself
          G*G+1 -> go to the target position my teammate reported
          G*G+2 -> go to the target position an opponent reported
          G*G+3 -> continue current route
  msg   : 0 -> silent, 1 -> broadcast "TARGET x y" of the target I saw myself   (v0 channel; VLM candidates come later)
Invalid choices are masked (e.g. no teammate report yet, message cooldown).
Reward: team win +1, loss -1, draw 0, at the end only.
"""
from __future__ import annotations

import re

import numpy as np

from .agents.base import target_label
from .game import AGENTS, Game

G = 8
N_MOVE = G * G + 4
N_MSG = 2
MOVE_SELF, MOVE_MATE, MOVE_OPP, MOVE_CONT = G * G, G * G + 1, G * G + 2, G * G + 3
TARGET_RE = re.compile(r"TARGET\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")
OBS_DIM = 4 + 3 * 3 + 2 * 4 + G * G
STATE_DIM = 4 * 2 + 2 + 1 + 4 * 1


class DroneFeat:
    """Private per-drone state used for features (built from this drone's own observations only)."""

    def __init__(self, agent, bounds):
        self.agent, self.team = agent, agent[0]
        self.x0, self.y0, self.x1, self.y1 = bounds
        self.visited = np.zeros((G, G), np.float32)
        self.self_tgt = self.mate_tgt = self.opp_tgt = None
        self.mate_seen = self.opp_seen = None  # (t, x, y)
        self.label = None

    def cell(self, xy):
        i = int(np.clip((xy[0] - self.x0) / (self.x1 - self.x0) * G, 0, G - 1))
        j = int(np.clip((xy[1] - self.y0) / (self.y1 - self.y0) * G, 0, G - 1))
        return i, j

    def cell_centre(self, k):
        i, j = k % G, k // G
        return [self.x0 + (i + 0.5) / G * (self.x1 - self.x0), self.y0 + (j + 0.5) / G * (self.y1 - self.y0)]

    def update(self, o):
        if self.label is None:
            self.label = target_label(o["target_description"])
        self.visited[self.cell(o["self_xy"])] = 1.0
        for s in o["visible_now"] + o["seen_since_last"]:
            if f"{s['color']} {s['category'].replace('_', ' ')}" == self.label:
                self.self_tgt = s["xy"]
        for d in o["drones_seen_since_last"]:
            if d["team"] == self.team:
                self.mate_seen = (d["t"], *d["xy"])
            else:
                self.opp_seen = (d["t"], *d["xy"])
        for m in o["inbox"]:
            if m["sender"] == self.agent:
                continue
            mm = TARGET_RE.search(m["text"])
            if mm:
                xy = [float(mm.group(1)), float(mm.group(2))]
                if m["sender"][0] == self.team:
                    self.mate_tgt = xy
                else:
                    self.opp_tgt = xy

    def nx(self, x):
        return 2 * (x - self.x0) / (self.x1 - self.x0) - 1

    def ny(self, y):
        return 2 * (y - self.y0) / (self.y1 - self.y0) - 1

    def vec(self, o, t_frac):
        x, y = o["self_xy"]
        v = [self.nx(x), self.ny(y), t_frac, float(o["can_message_in"] <= 0)]
        for tg in (self.self_tgt, self.mate_tgt, self.opp_tgt):
            v += [1.0, self.nx(tg[0]), self.ny(tg[1])] if tg is not None else [0.0, 0.0, 0.0]
        for s in (self.mate_seen, self.opp_seen):
            v += [1.0, self.nx(s[1]), self.ny(s[2]), (o["time"] - s[0]) / 900.0] if s is not None else [0.0] * 4
        v += list(self.visited.ravel())
        return np.asarray(v, np.float32)

    def masks(self, o):
        mv = np.ones(N_MOVE, bool)
        mv[MOVE_SELF] = self.self_tgt is not None
        mv[MOVE_MATE] = self.mate_tgt is not None
        mv[MOVE_OPP] = self.opp_tgt is not None
        msg = np.array([True, self.self_tgt is not None and o["can_message_in"] <= 0])
        return mv, msg


class MAEnv:
    """One game, four drones, self-play. step() takes {agent: (move, msg)} and returns per-agent arrays."""

    def __init__(self, cfg, citymap):
        self.cfg, self.map = cfg, citymap
        self.game = Game(cfg, citymap)

    def reset(self, seed, start_mode="random"):
        self.obs = self.game.reset(seed, start_mode)
        self.feat = {a: DroneFeat(a, self.map.bounds) for a in AGENTS}
        for a in AGENTS:
            self.feat[a].update(self.obs[a])
        return self.observe()

    def observe(self):
        tf = self.game.t / self.cfg["timeout"]
        o = {a: self.feat[a].vec(self.obs[a], tf) for a in AGENTS}
        m = {a: self.feat[a].masks(self.obs[a]) for a in AGENTS}
        return o, m

    def state(self, agent):
        """Centralized critic input (training only): all positions team-relative, true target, time, agent slot."""
        f = self.feat[agent]
        me, mate = agent, next(b for b in AGENTS if b[0] == agent[0] and b != agent)
        opps = [b for b in AGENTS if b[0] != agent[0]]
        v = []
        for b in [me, mate] + opps:
            p = self.game.pos(b)
            v += [f.nx(p[0]), f.ny(p[1])]
        tx, ty = self.game.target.xy
        v += [f.nx(tx), f.ny(ty), self.game.t / self.cfg["timeout"]]
        v += [float(self.game.in_zone(b)) for b in [me, mate] + opps]
        return np.asarray(v, np.float32)

    def to_game_action(self, agent, move, msg):
        f = self.feat[agent]
        if move < G * G:
            mv = {"cmd": "move_to_xy", "xy": f.cell_centre(move)}
        elif move == MOVE_CONT:
            mv = {"cmd": "continue"}
        else:
            tg = {MOVE_SELF: f.self_tgt, MOVE_MATE: f.mate_tgt, MOVE_OPP: f.opp_tgt}[move]
            mv = {"cmd": "move_to_xy", "xy": list(tg)}
        text = f"TARGET {f.self_tgt[0]:.0f} {f.self_tgt[1]:.0f}" if msg == 1 and f.self_tgt is not None else None
        return {"move": mv, "message": text}

    def step(self, acts):
        ga = {a: self.to_game_action(a, *acts[a]) for a in AGENTS}
        self.obs, rew, done, info = self.game.step(ga)
        for a in AGENTS:
            self.feat[a].update(self.obs[a])
        return rew, done, info
