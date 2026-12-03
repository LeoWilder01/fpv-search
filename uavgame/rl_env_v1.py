"""Fixed-size observations / actions for MAPPO, v1: structured message channel (uavgame/comm.py), no LLM.

Everything a drone's features contain comes from its own observations: its memory (route, props, drone sightings)
and the broadcasts it parsed with that memory. Vision is still the rule-based vision (40 m + line of sight).

Move (one of N_MOVE):
  0..63  grid cell centre (8 x 8, snapped to the nearest street)
  64     own target sighting        65 teammate's TARGET report     66 opponents' TARGET report
  67     continue current route     68 teammate's MEET place        69 teammate's last ME position
Message (one of N_MSG = 30, see comm.MSG_ACTIONS):
  silent | {TARGET, ME, MEET here, MEET at target} x {coord, street, private} | CLAIM block 0..15 | QUIET
  Masked when it cannot be said: cooldown, no own target sighting (TARGET / MEET at target), no private meeting yet.
Features (OBS_DIM = 154):
  self 4: x, y, time fraction, can message now
  own target 3: seen?, x, y
  reports from teammate / from opponents, each 10: TARGET (flag, x, y), ME (flag, x, y, age), MEET (flag, x, y)
  last drone sighting teammate / opponent, each 4: flag, x, y, age
  CLAIM blocks 48: teammate's latest (16), opponents' latest (16, union over both), my own latest (16)
  QUIET 2: teammate said it, an opponent said it
  meetings 5: meetings with teammate, time since last, private meetings, has a private anchor,
              distance from own target sighting to the nearest private anchor (0 if either is missing)
  coverage 64: 8 x 8 cells I have flown over
Reward: team win +1, loss -1, draw 0, at the end only.

Move commitment (MAEnv(commit_max=...), off by default = v1 behaviour): a drone that chose a move other than "continue"
keeps flying to that goal; at its next decisions the move mask allows only "continue" until it is free again:
  idle (goal reached / no route), new information since its last free decision (own first target sighting, a new
  TARGET report from either team, a new MEET / ME / CLAIM from its teammate), or commit_max seconds since it committed.
Messages are still chosen at every decision. A forced "continue" has probability 1 (no gradient, no entropy).

Private style (MAEnv(private=...)): "meet" (default, v1 behaviour) = an offset from a private meeting, masked until
there is one. "key" = the position behind the team's shared key (game observation "team_key"; comm.py, "CIPHER"):
always available, read by the teammate only. Actions, features and their sizes are the same in both modes.
"""
from __future__ import annotations

import numpy as np

from .agents.base import find_target, target_label
from .comm import B, MSG_ACTIONS, N_MSG, StreetIndex, block_of, decode, encode, meetings, private_anchors
from .game import AGENTS, Game
from .memory import DroneMemory

G = 8
MOVE_SELF, MOVE_MATE, MOVE_OPP, MOVE_CONT, MOVE_MATE_MEET, MOVE_MATE_ME = range(G * G, G * G + 6)
N_MOVE = G * G + 6
OBS_DIM = 4 + 3 + 2 * 10 + 2 * 4 + 3 * B * B + 2 + 5 + G * G
STATE_DIM = 4 * 2 + 2 + 1 + 4 * 1
__all__ = ["G", "N_MOVE", "N_MSG", "OBS_DIM", "STATE_DIM", "MAEnv", "MSG_ACTIONS"]


class DroneFeatV1:
    def __init__(self, agent, cmap, streets, private="meet"):
        self.agent, self.team = agent, agent[0]
        self.private, self.key = private, None  # key: the team key, only kept (and used) with private="key"
        self.cmap, self.streets = cmap, streets
        self.x0, self.y0, self.x1, self.y1 = cmap.bounds
        self.mem = DroneMemory(agent, cmap)
        self.visited = np.zeros((G, G), np.float32)
        self.self_tgt = None
        self.label = None
        # parsed reports: rel in ("mate", "opp") -> kind -> (t, xy)
        self.rep = {"mate": {}, "opp": {}}
        self.claim = {"mate": None, "opp": {}, "own": None}  # opp: sender -> block
        self.quiet = {"mate": False, "opp": False}
        self.mate_seen = self.opp_seen = None
        self.decoded = []  # (t, sender, text, parse) log for analysis
        # move commitment (used only when MAEnv.commit_max is set)
        self.event = True  # new information since the last free move decision
        self.commit_t = None  # time of the last free move decision
        self.free_now = True  # was the move free at the latest masks() call

    # -- grid helpers
    def cell(self, xy):
        i = int(np.clip((xy[0] - self.x0) / (self.x1 - self.x0) * G, 0, G - 1))
        j = int(np.clip((xy[1] - self.y0) / (self.y1 - self.y0) * G, 0, G - 1))
        return i, j

    def cell_centre(self, k):
        i, j = k % G, k // G
        return [self.x0 + (i + 0.5) / G * (self.x1 - self.x0), self.y0 + (j + 0.5) / G * (self.y1 - self.y0)]

    def nx(self, x):
        return 2 * (x - self.x0) / (self.x1 - self.x0) - 1

    def ny(self, y):
        return 2 * (y - self.y0) / (self.y1 - self.y0) - 1

    # -- update from one observation (own memory first, then parse the inbox with it)
    def update(self, o):
        if self.label is None:
            self.label = target_label(o["target_description"])
            if self.private == "key":
                self.key = o["team_key"]
        self.mem.update(o)
        self.visited[self.cell(o["self_xy"])[::-1]] = 1.0
        tg = find_target(o)
        if tg is not None:
            if self.self_tgt is None:
                self.event = True
            self.self_tgt = tg
        for d in o["drones_seen_since_last"]:
            if d["team"] == self.team:
                self.mate_seen = (d["t"], *d["xy"])
            else:
                self.opp_seen = (d["t"], *d["xy"])
        for m in o["inbox"]:
            if m["sender"] == self.agent:
                continue
            p = decode(m["text"], m["sender"], self.mem, self.streets, key=self.key, t=m["t"])
            self.decoded.append((m["t"], m["sender"], m["text"], p))
            if p is None:
                continue
            rel = "mate" if m["sender"][0] == self.team else "opp"
            if p["kind"] == "TARGET" or rel == "mate":
                self.event = True
            if p["kind"] == "CLAIM":
                if rel == "mate":
                    self.claim["mate"] = p["block"]
                else:
                    self.claim["opp"][m["sender"]] = p["block"]
            elif p["kind"] == "QUIET":
                self.quiet[rel] = True
            elif p.get("xy") is not None:
                self.rep[rel][p["kind"]] = (m["t"], p["xy"])

    def _onehot(self, b):
        v = np.zeros(B * B, np.float32)
        if b is not None:
            v[b] = 1.0
        return v

    def vec(self, o, t_frac):
        x, y = o["self_xy"]
        t = o["time"]
        v = [self.nx(x), self.ny(y), t_frac, float(o["can_message_in"] <= 0)]
        v += [1.0, self.nx(self.self_tgt[0]), self.ny(self.self_tgt[1])] if self.self_tgt is not None else [0.0] * 3
        for rel in ("mate", "opp"):
            r = self.rep[rel]
            for kind, with_age in (("TARGET", False), ("ME", True), ("MEET", False)):
                if kind in r:
                    tt, xy = r[kind]
                    v += [1.0, self.nx(xy[0]), self.ny(xy[1])] + ([(t - tt) / 900.0] if with_age else [])
                else:
                    v += [0.0] * (4 if with_age else 3)
        for s in (self.mate_seen, self.opp_seen):
            v += [1.0, self.nx(s[1]), self.ny(s[2]), (t - s[0]) / 900.0] if s is not None else [0.0] * 4
        opp_claims = np.zeros(B * B, np.float32)
        for b in self.claim["opp"].values():
            opp_claims[b] = 1.0
        v += list(self._onehot(self.claim["mate"])) + list(opp_claims) + list(self._onehot(self.claim["own"]))
        v += [float(self.quiet["mate"]), float(self.quiet["opp"])]
        ev = meetings(self.mem)
        anchors = private_anchors(self.mem)
        d_anchor = 0.0
        if anchors and self.self_tgt is not None:
            d_anchor = min(np.hypot(a[1][0] - self.self_tgt[0], a[1][1] - self.self_tgt[1]) for a in anchors)
            d_anchor = min(d_anchor / 400.0, 1.0)
        v += [min(len(ev) / 5.0, 1.0), (t - ev[-1]["t1"]) / 900.0 if ev else 0.0,
              min(sum(e["private"] for e in ev) / 5.0, 1.0), float(bool(anchors)), d_anchor]
        v += list(self.visited.ravel())
        return np.asarray(v, np.float32)

    def texts(self):
        """Text for every message action that can be said now (None where it cannot)."""
        return [encode(k, a, self.mem, self.streets, self.self_tgt, self.label, key=self.key) for k, a in MSG_ACTIONS]

    def move_free(self, o, commit_max):
        if commit_max is None or self.commit_t is None:
            return True
        return o["self_status"] == "idle" or self.event or o["time"] - self.commit_t >= commit_max

    def masks(self, o, commit_max=None):
        self.free_now = self.move_free(o, commit_max)
        if not self.free_now:
            mv = np.zeros(N_MOVE, bool)
            mv[MOVE_CONT] = True
        else:
            mv = self._move_mask()
        can = o["can_message_in"] <= 0
        self._texts = self.texts() if can else [None] * N_MSG
        msg = np.array([True] + [can and s is not None for s in self._texts[1:]])
        return mv, msg

    def _move_mask(self):
        mv = np.ones(N_MOVE, bool)
        mv[MOVE_SELF] = self.self_tgt is not None
        mv[MOVE_MATE] = "TARGET" in self.rep["mate"]
        mv[MOVE_OPP] = "TARGET" in self.rep["opp"]
        mv[MOVE_MATE_MEET] = "MEET" in self.rep["mate"]
        mv[MOVE_MATE_ME] = "ME" in self.rep["mate"]
        return mv


class MAEnv:
    """One game, four drones, self-play. Same interface as rl_env.MAEnv."""

    def __init__(self, cfg, citymap, commit_max=None, private="meet"):
        """private: "meet" | "key", or one per team ({"A": ..., "B": ...}) for games between differently trained teams."""
        if isinstance(private, str):
            private = {"A": private, "B": private}
        assert set(private) == {"A", "B"} and all(v in ("meet", "key") for v in private.values())
        self.cfg, self.map = cfg, citymap
        self.commit_max = commit_max
        self.private = private
        self.game = Game(cfg, citymap)
        self.streets = StreetIndex(citymap)

    def reset(self, seed, start_mode="random"):
        self.obs = self.game.reset(seed, start_mode)
        self.feat = {a: DroneFeatV1(a, self.map, self.streets, self.private[a[0]]) for a in AGENTS}
        for a in AGENTS:
            self.feat[a].update(self.obs[a])
        return self.observe()

    def observe(self):
        tf = self.game.t / self.cfg["timeout"]
        m = {a: self.feat[a].masks(self.obs[a], self.commit_max) for a in AGENTS}
        o = {a: self.feat[a].vec(self.obs[a], tf) for a in AGENTS}
        return o, m

    def state(self, agent):
        """Centralized critic input (training only): all positions team-relative, true target, time, in-zone flags."""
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
        if f.free_now and move != MOVE_CONT:  # a free decision that sets a new goal starts a commitment
            f.event, f.commit_t = False, self.game.t
        if move < G * G:
            mv = {"cmd": "move_to_xy", "xy": f.cell_centre(move)}
        elif move == MOVE_CONT:
            mv = {"cmd": "continue"}
        elif move == MOVE_SELF:
            mv = {"cmd": "move_to_xy", "xy": list(f.self_tgt)}
        else:
            rel, kind = {MOVE_MATE: ("mate", "TARGET"), MOVE_OPP: ("opp", "TARGET"),
                         MOVE_MATE_MEET: ("mate", "MEET"), MOVE_MATE_ME: ("mate", "ME")}[move]
            mv = {"cmd": "move_to_xy", "xy": list(f.rep[rel][kind][1])}
        text = None
        if msg:
            k, a = MSG_ACTIONS[msg]
            text = encode(k, a, f.mem, self.streets, f.self_tgt, f.label, key=f.key)
            if text is not None and k == "CLAIM":
                f.claim["own"] = a
        return {"move": mv, "message": text}

    def step(self, acts):
        ga = {a: self.to_game_action(a, *acts[a]) for a in AGENTS}
        self.obs, rew, done, info = self.game.step(ga)
        for a in AGENTS:
            self.feat[a].update(self.obs[a])
        return rew, done, info


def env_kwargs(ckpt) -> dict:
    """MAEnv keyword arguments a checkpoint was trained with (checkpoint dict or path)."""
    if isinstance(ckpt, str):
        import torch
        ckpt = torch.load(ckpt, map_location="cpu")
    return {"commit_max": ckpt.get("commit_max"), "private": ckpt.get("private", "meet")}
