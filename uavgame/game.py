"""Core game engine (simulator-agnostic, fast).

Rules implemented here:
  * 4 drones, teams A={A1,A2}, B={B1,B2}; everyone gets the same target description + static map.
  * A team wins only when BOTH of its drones are inside the target zone at the same tick.
    First team wins; both teams in the same tick -> draw; timeout -> draw.
  * Drones move at constant speed along feasible street paths (move_to / stay / continue);
    no motor or low-level flight control.
  * Decisions every `decision_interval` sim seconds. Between decisions movement, local
    vision and the message channel keep running (perception is buffered into the next observation).
  * Each agent's observation only contains its own position, what it saw locally, the public
    messages, and feedback about its own actions. Never other drones' positions (unless seen),
    never their memories, never the target location.
  * Text messages are public broadcasts, received by all four drones, limited in length and frequency.
  * Each team gets a private random number at the start ("team_key" in the observation): the same for both
    teammates, unknown to the other team. Nothing in the engine uses it; agents may use it to encode messages.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
import yaml

from .mapdata import CityMap, Loc

TEAMS = {"A": ["A1", "A2"], "B": ["B1", "B2"]}
AGENTS = ["A1", "A2", "B1", "B2"]
NEAR_ALWAYS_VISIBLE = 8.0  # m: objects this close are visible even through covered passages


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def team_of(name: str) -> str:
    return name[0]


def teammate_of(name: str) -> str:
    return [x for x in TEAMS[team_of(name)] if x != name][0]


@dataclass
class Prop:
    category: str
    color: str
    loc: Loc
    xy: np.ndarray
    is_target: bool = False

    def label(self):
        return f"{self.color} {self.category.replace('_', ' ')}"


@dataclass
class Drone:
    name: str
    loc: Loc
    plan: list = field(default_factory=list)  # remaining [(eid, s_from, s_to)]
    goal_xy: np.ndarray | None = None
    status: str = "idle"  # idle | moving
    last_msg_t: float = -1e9
    odometer: float = 0.0
    # buffered perception since the last decision (private to this drone)
    buf_seen: list = field(default_factory=list)
    buf_drones: list = field(default_factory=list)
    inbox: list = field(default_factory=list)
    feedback: list = field(default_factory=list)


class Game:
    def __init__(self, cfg: dict, citymap: CityMap | None = None):
        self.cfg = cfg
        self.map = citymap or CityMap(cfg["map"])

    # ------------------------------------------------------------------ setup
    def reset(self, seed: int, start_mode: str | None = None, scenario: dict | None = None):
        """scenario (optional, for tests): {"props": [...], "target": idx, "starts": {name: xy}}"""
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.start_mode = start_mode or self.cfg.get("start_mode", "random")
        self.t = 0.0
        self.done = False
        self.winner = None  # "A" | "B" | "draw"
        self.end_reason = None
        self.win_t = None  # play_on only: time the first team finished
        self.messages = []  # full public log [{t, sender, text}]
        self.trace = []  # per tick global state (for replay / critic; never given to agents)
        if scenario is None:
            self._sample_props()
            self._sample_starts()
        else:
            self._load_scenario(scenario)
        self.target_description = f"a {self.target.label()}"
        # own generators, so props and starts of a seed are the same as without the key
        self.team_key = {k: int(np.random.default_rng([seed, 7919, i]).integers(1 << 62)) for i, k in enumerate(TEAMS)}
        self.team_status = {k: {"first_seen": {}} for k in TEAMS}
        self._record_tick()
        return {a: self._observe(a) for a in AGENTS}

    def _random_loc(self):
        lens = np.array([e.length for e in self.map.edges])
        eid = int(self.rng.choice(len(lens), p=lens / lens.sum()))
        s = float(self.rng.uniform(0, lens[eid]))
        return Loc(eid, s)

    def _sample_props(self):
        pc = self.cfg["props"]
        cats, cols = pc["categories"], pc["colors"]
        tcat, tcol = cats[self.rng.integers(len(cats))], cols[self.rng.integers(len(cols))]
        props = []
        tries = 0
        while len(props) < pc["n_props"] and tries < 10000:
            tries += 1
            loc = self._random_loc()
            xy = self.map.xy(loc)
            if any(np.linalg.norm(p.xy - xy) < 10 for p in props):
                continue
            if not props:  # first prop is the target
                props.append(Prop(tcat, tcol, loc, xy, True))
                continue
            # a third of the props are near-distractors: same category or same colour as the target
            r = self.rng.random()
            if r < 0.17:
                c, k = tcat, cols[self.rng.integers(len(cols))]
            elif r < 0.33:
                c, k = cats[self.rng.integers(len(cats))], tcol
            else:
                c, k = cats[self.rng.integers(len(cats))], cols[self.rng.integers(len(cols))]
            if (c, k) == (tcat, tcol):
                continue  # target description must be unique
            props.append(Prop(c, k, loc, xy))
        self.props = props
        self.target = props[0]

    def _sample_starts(self):
        min_sep = self.cfg["min_start_separation"]
        min_td = self.cfg["min_target_distance"]
        for _ in range(5000):
            if self.start_mode == "same":
                loc = self._random_loc()
                locs = {a: loc for a in AGENTS}
            else:
                locs = {a: self._random_loc() for a in AGENTS}
                xys = [self.map.xy(l) for l in locs.values()]
                if any(np.linalg.norm(xys[i] - xys[j]) < min_sep for i in range(4) for j in range(i + 1, 4)):
                    continue
            if all(self.map.path_dist(l, self.target.loc) >= min_td for l in locs.values()):
                break
        self.drones = {a: Drone(a, locs[a]) for a in AGENTS}

    def _load_scenario(self, sc):
        self.props = []
        for p in sc["props"]:
            loc = self.map.snap(p["xy"])
            self.props.append(Prop(p["category"], p["color"], loc, self.map.xy(loc), False))
        self.props[sc["target"]].is_target = True
        self.target = self.props[sc["target"]]
        self.drones = {a: Drone(a, self.map.snap(sc["starts"][a])) for a in AGENTS}

    # ------------------------------------------------------------------ helpers
    def pos(self, name) -> np.ndarray:
        return self.map.xy(self.drones[name].loc)

    def in_zone(self, name) -> bool:
        return float(np.linalg.norm(self.pos(name) - self.target.xy)) <= self.cfg["target_radius"]

    def _visible_props(self, p):
        """[(prop index, distance)] for props this position sees: one vectorized distance pass, then line of sight
        only for props within vision range. Same rule as _sees()."""
        if getattr(self, "_prop_xy_for", None) is not self.props:
            self._prop_xy = np.array([pr.xy for pr in self.props], dtype=float)
            self._prop_xy_for = self.props
        d = np.linalg.norm(self._prop_xy - np.asarray(p, float)[None], axis=1)
        out = []
        for i in np.nonzero(d <= self.cfg["vision_radius"])[0]:
            if d[i] <= NEAR_ALWAYS_VISIBLE or self.map.line_of_sight(p, self.props[i].xy):
                out.append((int(i), float(d[i])))
        return out

    def _sees(self, p, q):
        d = float(np.linalg.norm(p - q))
        if d <= NEAR_ALWAYS_VISIBLE:
            return True
        return d <= self.cfg["vision_radius"] and self.map.line_of_sight(p, q)

    # ------------------------------------------------------------------ step
    def step(self, actions: dict):
        """Apply one decision per agent, then simulate `decision_interval` seconds.
        actions[name] = {"move": {...} | None, "message": str | None}
        Returns (obs, rewards, done, info)."""
        assert not self.done, "episode finished"
        for d in self.drones.values():
            d.feedback = []
        # 1) messages (decided at time t, broadcast to everyone, readable at the next decision)
        new_msgs = []
        for a in AGENTS:
            act = actions.get(a) or {}
            msg = act.get("message")
            if msg:
                msg = str(msg)
                d = self.drones[a]
                mc = self.cfg["message"]
                if self.t - d.last_msg_t < mc["cooldown"] - 1e-9:
                    d.feedback.append(f"message dropped: cooldown ({mc['cooldown']:.0f}s)")
                    continue
                if len(msg) > mc["max_chars"]:
                    msg = msg[: mc["max_chars"]]
                    d.feedback.append(f"message truncated to {mc['max_chars']} chars")
                d.last_msg_t = self.t
                new_msgs.append({"t": round(self.t, 2), "sender": a, "text": msg})
        for m in new_msgs:
            self.messages.append(m)
            for r in AGENTS:
                self.drones[r].inbox.append(dict(m))
        # 2) movement commands
        for a in AGENTS:
            self._apply_move(a, (actions.get(a) or {}).get("move"))
        # 3) simulate
        n_ticks = int(round(self.cfg["decision_interval"] / self.cfg["tick"]))
        for _ in range(n_ticks):
            self._tick()
            if self.done:
                break
        obs = {a: self._observe(a) for a in AGENTS}
        rewards = self.team_rewards() if self.done else {a: 0.0 for a in AGENTS}
        info = {"t": self.t, "winner": self.winner, "end_reason": self.end_reason}
        return obs, rewards, self.done, info

    def _apply_move(self, a, mv):
        d = self.drones[a]
        if mv is None or mv.get("cmd", "continue") == "continue":
            return
        cmd = mv["cmd"]
        if cmd == "stay":
            d.plan, d.goal_xy, d.status = [], None, "idle"
            return
        if cmd == "move_to":
            goal = self.map.node_loc(int(mv["node"]))
        elif cmd == "move_to_xy":
            goal = self.map.snap(mv["xy"])
        else:
            d.feedback.append(f"unknown move command {cmd!r}; continuing")
            return
        length, segs = self.map.route(d.loc, goal)
        d.plan, d.goal_xy = segs, self.map.xy(goal)
        d.status = "moving" if segs else "idle"

    def _advance(self, d: Drone, dist: float):
        while dist > 1e-9 and d.plan:
            eid, s0, s1 = d.plan[0]
            if d.loc.eid != eid:  # entering next edge at its start
                d.loc = Loc(eid, s0)
            remaining = abs(s1 - d.loc.s)
            step = min(dist, remaining)
            sgn = 1.0 if s1 >= s0 else -1.0
            d.loc = Loc(eid, d.loc.s + sgn * step)
            d.odometer += step
            dist -= step
            if step >= remaining - 1e-9:
                d.loc = Loc(eid, s1)
                d.plan.pop(0)
                if d.plan:  # hop onto next edge (same physical node)
                    ne, ns0, _ = d.plan[0]
                    d.loc = Loc(ne, ns0)
        if not d.plan:
            d.status = "idle"

    def _tick(self):
        dt = self.cfg["tick"]
        for d in self.drones.values():
            self._advance(d, self.cfg["speed"] * dt)
        self.t = round(self.t + dt, 6)
        # local perception
        pos = {a: self.pos(a) for a in AGENTS}
        for a in AGENTS:
            d = self.drones[a]
            for i, dist in self._visible_props(pos[a]):
                p = self.props[i]
                d.buf_seen.append({"t": self.t, "category": p.category, "color": p.color,
                                   "xy": [round(float(p.xy[0]), 1), round(float(p.xy[1]), 1)],
                                   "dist": round(dist, 1)})
                if p.is_target:
                    self.team_status[team_of(a)]["first_seen"].setdefault(a, self.t)
            for b in AGENTS:
                if b != a and self._sees(pos[a], pos[b]):
                    # drones are painted in team colours; individual identity is not visible
                    d.buf_drones.append({"t": self.t, "team": team_of(b),
                                         "xy": [round(float(pos[b][0]), 1), round(float(pos[b][1]), 1)]})
        self._record_tick()
        # win check
        winners = [k for k, members in TEAMS.items() if all(self.in_zone(m) for m in members)]
        if getattr(self, "play_on", False):  # training option: after a win the losing team keeps playing
            if self.win_t is None and len(winners) == 1:
                self.winner, self.win_t = winners[0], self.t
                return
            elif self.win_t is not None:
                if any(k != self.winner for k in winners):
                    self.done, self.end_reason = True, "loser_finished"
                elif self.t >= self.cfg["timeout"] - 1e-9:
                    self.done, self.end_reason = True, "timeout_after_win"
                return
        if len(winners) == 1:
            self.done, self.winner, self.end_reason = True, winners[0], "both_in_zone"
        elif len(winners) == 2:
            self.done, self.winner, self.end_reason = True, "draw", "simultaneous"
        elif self.t >= self.cfg["timeout"] - 1e-9:
            self.done, self.winner, self.end_reason = True, "draw", "timeout"

    def _record_tick(self):
        self.trace.append({"t": self.t, "pos": {a: [round(float(v), 2) for v in self.pos(a)] for a in AGENTS},
                           "status": {a: self.drones[a].status for a in AGENTS},
                           "in_zone": {a: self.in_zone(a) for a in AGENTS}})

    # ------------------------------------------------------------------ observation
    def _observe(self, a) -> dict:
        """Local observation of agent `a` only. Drains a's private buffers."""
        d = self.drones[a]
        p = self.pos(a)
        visible_now = []
        for i, dist in self._visible_props(p):
            pr = self.props[i]
            visible_now.append({"category": pr.category, "color": pr.color,
                                "xy": [round(float(pr.xy[0]), 1), round(float(pr.xy[1]), 1)],
                                "dist": round(dist, 1)})
        # compress interval buffer: one entry per distinct sighting (category,color,xy), earliest time
        seen = {}
        for s in d.buf_seen:
            key = (s["category"], s["color"], tuple(s["xy"]))
            if key not in seen:
                seen[key] = s
        obs = {
            "agent": a,
            "team": team_of(a),
            "teammate": teammate_of(a),
            "team_key": self.team_key[team_of(a)],
            "time": self.t,
            "time_left": round(self.cfg["timeout"] - self.t, 2),
            "target_description": self.target_description,
            "self_xy": [round(float(p[0]), 1), round(float(p[1]), 1)],
            "self_status": d.status,
            "self_goal_xy": None if d.goal_xy is None or d.status == "idle" else [round(float(v), 1) for v in d.goal_xy],
            "can_message_in": round(max(0.0, self.cfg["message"]["cooldown"] - (self.t - d.last_msg_t)), 2),
            "visible_now": visible_now,
            "seen_since_last": list(seen.values()),
            "drones_seen_since_last": list(d.buf_drones),
            "inbox": list(d.inbox),
            "feedback": list(d.feedback),
            "done": self.done,
        }
        d.buf_seen, d.buf_drones, d.inbox = [], [], []
        return copy.deepcopy(obs)

    # ------------------------------------------------------------------ privileged (critic / logging only)
    def global_state(self) -> dict:
        """Full state. For centralized critics and logging ONLY - never pass to an actor."""
        return {"t": self.t, "pos": {a: self.pos(a).tolist() for a in AGENTS}, "target_xy": self.target.xy.tolist(),
                "status": {a: self.drones[a].status for a in AGENTS}}

    def team_rewards(self) -> dict:
        if not self.done or self.winner in (None, "draw"):
            return {a: 0.0 for a in AGENTS}
        return {a: (1.0 if team_of(a) == self.winner else -1.0) for a in AGENTS}

    def scenario_dict(self) -> dict:
        return {"seed": self.seed, "start_mode": self.start_mode,
                "target_description": self.target_description,
                "target_xy": self.target.xy.round(2).tolist(),
                "props": [{"category": p.category, "color": p.color, "xy": p.xy.round(2).tolist(), "is_target": p.is_target}
                          for p in self.props],
                "starts": {a: self.trace[0]["pos"][a] for a in AGENTS}}
