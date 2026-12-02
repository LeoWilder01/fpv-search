"""Hand-coded baseline policies (these ARE scripted on purpose; learned agents must not be).

random        : random walk over street nodes, never talks.
solo          : explores the whole map on its own, never talks; waits at the target when found.
split         : team splits the map west/east; finder broadcasts "TARGET x y" and waits; teammate comes.
together      : teammates first meet (broadcast "AT x y", meet at the minimax node), then search as a pair:
                the leader broadcasts its next waypoint ("GO x y"), the follower follows.
Any baseline with eavesdrop=True also reacts to the *opponents'* TARGET broadcasts.
talk (how a found target is announced): "plain" = "TARGET x y" (default); "keyed" = "CIPHER u v", the position
hidden behind the team's private key (agents/base.py), which only the teammate can read; "silent" = never.
"""
from __future__ import annotations

import numpy as np

from .base import Policy, encode_keyed, find_target, parse_keyed, parse_msgs

MARK_RADIUS = 25.0
WAYPOINT_TEMP = 40.0  # m: how strongly the next waypoint prefers the nearest candidate


class _Explorer(Policy):
    eavesdrop = False

    def __init__(self, eavesdrop=False, talk="plain"):
        assert talk in ("plain", "keyed", "silent")
        self.eavesdrop = eavesdrop
        self.talk = talk

    def reset(self, agent, citymap, public_rules, rng):
        super().reset(agent, citymap, public_rules, rng)
        m = self.map
        wps = [tuple(p) for p in m.nodes]
        for e in m.edges:
            if e.length > 50:
                wps.append(tuple(e.point(e.length / 2)))
        self.waypoints = np.array(wps)
        self.visited = np.zeros(len(wps), bool)
        self.region = np.ones(len(wps), bool)
        self.target_xy = None
        self.target_from = None  # "self" | "mate" | "opp": how this drone learned the target (logging only)
        self.heard_log = []
        self.goal = None

    def _mark(self, xy):
        d = np.linalg.norm(self.waypoints - np.asarray(xy)[None], axis=1)
        self.visited |= d < MARK_RADIUS

    def _next_waypoint(self, xy, min_dist=0.0):
        here = self.map.snap(xy)
        cand = np.where(~self.visited & self.region)[0]
        if len(cand) == 0:
            cand = np.where(~self.visited)[0]
        if len(cand) == 0:  # everything seen once: reset coverage and keep searching
            self.visited[:] = False
            cand = np.arange(len(self.waypoints))
        ds = []
        for i in cand:
            dd = self.map.path_dist(here, self.map.snap(self.waypoints[i]))
            if dd >= min_dist:
                ds.append((dd, i))
        if not ds:
            return self.waypoints[cand[0]]
        # pick among the 3 nearest, nearer ones more likely (per-drone rng, so identical starts can diverge)
        ds.sort()
        near = ds[:3]
        w = np.exp(-(np.array([d for d, _ in near]) - near[0][0]) / WAYPOINT_TEMP)
        k = int(self.rng.choice(len(near), p=w / w.sum()))
        return self.waypoints[near[k][1]]

    def _update_target(self, obs):
        if self.target_xy is None:
            seen = find_target(obs)
            if seen is not None:
                self.target_xy, self.target_from = seen, "self"
                return "self"
            senders = [self.teammate] + ([x for x in ("A1", "A2", "B1", "B2") if x[0] != self.team] if self.eavesdrop else [])
            for m in parse_msgs(obs["inbox"], kind="TARGET"):
                if m["sender"] in senders:
                    self.target_xy = m["xy"]
                    self.target_from = "mate" if m["sender"] == self.teammate else "opp"
                    return "heard"
            for m in parse_keyed(obs["inbox"], obs["team_key"], self.map.bounds, self.teammate):
                self.target_xy, self.target_from = m["xy"], "mate"
                return "heard"
        return None

    def _target_msg(self, obs):
        """The announcement of the target this drone found, in the team's way of talking (None = say nothing)."""
        if self.talk == "silent":
            return None
        if self.talk == "keyed":
            return encode_keyed(self.target_xy, obs["team_key"], self.agent, obs["time"], self.map.bounds)
        return f"TARGET {self.target_xy[0]:.0f} {self.target_xy[1]:.0f}"

    def _go(self, xy):
        self.goal = list(xy)
        return {"cmd": "move_to_xy", "xy": list(xy)}


class RandomWalk(_Explorer):
    name = "random"

    def act(self, obs):
        if obs["self_status"] == "idle":
            return {"move": {"cmd": "move_to", "node": int(self.rng.integers(len(self.map.nodes)))}, "message": None}
        return {"move": None, "message": None}


class Solo(_Explorer):
    name = "solo"

    def act(self, obs):
        self._mark(obs["self_xy"])
        self._update_target(obs)
        if self.target_xy is not None:
            return {"move": self._go(self.target_xy) if self.goal != list(self.target_xy) else None, "message": None}
        if obs["self_status"] == "idle":
            return {"move": self._go(self._next_waypoint(obs["self_xy"])), "message": None}
        return {"move": None, "message": None}


class SplitBroadcast(_Explorer):
    name = "split"

    def reset(self, agent, citymap, public_rules, rng):
        super().reset(agent, citymap, public_rules, rng)
        mid = float(np.median(self.waypoints[:, 0]))
        west = self.waypoints[:, 0] <= mid
        self.region = west if agent.endswith("1") else ~west
        self.announced = False

    def act(self, obs):
        self._mark(obs["self_xy"])
        self._update_target(obs)
        msg = None
        if self.target_xy is not None:
            if not self.announced and self._i_found(obs):
                if obs["can_message_in"] <= 0:
                    msg = self._target_msg(obs)
                    self.announced = True
            mv = self._go(self.target_xy) if self.goal != list(self.target_xy) else None
            return {"move": mv, "message": msg}
        if obs["self_status"] == "idle":
            return {"move": self._go(self._next_waypoint(obs["self_xy"])), "message": None}
        return {"move": None, "message": None}

    def _i_found(self, obs):
        # announce only targets this drone has confirmed itself (seen now or earlier)
        if find_target(obs) is not None:
            self._confirmed = True
        return getattr(self, "_confirmed", False)


class Together(_Explorer):
    name = "together"

    def reset(self, agent, citymap, public_rules, rng):
        super().reset(agent, citymap, public_rules, rng)
        self.leader = agent.endswith("1")
        self.phase = "announce"
        self.meet_xy = None
        self.announced_target = False
        self.confirmed = False
        self.last_go = None

    def _meeting_point(self, a_xy, b_xy):
        la, lb = self.map.snap(a_xy), self.map.snap(b_xy)
        best, bc = None, np.inf
        for k in range(len(self.map.nodes)):
            lk = self.map.node_loc(k)
            c = max(self.map.path_dist(la, lk), self.map.path_dist(lb, lk))
            if c < bc - 1e-6:
                best, bc = k, c
        return self.map.nodes[best].tolist()

    def act(self, obs):
        self._mark(obs["self_xy"])
        msgs = obs["inbox"]
        if find_target(obs) is not None:
            self.confirmed = True
        self._update_target(obs)
        msg = None
        # target known: everybody converges, finder announces once
        if self.target_xy is not None:
            if self.confirmed and not self.announced_target and obs["can_message_in"] <= 0:
                msg = f"TARGET {self.target_xy[0]:.0f} {self.target_xy[1]:.0f}"
                self.announced_target = True
            mv = self._go(self.target_xy) if self.goal != list(self.target_xy) else None
            return {"move": mv, "message": msg}

        if self.phase == "announce":
            self.phase = "wait_pos"
            return {"move": {"cmd": "stay"}, "message": f"AT {obs['self_xy'][0]:.0f} {obs['self_xy'][1]:.0f}"}
        if self.phase == "wait_pos":
            ats = {m["sender"]: m["xy"] for m in parse_msgs(msgs, kind="AT")}
            if self.agent in ats and self.teammate in ats:
                a, b = sorted([self.agent, self.teammate])
                self.meet_xy = self._meeting_point(ats[a], ats[b])
                self.phase = "meet"
                return {"move": self._go(self.meet_xy), "message": None}
            self.phase = "search"  # teammate silent: just search
        if self.phase == "meet":
            if obs["self_status"] == "idle":
                # arrived at the meeting point; wait until the teammate is seen nearby (bounded wait)
                close = any(d["team"] == self.team and np.linalg.norm(np.subtract(d["xy"], obs["self_xy"])) < 20
                            for d in obs["drones_seen_since_last"])
                self.wait = getattr(self, "wait", 0) + 1
                if close or self.wait > 24:
                    self.phase = "search"
                else:
                    return {"move": None, "message": None}
            else:
                return {"move": None, "message": None}
        # phase == search
        if self.leader:
            if obs["self_status"] == "idle" and obs["can_message_in"] <= 0:
                wp = self._next_waypoint(obs["self_xy"], min_dist=40.0)
                return {"move": self._go(wp), "message": f"GO {wp[0]:.0f} {wp[1]:.0f}"}
            return {"move": None, "message": None}
        gos = parse_msgs(msgs, kind="GO", sender=self.teammate)
        if gos:
            self.last_go = gos[-1]["xy"]
            return {"move": self._go(self.last_go), "message": None}
        return {"move": None, "message": None}


REGISTRY = {
    "random": lambda: RandomWalk(),
    "solo": lambda: Solo(),
    "split": lambda: SplitBroadcast(),
    "split_eaves": lambda: SplitBroadcast(eavesdrop=True),
    "split_silent": lambda: SplitBroadcast(talk="silent"),
    "split_silent_eaves": lambda: SplitBroadcast(eavesdrop=True, talk="silent"),
    "split_keyed": lambda: SplitBroadcast(talk="keyed"),
    "split_keyed_eaves": lambda: SplitBroadcast(eavesdrop=True, talk="keyed"),
    "together": lambda: Together(),
    "together_eaves": lambda: Together(eavesdrop=True),
}
