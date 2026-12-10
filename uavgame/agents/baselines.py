"""Hand-coded baseline policies (these ARE scripted on purpose; learned agents must not be).

random        : random walk over street nodes, never talks.
solo          : explores the whole map on its own, never talks; waits at the target when found.
split         : team splits the map west/east; finder broadcasts "TARGET x y" and waits; teammate comes.
together      : teammates first meet (broadcast "AT x y", meet at the minimax node), then search as a pair:
                the leader broadcasts its next waypoint ("GO x y"), the follower follows.
Any baseline with eavesdrop=True also reacts to the *opponents'* TARGET broadcasts.
split_intercept: split + a listener that uses everything an opponent can get from public information (see Interceptor).
talk (how a found target is announced): "plain" = "TARGET x y" (default); "keyed" = "CIPHER u v", the position
hidden behind the team's private key (agents/base.py), which only the teammate can read; "silent" = never.
"""
from __future__ import annotations

import numpy as np

from ..comm import StreetIndex, decode
from ..memory import DroneMemory
from .base import Policy, encode_keyed, find_target, parse_keyed, parse_msgs

MARK_RADIUS = 25.0
WAYPOINT_TEMP = 40.0  # m: how strongly the next waypoint prefers the nearest candidate
LEAD_RADIUS = 45.0    # m around a place an opponent named: the waypoints the interceptor checks
LEAD_STREET = 25.0    # m to a street an opponent named
LEAD_TTL = 150.0      # s after which a lead that gave nothing is dropped
TRAFFIC_AGE = 45.0    # s: how old a known position of the sender may be when its TARGET message cannot be read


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


class Interceptor(SplitBroadcast):
    """split + the strongest listener built from public information only (static map, own sightings, broadcasts).

    split_eaves reads the opponents' "TARGET x y" and nothing else. This one also uses
      street   "TARGET on <street> [near the <prop>]": the street is on the public map, so it searches that street; if it
               has seen such a prop next to that street itself it goes straight there
      private  "TARGET 35m E 40m N of where we met at 2:12": readable only if it was watching the sender's team at 2:12
      traffic  a TARGET message it cannot read (CIPHER, or a meeting it did not watch) still says that the sender's team
               has found the target. From then on every place it knows an opponent to be at is worth a look: where the
               sender was within the last TRAFFIC_AGE s, and afterwards each position an opponent gives away in a
               readable "ME x y" / "MEET x y" or by flying into its view (they are converging on the target)
    An exact position becomes the target as for split_eaves; everything else is a lead: a set of waypoints it searches
    first, for at most LEAD_TTL s. A target found on a lead counts as learned from the opponent (target_from "opp");
    opp_how says through which of the ways above ("coord" = the plain coordinates split_eaves reads too).
    Before the opponents have announced a target their positions are only remembered: learned teams say "MEET x y"
    for "come to me" all the time, and following those would only keep the listener from searching.
    """
    name = "split_intercept"

    def __init__(self, street=True, traffic=True, talk="plain"):
        super().__init__(eavesdrop=True, talk=talk)
        self.use = {"street": street, "traffic": traffic}

    def reset(self, agent, citymap, public_rules, rng):
        super().reset(agent, citymap, public_rules, rng)
        self.mem = DroneMemory(agent, citymap)
        if getattr(citymap, "_street_index", None) is None:
            citymap._street_index = StreetIndex(citymap)  # public map data only; shared by the drones to save time
        self.streets = citymap._street_index
        self.base_region = self.region.copy()
        self.lead = None        # {"kind", "t", "mask", "centre"}
        self.opp_how = None
        self.opp_at = None      # (t, xy): the latest place an opponent is known to have been
        self.opp_found = False  # the opponents have broadcast a TARGET message, readable or not

    def _street_mask(self, street):
        cache = self.streets.__dict__.setdefault("_wp_near", {})
        if street not in cache:
            cache[street] = np.array([self.streets.dist_to(street, w) <= LEAD_STREET for w in self.waypoints])
        return cache[street]

    def _set_lead(self, kind, t, centre=None, mask=None):
        if mask is None:
            mask = np.linalg.norm(self.waypoints - np.asarray(centre, float)[None], axis=1) <= LEAD_RADIUS
        if not mask.any():
            return False
        self.lead = {"kind": kind, "t": t, "mask": mask, "centre": None if centre is None else [float(v) for v in centre]}
        self.visited[mask] = False
        self.region = mask
        return True

    def _listen(self, obs):
        """Opponents' broadcasts and sightings -> an exact target, or a lead. True if a new lead was taken."""
        new, was_at = False, self.opp_at
        for tt, team, x, y in ((d["t"], d["team"], *d["xy"]) for d in obs["drones_seen_since_last"]):
            if team != self.team and (self.opp_at is None or tt >= self.opp_at[0]):
                self.opp_at = (tt, [x, y])
        for m in obs["inbox"]:
            if m["sender"][0] == self.team:
                continue
            d = decode(m["text"], m["sender"], self.mem, self.streets)
            if d is None or d["kind"] not in ("TARGET", "ME", "MEET"):
                continue
            exact = d["resolved"] and d["style"] in ("coord", "private")
            if d["kind"] != "TARGET":
                if exact and (self.opp_at is None or m["t"] >= self.opp_at[0]):
                    self.opp_at = (m["t"], d["xy"])
                continue
            first, self.opp_found = not self.opp_found, True
            if self.target_xy is not None or d["style"] == "coord":
                continue  # plain coordinates: _update_target takes them, as for split_eaves
            if exact:
                self.target_xy, self.target_from, self.opp_how = d["xy"], "opp", "private"
            elif d["style"] == "street" and self.use["street"]:
                street = m["text"].strip()[len("TARGET on "):].split(" near the ")[0]
                new |= self._set_lead("street", m["t"], centre=d["xy"]) if d["landmark_known"] \
                    else self._set_lead("street", m["t"], mask=self._street_mask(street))
            elif first and not d["resolved"] and self.use["traffic"] and self.opp_at is not None \
                    and abs(m["t"] - self.opp_at[0]) <= TRAFFIC_AGE:
                new |= self._set_lead("traffic", m["t"], centre=self.opp_at[1])
                was_at = self.opp_at
        if self.use["traffic"] and self.opp_found and self.target_xy is None and self.opp_at is not was_at \
                and (self.lead is None or self.lead["kind"] == "traffic"):
            new |= self._set_lead("traffic", self.opp_at[0], centre=self.opp_at[1])  # where they are now
        return new

    def act(self, obs):
        self.mem.update(obs)
        self._mark(obs["self_xy"])
        known = self.target_xy is not None
        new = self._listen(obs)
        lead = self.lead
        if lead is not None and not new and (obs["time"] - lead["t"] > LEAD_TTL or not (lead["mask"] & ~self.visited).any()):
            self.lead, self.region, lead = None, self.base_region, None  # nothing there: back to the own half
        out = super().act(obs)
        if self.target_xy is not None:
            if not known and self.target_from == "self" and lead is not None:
                self.target_from, self.opp_how = "opp", lead["kind"]  # found while following the opponents' message
            elif not known and self.target_from == "opp" and self.opp_how is None:
                self.opp_how = "coord"
            return out
        if new:  # turn round now instead of finishing the current leg
            c = self.lead["centre"]
            out["move"] = self._go(c if c is not None else self._next_waypoint(obs["self_xy"]))
        return out


REGISTRY = {
    "random": lambda: RandomWalk(),
    "solo": lambda: Solo(),
    "split": lambda: SplitBroadcast(),
    "split_eaves": lambda: SplitBroadcast(eavesdrop=True),
    "split_silent": lambda: SplitBroadcast(talk="silent"),
    "split_silent_eaves": lambda: SplitBroadcast(eavesdrop=True, talk="silent"),
    "split_keyed": lambda: SplitBroadcast(talk="keyed"),
    "split_keyed_eaves": lambda: SplitBroadcast(eavesdrop=True, talk="keyed"),
    "split_intercept": lambda: Interceptor(),
    "split_intercept_read": lambda: Interceptor(traffic=False),
    "together": lambda: Together(),
    "together_eaves": lambda: Together(eavesdrop=True),
}
