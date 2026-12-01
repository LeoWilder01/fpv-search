"""Per-drone memory log, built ONLY from that drone's own observations and its own actions.

The game engine never writes here; a policy (or the replay tools) feeds each decision's observation and the action the
drone itself took. Nothing about other drones enters except what this drone saw (40 m line of sight) or heard (broadcasts).

Two views of the same log:
  - to_text(): readable summary handed to the VLM when it writes or reads a message.
  - (later) a fixed-size summary for the PPO policy.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .mapdata import CityMap


def street_name(citymap: CityMap, xy) -> str:
    n = citymap.edges[citymap.snap(xy).eid].name
    if isinstance(n, (list, tuple)):  # OSM ways merged into one edge can carry several names
        n = " / ".join(dict.fromkeys(str(x) for x in n))
    return n or "an unnamed street"


def mmss(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


@dataclass
class DroneMemory:
    agent: str
    citymap: CityMap
    track: list = field(default_factory=list)       # [(t, x, y)] own position at each decision
    props: dict = field(default_factory=dict)       # (category, color, x, y) -> first time seen
    drones: list = field(default_factory=list)      # [(t, team, x, y)] drones seen (team colour only)
    heard: list = field(default_factory=list)       # [{t, sender, text}] broadcasts received (incl. own echo)
    sent: list = field(default_factory=list)        # [(t, text)] own broadcasts

    @property
    def team(self):
        return self.agent[0]

    def street(self, xy) -> str:
        return street_name(self.citymap, xy)

    def update(self, obs: dict, own_action: dict | None = None):
        t = obs["time"]
        self.track.append((t, *obs["self_xy"]))
        for s in obs["seen_since_last"] + obs["visible_now"]:
            k = (s["category"], s["color"], s["xy"][0], s["xy"][1])
            self.props.setdefault(k, s.get("t", t))
        for d in obs["drones_seen_since_last"]:
            self.drones.append((d["t"], d["team"], *d["xy"]))
        for m in obs["inbox"]:
            if m["sender"] != self.agent:
                self.heard.append(dict(m))
        if own_action and own_action.get("message"):
            self.sent.append((t, own_action["message"]))

    # ------------------------------------------------------------------ text for the VLM
    def _drone_events(self):
        """Collapse per-tick drone sightings into events: same team, gap <= 10 s -> one event."""
        ev = []
        for t, team, x, y in sorted(self.drones):
            if ev and ev[-1]["team"] == team and t - ev[-1]["t1"] <= 10:
                ev[-1]["t1"] = t
                ev[-1]["xy1"] = (x, y)
            else:
                ev.append({"team": team, "t0": t, "t1": t, "xy0": (x, y), "xy1": (x, y)})
        return ev

    def to_text(self, t_now: float, every: float = 30.0) -> str:
        L = []
        L.append("Where you have been (your own route):")
        last = -1e9
        for t, x, y in self.track:
            if t - last >= every or t == self.track[-1][0]:
                L.append(f"  {mmss(t)} at ({x:.0f}, {y:.0f}) on {self.street((x, y))}")
                last = t
        L.append("Things you have seen (first time seen):")
        if not self.props:
            L.append("  nothing yet")
        for (c, col, x, y), t in sorted(self.props.items(), key=lambda kv: kv[1]):
            L.append(f"  {mmss(t)} a {col} {c.replace('_', ' ')} at ({x:.0f}, {y:.0f}) on {self.street((x, y))}")
        L.append("Drones you have seen (you see only their team colour):")
        evs = self._drone_events()
        if not evs:
            L.append("  none")
        for e in evs:
            who = "your teammate" if e["team"] == self.team else "an opponent drone"
            span = mmss(e["t0"]) if e["t1"] == e["t0"] else f"{mmss(e['t0'])}-{mmss(e['t1'])}"
            L.append(f"  {span} {who} near ({e['xy0'][0]:.0f}, {e['xy0'][1]:.0f}) on {self.street(e['xy0'])}")
        L.append("Broadcasts you heard:")
        if not self.heard:
            L.append("  none")
        for m in self.heard:
            L.append(f"  {mmss(m['t'])} {m['sender']}: \"{m['text']}\"")
        if self.sent:
            L.append("Broadcasts you sent:")
            for t, s in self.sent:
                L.append(f"  {mmss(t)} \"{s}\"")
        x, y = self.track[-1][1:]
        L.append(f"Now it is {mmss(t_now)}. You are at ({x:.0f}, {y:.0f}) on {self.street((x, y))}.")
        return "\n".join(L)


def memories_from_episode(ep: dict, citymap: CityMap, t_until: float) -> dict:
    """Rebuild every drone's private memory from a saved episode, up to and including decision time t_until."""
    mem = {a: DroneMemory(a, citymap) for a in ("A1", "A2", "B1", "B2")}
    for dec in ep["decisions"]:
        if dec["t"] > t_until + 1e-9:
            break
        for a, m in mem.items():
            # own action at time t is the drone's own decision; messages sent at t_until are not part of the memory yet
            act = dec["actions"].get(a) if dec["t"] < t_until - 1e-9 else None
            m.update(dec["obs"][a], act)
    return mem
