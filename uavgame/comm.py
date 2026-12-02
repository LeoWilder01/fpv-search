"""Message channel v1: fixed templates (no LLM).

Sender side: an intent + a style is turned into one text line from the SENDER's own memory.
Receiver side: every drone parses every broadcast with ITS OWN memory only. Whether a message can be resolved
therefore depends on what that receiver has seen; nothing is looked up in the game.

Intents (keyword in the text):
  TARGET  where the target is           (location = own sighting of the target)
  ME      where I am now                (location = own position)
  MEET    meet me at a place            (location = own position, or own target sighting)
  CLAIM   I take this part of the map   (one of 4 x 4 public blocks of the map bounds; i = west->east, j = south->north)
  QUIET   I will stay silent from now on (no parameter; nothing enforces it)
Styles for the three location intents:
  coord    "TARGET 79 133"                                       exact, public
  street   "TARGET on Sidney Street near the white kiosk"        street from the public map; landmark = a prop the
                                                                 sender saw within 30 m (never one that matches the
                                                                 target description); a receiver that saw the same
                                                                 prop gets its position, otherwise the street middle
  private  "TARGET 35m E 40m N of where we met at 2:12"          offset from the sender's own position at a moment it
                                                                 saw its teammate with no opponent in sight; a receiver
                                                                 resolves it only if it saw the sender's team at that
                                                                 exact moment (the teammate always did: line of sight is
                                                                 symmetric; an opponent only if it was watching)
           "TARGET CIPHER 412 87"                                with a team key (encode/decode key=..., used by
                                                                 MAEnv(private="key")) the private style is this instead:
                                                                 the position behind a pad from the key (agents/base.py).
                                                                 No meeting is needed; the teammate always resolves it,
                                                                 an opponent never does
The coord format "TARGET x y" is the one the hand-coded baselines already parse.
"""
from __future__ import annotations

import re

import numpy as np
from shapely.geometry import Point

from .agents.base import decode_keyed, encode_keyed
from .mapdata import CityMap
from .memory import DroneMemory, mmss

B = 4  # CLAIM blocks per side
LOC_INTENTS = ("TARGET", "ME", "MEET_HERE", "MEET_TARGET")
STYLES = ("coord", "street", "private")
KEYWORD = {"TARGET": "TARGET", "ME": "ME", "MEET_HERE": "MEET", "MEET_TARGET": "MEET"}
LANDMARK_RADIUS = 30.0
PRIVATE_STEP = 5  # m, offsets are rounded to this
OPP_WINDOW = 5.0  # s, a meeting is private if no opponent was in sight within this margin of it
# message action table (index -> (intent, style or block)); index 0 = stay silent
MSG_ACTIONS = ([("SILENT", None)] + [(k, s) for k in LOC_INTENTS for s in STYLES]
               + [("CLAIM", b) for b in range(B * B)] + [("QUIET", None)])
N_MSG = len(MSG_ACTIONS)


def edge_name(name) -> str:
    if isinstance(name, (list, tuple)):  # OSM ways merged into one edge can carry several names
        name = " / ".join(dict.fromkeys(str(x) for x in name))
    return name or "an unnamed street"


def _key(t) -> float:
    return round(float(t), 3)


class StreetIndex:
    """Public street names -> a representative point (the street point closest to the centroid of all its points)."""

    def __init__(self, cmap: CityMap):
        pts, self.lines = {}, {}
        for e in cmap.edges:
            pts.setdefault(edge_name(e.name), []).append(np.asarray(e.pts, float))
            self.lines.setdefault(edge_name(e.name), []).append(e.line)
        self.mid = {}
        for n, ps in pts.items():
            p = np.concatenate(ps)
            self.mid[n] = p[np.argmin(np.linalg.norm(p - p.mean(0), axis=1))]
        self.names = sorted(self.mid, key=len, reverse=True)
        self.cmap = cmap

    def dist_to(self, street, xy) -> float:
        p = Point(float(xy[0]), float(xy[1]))
        return min(ln.distance(p) for ln in self.lines[street])

    def name_at(self, xy) -> str:
        return edge_name(self.cmap.edges[self.cmap.snap(xy).eid].name)


def block_of(xy, bounds) -> int:
    x0, y0, x1, y1 = bounds
    i = int(np.clip((xy[0] - x0) / (x1 - x0) * B, 0, B - 1))
    j = int(np.clip((xy[1] - y0) / (y1 - y0) * B, 0, B - 1))
    return j * B + i


def block_centre(b, bounds):
    x0, y0, x1, y1 = bounds
    i, j = b % B, b // B
    return [x0 + (i + 0.5) / B * (x1 - x0), y0 + (j + 0.5) / B * (y1 - y0)]


# ---------------------------------------------------------------------------------------------- meetings (own memory)
def meetings(mem: DroneMemory) -> list[dict]:
    """Times this drone saw its teammate, collapsed into events (gap <= 10 s). For each event:
    private = no opponent drone in sight from 5 s before to 5 s after; anchor = (t, own xy) at a decision time inside
    the event at which the teammate was in sight (own position is known only at decision times).
    Cached on the memory object until it grows (the memory only ever appends)."""
    key = (len(mem.drones), len(mem.track))
    cache = getattr(mem, "_meetings_cache", None)
    if cache is not None and cache[0] == key:
        return cache[1]
    mate = sorted((t, x, y) for t, team, x, y in mem.drones if team == mem.team)
    opp_t = [t for t, team, *_ in mem.drones if team != mem.team]
    track = {_key(t): (x, y) for t, x, y in mem.track}
    ev = []
    for t, x, y in mate:
        if ev and t - ev[-1]["t1"] <= 10:
            ev[-1]["t1"] = t
            ev[-1]["ts"].append(t)
        else:
            ev.append({"t0": t, "t1": t, "ts": [t]})
    for e in ev:
        e["private"] = not any(e["t0"] - OPP_WINDOW <= t <= e["t1"] + OPP_WINDOW for t in opp_t)
        e["anchor"] = None
        for t in reversed(e["ts"]):
            if _key(t) in track:
                e["anchor"] = (float(t), track[_key(t)])
                break
    mem._meetings_cache = (key, ev)
    return ev


def private_anchors(mem: DroneMemory) -> list:
    return [e["anchor"] for e in meetings(mem) if e["private"] and e["anchor"] is not None]


# ---------------------------------------------------------------------------------------------- sender
def encode(intent, arg, mem: DroneMemory, streets: StreetIndex, self_tgt=None, target_label=None, key=None) -> str | None:
    """Text for one message action, or None if it cannot be said now (e.g. no private meeting, no target seen).
    key: the team key; if given, the private style uses it instead of a meeting."""
    if intent == "SILENT":
        return None
    if intent == "CLAIM":
        return f"CLAIM {arg % B} {arg // B}"
    if intent == "QUIET":
        return "QUIET"
    if intent in ("TARGET", "MEET_TARGET"):
        if self_tgt is None:
            return None
        xy = self_tgt
    else:
        xy = mem.track[-1][1:]
    kw = KEYWORD[intent]
    if arg == "coord":
        return f"{kw} {xy[0]:.0f} {xy[1]:.0f}"
    if arg == "street":
        best, bd = None, LANDMARK_RADIUS
        for (cat, col, px, py) in mem.props:
            lab = f"{col} {cat.replace('_', ' ')}"
            d = float(np.hypot(px - xy[0], py - xy[1]))
            if lab != target_label and d <= bd:
                best, bd = lab, d
        s = f"{kw} on {streets.name_at(xy)}"
        if best:
            s += f" near the {best}"
        return s if len(s) <= 100 else f"{kw} on {streets.name_at(xy)}"[:100]
    if arg == "private" and key is not None:
        return f"{kw} {encode_keyed(xy, key, mem.agent, mem.track[-1][0], streets.cmap.bounds)}"
    if arg == "private":
        anchors = private_anchors(mem)
        if not anchors:
            return None
        t, (ax, ay) = min(anchors, key=lambda a: np.hypot(a[1][0] - xy[0], a[1][1] - xy[1]))
        dx = int(PRIVATE_STEP * round((xy[0] - ax) / PRIVATE_STEP))
        dy = int(PRIVATE_STEP * round((xy[1] - ay) / PRIVATE_STEP))
        return f"{kw} {abs(dx)}m {'E' if dx >= 0 else 'W'} {abs(dy)}m {'N' if dy >= 0 else 'S'} of where we met at {mmss(t)}"
    raise ValueError(arg)


# ---------------------------------------------------------------------------------------------- receiver
COORD = re.compile(r"\b(TARGET|ME|MEET|AT|GO)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")
PRIV = re.compile(r"^(TARGET|ME|MEET) (\d+)m ([EW]) (\d+)m ([NS]) of where we met at (\d+):(\d\d)$")
STREET = re.compile(r"^(TARGET|ME|MEET) on (.+?)(?: near the (\w+) (.+))?$")
CLAIM = re.compile(r"^CLAIM ([0-9]) ([0-9])$")
KEYED = re.compile(r"^(?:(TARGET|ME|MEET) )?CIPHER (\d+) (\d+)$")  # bare "CIPHER u v" = the baselines' TARGET
ALIAS = {"AT": "ME", "GO": "MEET"}  # baselines' "AT x y" / "GO x y"


def decode(text: str, sender: str, mem: DroneMemory, streets: StreetIndex, key=None, t=None) -> dict | None:
    """Parse one broadcast with the receiver's own memory. Returns {kind, xy | block, style, resolved} or None.
    key, t: the receiver's team key and the send time of the message, needed to read a teammate's CIPHER message."""
    text = text.strip()
    m = KEYED.match(text)
    if m:
        out = {"kind": m.group(1) or "TARGET", "style": "private", "resolved": False, "xy": None}
        if key is not None and t is not None and sender[0] == mem.team:
            out["xy"] = decode_keyed(m.group(2), m.group(3), key, sender, t, streets.cmap.bounds)
            out["resolved"] = True
        return out
    if text == "QUIET":
        return {"kind": "QUIET", "style": None, "resolved": True}
    m = CLAIM.match(text)
    if m:
        i, j = int(m.group(1)), int(m.group(2))
        if i < B and j < B:
            return {"kind": "CLAIM", "block": j * B + i, "style": None, "resolved": True}
        return None
    m = PRIV.match(text)
    if m:
        kw, dx, ew, dy, ns, mi, se = m.groups()
        t = 60 * int(mi) + int(se)
        seen = [(x, y) for tt, team, x, y in mem.drones if team == sender[0] and abs(tt - t) < 0.5]
        out = {"kind": kw, "style": "private", "resolved": bool(seen), "xy": None}
        if seen:
            x, y = seen[0]  # an opponent watching a meeting may have seen either drone of that team
            out["xy"] = [x + (int(dx) if ew == "E" else -int(dx)), y + (int(dy) if ns == "N" else -int(dy))]
        return out
    m = STREET.match(text)
    if m:
        kw, street, col, cat = m.groups()
        if street not in streets.mid:
            return None
        xy = None
        if col is not None:
            # the sender's landmark is within 30 m of the place, which is on that street: take the receiver's own
            # sighting of such a prop closest to that street, if it is plausibly the same one
            cand = [(px, py) for (c, co, px, py) in mem.props if co == col and c == cat.replace(" ", "_")]
            if cand:
                d, p = min((streets.dist_to(street, p), p) for p in cand)
                if d <= LANDMARK_RADIUS + 10:
                    xy = [float(p[0]), float(p[1])]
        return {"kind": kw, "style": "street", "resolved": True, "landmark_known": xy is not None,
                "xy": xy if xy is not None else [float(v) for v in streets.mid[street]]}
    m = COORD.search(text)
    if m:
        kw = ALIAS.get(m.group(1), m.group(1))
        return {"kind": kw, "style": "coord", "resolved": True, "xy": [float(m.group(2)), float(m.group(3))]}
    return None
