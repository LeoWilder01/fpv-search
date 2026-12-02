"""Policy interface.

A policy controls exactly one drone. It is constructed with *public* information only
(its own name, the static map, the target description, the public rules) and afterwards
only ever receives that drone's own observation dicts. It never gets a handle to the Game.
Whatever it remembers lives inside the policy object (private memory).
"""
from __future__ import annotations

import math
import re

import numpy as np

from ..mapdata import CityMap


class Policy:
    name = "base"

    def reset(self, agent: str, citymap: CityMap, public_rules: dict, rng: np.random.Generator):
        self.agent = agent
        self.team = agent[0]
        self.teammate = agent[0] + ("2" if agent[1] == "1" else "1")
        self.map = citymap  # static map only (graph, buildings, named POIs); holds no dynamic state
        self.rules = public_rules
        self.rng = rng

    def act(self, obs: dict) -> dict:
        """Return {"move": {"cmd": "move_to"|"move_to_xy"|"stay"|"continue", ...}, "message": str|None}."""
        raise NotImplementedError


def public_rules(cfg: dict) -> dict:
    keys = ["speed", "tick", "decision_interval", "timeout", "vision_radius", "target_radius", "message", "teams"]
    return {k: cfg[k] for k in keys}


# ---- small helpers shared by hand-coded baselines (they parse their own message format) ----
COORD_RE = re.compile(r"(TARGET|AT|GO)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")


def parse_msgs(inbox, kind=None, sender=None):
    out = []
    for m in inbox:
        if sender is not None and m["sender"] != sender:
            continue
        for k, x, y in COORD_RE.findall(m["text"]):
            if kind is None or k == kind:
                out.append({"t": m["t"], "sender": m["sender"], "kind": k, "xy": [float(x), float(y)]})
    return out


# ---- keyed coordinates: "CIPHER u v" hides a position behind the team's private key (obs["team_key"]) ----
# u, v are the rounded map coordinates shifted by a pad (mod the map size). The pad comes from the team key, the
# sender's name and the send time (both are public parts of every message), so every message has its own pad and
# the receiver can rebuild it. Without the key every position of the map is equally likely for a given "CIPHER u v".
CIPHER_RE = re.compile(r"^(?:TARGET )?CIPHER (\d+) (\d+)$")
_NAMES = ("A1", "A2", "B1", "B2")
_MARGIN = 100  # m around the map bounds (bounds are those of the street nodes; curved streets can lie outside)


def _pad(team_key: int, sender: str, t: float, bounds):
    x0, y0, x1, y1 = bounds
    ox, oy = math.floor(x0) - _MARGIN, math.floor(y0) - _MARGIN
    w, h = math.ceil(x1) + _MARGIN - ox + 1, math.ceil(y1) + _MARGIN - oy + 1
    r = np.random.default_rng([int(team_key), _NAMES.index(sender), int(round(float(t) * 100))])
    return ox, oy, w, h, int(r.integers(w)), int(r.integers(h))


def encode_keyed(xy, team_key: int, sender: str, t: float, bounds) -> str:
    """t: the time the message is sent (the sender's current observation time)."""
    ox, oy, w, h, kx, ky = _pad(team_key, sender, t, bounds)
    return f"CIPHER {(round(xy[0]) - ox + kx) % w} {(round(xy[1]) - oy + ky) % h}"


def decode_keyed(u: int, v: int, team_key: int, sender: str, t: float, bounds) -> list:
    ox, oy, w, h, kx, ky = _pad(team_key, sender, t, bounds)
    return [float((int(u) - kx) % w + ox), float((int(v) - ky) % h + oy)]


def parse_keyed(inbox, team_key: int, bounds, sender: str):
    """Target positions in `sender`'s CIPHER messages, decoded with `team_key` (only meaningful for the sender's team)."""
    out = []
    for m in inbox:
        if m["sender"] != sender:
            continue
        c = CIPHER_RE.match(m["text"].strip())
        if c:
            out.append({"t": m["t"], "sender": sender, "kind": "TARGET",
                        "xy": decode_keyed(c.group(1), c.group(2), team_key, sender, m["t"], bounds)})
    return out


def target_label(desc: str) -> str:
    return desc[2:] if desc.startswith("a ") else desc


def find_target(obs) -> list | None:
    lab = target_label(obs["target_description"])
    for s in obs["visible_now"] + obs["seen_since_last"]:
        if f"{s['color']} {s['category'].replace('_', ' ')}" == lab:
            return s["xy"]
    return None
