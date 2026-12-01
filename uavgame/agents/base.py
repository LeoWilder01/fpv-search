"""Policy interface.

A policy controls exactly one drone. It is constructed with *public* information only
(its own name, the static map, the target description, the public rules) and afterwards
only ever receives that drone's own observation dicts. It never gets a handle to the Game.
Whatever it remembers lives inside the policy object (private memory).
"""
from __future__ import annotations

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


def target_label(desc: str) -> str:
    return desc[2:] if desc.startswith("a ") else desc


def find_target(obs) -> list | None:
    lab = target_label(obs["target_description"])
    for s in obs["visible_now"] + obs["seen_since_last"]:
        if f"{s['color']} {s['category'].replace('_', ' ')}" == lab:
            return s["xy"]
    return None
