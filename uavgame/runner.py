"""Episode runner, logging and metrics.

The runner is the only place that touches both the Game and the policies; it passes each
policy nothing but its own observation dict (deep-copied by the Game).
"""
from __future__ import annotations

import gzip
import json
import os
import time

import numpy as np

from .agents.base import public_rules
from .game import AGENTS, TEAMS, Game

MEET_DIST = 20.0     # m: teammates this close count as "co-located"
MEET_MIN_DUR = 10.0  # s: ... for at least this long to count as a meeting event


def run_episode(game: Game, policies: dict, seed: int, start_mode: str, log_obs: bool = True, scenario=None):
    obs = game.reset(seed, start_mode, scenario=scenario)
    rules = public_rules(game.cfg)
    for a in AGENTS:
        policies[a].reset(a, game.map, rules, np.random.default_rng([seed, AGENTS.index(a)]))
    decisions = []
    t0 = time.time()
    done = False
    while not done:
        actions = {}
        for a in AGENTS:
            actions[a] = policies[a].act(obs[a])
        if log_obs:
            decisions.append({"t": game.t, "obs": obs, "actions": actions,
                              "extra": {a: getattr(policies[a], "last_extra", None) for a in AGENTS}})
        obs, rewards, done, info = game.step(actions)
    wall = time.time() - t0
    ep = {
        "seed": seed,
        "start_mode": start_mode,
        "map": game.map.name,
        "policies": {a: getattr(policies[a], "name", type(policies[a]).__name__) for a in AGENTS},
        "scenario": game.scenario_dict(),
        "result": {"winner": game.winner, "end_reason": game.end_reason, "t_end": game.t, "rewards": rewards},
        "messages": game.messages,
        "trace": game.trace,
        "decisions": decisions,
        "wall_time_s": wall,
    }
    ep["metrics"] = episode_metrics(ep, game.cfg)
    return ep


def _meet_events(trace, a, b):
    events, start = [], None
    for st in trace:
        d = float(np.linalg.norm(np.subtract(st["pos"][a], st["pos"][b])))
        if d <= MEET_DIST and start is None:
            start = st["t"]
        if (d > MEET_DIST) and start is not None:
            if st["t"] - start >= MEET_MIN_DUR:
                events.append([start, st["t"]])
            start = None
    if start is not None and trace[-1]["t"] - start >= MEET_MIN_DUR:
        events.append([start, trace[-1]["t"]])
    return events


def episode_metrics(ep, cfg):
    tr = ep["trace"]
    m = {"winner": ep["result"]["winner"], "t_end": ep["result"]["t_end"], "end_reason": ep["result"]["end_reason"]}
    for k, (a, b) in TEAMS.items():
        msgs = [x for x in ep["messages"] if x["sender"] in (a, b)]
        ev = _meet_events(tr, a, b)
        # meetings that happen *after* they were apart (excludes just starting together)
        m[k] = {
            "n_messages": len(msgs),
            "n_chars": sum(len(x["text"]) for x in msgs),
            "meet_events": ev,
            "n_meet_events": len(ev),
            "frac_time_together": float(np.mean([np.linalg.norm(np.subtract(s["pos"][a], s["pos"][b])) <= MEET_DIST for s in tr])),
            "first_in_zone": {x: next((s["t"] for s in tr if s["in_zone"][x]), None) for x in (a, b)},
        }
    # path length per drone
    for a in AGENTS:
        p = np.array([s["pos"][a] for s in tr])
        m.setdefault("odometer", {})[a] = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    return m


def save_episode(ep, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(ep, f, default=_np_default)


def load_episode(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def _np_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
