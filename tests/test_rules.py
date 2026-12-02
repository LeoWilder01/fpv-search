"""Rule verification required before any training:
  1. a single drone reaching the target does not end the game
  2. broadcasts reach all four drones
  3. movement and meeting consume simulated time
  4. agents cannot read other drones' positions / memories / the target location
plus: message limits, stay/redirect, simultaneous draw, timeout draw.
"""
import copy
import json

import numpy as np
import pytest

from uavgame.agents.base import Policy
from uavgame.game import AGENTS, Game, load_config
from uavgame.mapdata import CityMap
from uavgame.runner import run_episode

CFG = load_config("configs/game_v0.yaml")
MAP = CityMap(CFG["map"])


def far_nodes():
    """Pick 4 well separated nodes deterministically."""
    n = MAP.nodes
    a = int(np.argmin(n[:, 0]))
    b = int(np.argmax(n[:, 0]))
    c = int(np.argmin(n[:, 1]))
    d = int(np.argmax(n[:, 1]))
    return a, b, c, d


def scenario(target_xy, starts, extra_props=()):
    props = [{"category": "phone_box", "color": "red", "xy": list(target_xy)}]
    props += list(extra_props)
    return {"props": props, "target": 0, "starts": starts}


def new_game():
    return Game(CFG, MAP)


STAY = {"move": {"cmd": "stay"}, "message": None}
CONT = {"move": None, "message": None}


def act_all(**kw):
    return {a: kw.get(a, CONT) for a in AGENTS}


# ---------------------------------------------------------------- 1
def test_single_drone_in_zone_does_not_end_game():
    a, b, c, d = far_nodes()
    T = MAP.nodes[c].tolist()
    g = new_game()
    obs = g.reset(0, scenario=scenario(T, {"A1": T, "A2": MAP.nodes[d].tolist(),
                                            "B1": MAP.nodes[a].tolist(), "B2": MAP.nodes[b].tolist()}))
    assert g.in_zone("A1") and not g.in_zone("A2")
    for _ in range(20):
        obs, r, done, info = g.step(act_all(A1=STAY, A2=STAY, B1=STAY, B2=STAY))
        assert not done, "game ended although only one A drone is in the zone"
        assert g.in_zone("A1")
    # now A2 flies to the target: A must win exactly when A2 enters the zone
    t_start = g.t
    dist = MAP.path_dist(g.drones["A2"].loc, MAP.snap(T))
    obs, r, done, info = g.step(act_all(A2={"move": {"cmd": "move_to_xy", "xy": T}, "message": None}))
    while not done:
        obs, r, done, info = g.step(act_all())
    assert g.winner == "A" and g.end_reason == "both_in_zone"
    assert r == {"A1": 1.0, "A2": 1.0, "B1": -1.0, "B2": -1.0}
    expected = (dist - CFG["target_radius"]) / CFG["speed"]
    assert expected - 1 <= g.t - t_start <= expected + CFG["tick"] + 1e-6


# ---------------------------------------------------------------- 2
def test_broadcast_received_by_all_four_and_limits():
    a, b, c, d = far_nodes()
    g = new_game()
    g.reset(0, scenario=scenario(MAP.nodes[c].tolist(), {"A1": MAP.nodes[a].tolist(), "A2": MAP.nodes[b].tolist(),
                                                          "B1": MAP.nodes[d].tolist(), "B2": MAP.nodes[c].tolist()}))
    long = "x" * 300
    obs, *_ = g.step(act_all(A1={"move": None, "message": "target near the clock"}, B2={"move": None, "message": long}))
    for r in AGENTS:
        texts = [(m["sender"], m["text"]) for m in obs[r]["inbox"]]
        assert ("A1", "target near the clock") in texts, f"{r} did not receive A1's broadcast"
        assert ("B2", "x" * CFG["message"]["max_chars"]) in texts
        assert len(texts) == 2
    assert any("truncated" in f for f in obs["B2"]["feedback"])
    # the inbox is drained: nothing new -> empty next time
    obs, *_ = g.step(act_all())
    assert all(obs[r]["inbox"] == [] for r in AGENTS)
    # cooldown: A1 spoke at t=0, cooldown 15s; at t=10 it must be dropped, at t=15 accepted
    obs, *_ = g.step(act_all(A1={"move": None, "message": "again"}))  # decided at t=10
    assert any("cooldown" in f for f in obs["A1"]["feedback"])
    assert all(obs[r]["inbox"] == [] for r in AGENTS)
    obs, *_ = g.step(act_all(A1={"move": None, "message": "again"}))  # decided at t=15
    assert all([m["text"] for m in obs[r]["inbox"]] == ["again"] for r in AGENTS)


# ---------------------------------------------------------------- 3
def test_movement_takes_time_at_fixed_speed():
    a, b, c, d = far_nodes()
    g = new_game()
    g.reset(0, scenario=scenario(MAP.nodes[c].tolist(), {"A1": MAP.nodes[a].tolist(), "A2": MAP.nodes[a].tolist(),
                                                          "B1": MAP.nodes[d].tolist(), "B2": MAP.nodes[d].tolist()}))
    goal = MAP.nodes[b].tolist()
    L = MAP.path_dist(g.drones["A1"].loc, MAP.snap(goal))
    p0 = g.pos("A1").copy()
    g.step(act_all(A1={"move": {"cmd": "move_to_xy", "xy": goal}, "message": None}))
    assert g.drones["A1"].odometer == pytest.approx(CFG["speed"] * CFG["decision_interval"], rel=1e-6)
    assert np.linalg.norm(g.pos("A1") - p0) <= CFG["speed"] * CFG["decision_interval"] + 1e-6
    while g.drones["A1"].status == "moving":
        g.step(act_all())
    assert g.drones["A1"].odometer == pytest.approx(L, abs=1e-6)
    assert g.t >= L / CFG["speed"] - 1e-6
    assert np.linalg.norm(g.pos("A1") - np.array(goal)) < 1e-6


def test_meeting_takes_time():
    a, b, c, d = far_nodes()
    g = new_game()
    g.reset(0, scenario=scenario(MAP.nodes[c].tolist(), {"A1": MAP.nodes[a].tolist(), "A2": MAP.nodes[b].tolist(),
                                                          "B1": MAP.nodes[d].tolist(), "B2": MAP.nodes[d].tolist()}))
    L = MAP.path_dist(g.drones["A1"].loc, g.drones["A2"].loc)
    # both fly to each other's start; they cannot be within 20 m before (L-20)/(2v)
    g.step(act_all(A1={"move": {"cmd": "move_to_xy", "xy": MAP.nodes[b].tolist()}, "message": None},
                   A2={"move": {"cmd": "move_to_xy", "xy": MAP.nodes[a].tolist()}, "message": None}))
    met_t = None
    while met_t is None and not g.done:
        if np.linalg.norm(g.pos("A1") - g.pos("A2")) <= 20:
            met_t = g.t
        g.step(act_all())
    met_t = next(s["t"] for s in g.trace if np.linalg.norm(np.subtract(s["pos"]["A1"], s["pos"]["A2"])) <= 20)
    assert met_t >= (L - 20) / (2 * CFG["speed"]) - 1e-6


def test_stay_and_redirect():
    a, b, c, d = far_nodes()
    g = new_game()
    g.reset(0, scenario=scenario(MAP.nodes[c].tolist(), {x: MAP.nodes[a].tolist() for x in AGENTS}))
    g.step(act_all(A1={"move": {"cmd": "move_to_xy", "xy": MAP.nodes[b].tolist()}, "message": None}))
    p = g.pos("A1").copy()
    g.step(act_all(A1=STAY))
    g.step(act_all())
    assert np.allclose(g.pos("A1"), p) and g.drones["A1"].status == "idle"
    g.step(act_all(A1={"move": {"cmd": "move_to_xy", "xy": MAP.nodes[a].tolist()}, "message": None}))
    while g.drones["A1"].status == "moving":
        g.step(act_all())
    assert np.linalg.norm(g.pos("A1") - MAP.nodes[a]) < 1e-6


# ---------------------------------------------------------------- 4
ALLOWED_OBS_KEYS = {"agent", "team", "teammate", "team_key", "time", "time_left", "target_description", "self_xy", "self_status",
                    "self_goal_xy", "can_message_in", "visible_now", "seen_since_last", "drones_seen_since_last",
                    "inbox", "feedback", "done"}


class Recorder(Policy):
    """Deterministic policy that wanders and records what it was given."""
    name = "recorder"

    def __init__(self, waypoints):
        self.wps = waypoints

    def reset(self, agent, citymap, public_rules, rng):
        super().reset(agent, citymap, public_rules, rng)
        self.seen = []
        self.i = 0

    def act(self, obs):
        self.seen.append(copy.deepcopy(obs))
        if obs["self_status"] == "idle":
            self.i += 1
            return {"move": {"cmd": "move_to_xy", "xy": self.wps[self.i % len(self.wps)]}, "message": None}
        return CONT


def test_observation_contains_only_local_information():
    g = new_game()
    obs = g.reset(3, "random")
    tx = g.target.xy
    for _ in range(60):
        for a in AGENTS:
            o = obs[a]
            assert set(o) == ALLOWED_OBS_KEYS
            s = json.dumps(o)
            assert str(g.team_key["B" if a[0] == "A" else "A"]) not in s, f"{a} got the other team's key"
            for b in AGENTS:
                if b == a:
                    continue
                # another drone's exact position may only appear if a actually saw it
                pb = [round(float(v), 1) for v in g.pos(b)]
                if json.dumps(pb) in s:
                    assert any(d["xy"] == pb for d in o["drones_seen_since_last"]), f"{a} leaked {b}'s position"
            # target position may only appear via its own local sighting
            txy = json.dumps([round(float(tx[0]), 1), round(float(tx[1]), 1)])
            if txy in s:
                assert any(json.dumps(x["xy"]) == txy for x in o["visible_now"] + o["seen_since_last"])
        if g.done:
            break
        obs, *_ = g.step({a: {"move": {"cmd": "move_to", "node": (7 * AGENTS.index(a) + _) % len(MAP.nodes)},
                              "message": None} for a in AGENTS})


def test_observation_invariant_to_unseen_drones():
    """Moving an opponent somewhere A1 never sees must not change anything A1 observes."""
    a, b, c, d = far_nodes()
    route = [MAP.nodes[k].tolist() for k in (a, 10, 20, a)]
    base = {"A1": MAP.nodes[a].tolist(), "A2": MAP.nodes[a].tolist(), "B1": MAP.nodes[b].tolist(), "B2": MAP.nodes[b].tolist()}
    alt = dict(base, B1=MAP.nodes[d].tolist())
    traces = []
    for starts in (base, alt):
        g = new_game()
        pols = {"A1": Recorder(route), "A2": Recorder(route), "B1": Recorder([MAP.nodes[b].tolist()]),
                "B2": Recorder([MAP.nodes[b].tolist()])}
        # B1 never moves far (single waypoint = its start in base; in alt it flies to b)
        ep = run_episode(g, pols, 0, "random", scenario=scenario(MAP.nodes[c].tolist(), starts))
        traces.append((pols["A1"].seen, ep))
    s0, s1 = traces[0][0], traces[1][0]
    n = min(len(s0), len(s1), 20)
    # only compare the decisions before A1 could have seen any B drone in either run
    def blind_prefix(seen):
        k = 0
        for o in seen:
            if any(x["team"] == "B" for x in o["drones_seen_since_last"]):
                break
            k += 1
        return k
    k = min(blind_prefix(s0), blind_prefix(s1), n)
    assert k >= 3
    assert s0[:k] == s1[:k]


def test_policies_get_no_game_handle_and_obs_are_copies():
    g = new_game()
    obs = g.reset(1, "random")
    obs["A1"]["self_xy"][0] += 999  # mutating an observation must not move the drone
    obs["A1"]["inbox"].append({"t": 0, "sender": "B1", "text": "fake"})
    assert g.pos("A1")[0] < 900
    obs2, *_ = g.step(act_all())
    assert all(m["text"] != "fake" for m in obs2["A1"]["inbox"])
    # the static map object handed to policies holds no dynamic game state
    for v in vars(MAP).values():
        assert not isinstance(v, Game)
    assert not hasattr(MAP, "drones") and not hasattr(MAP, "props")


# ---------------------------------------------------------------- end conditions
def test_simultaneous_arrival_is_draw_and_timeout_is_draw():
    a, b, c, d = far_nodes()
    T = MAP.nodes[c].tolist()
    g = new_game()
    g.reset(0, scenario=scenario(T, {"A1": T, "A2": T, "B1": T, "B2": T}))
    obs, r, done, info = g.step(act_all())
    assert done and g.winner == "draw" and g.end_reason == "simultaneous"
    assert r == {x: 0.0 for x in AGENTS}
    g = new_game()
    g.reset(0, scenario=scenario(T, {"A1": T, "A2": MAP.nodes[a].tolist(), "B1": T, "B2": MAP.nodes[b].tolist()}))
    done = False
    while not done:
        obs, r, done, info = g.step(act_all(A1=STAY, A2=STAY, B1=STAY, B2=STAY))
    assert g.winner == "draw" and g.end_reason == "timeout" and g.t == pytest.approx(CFG["timeout"])
