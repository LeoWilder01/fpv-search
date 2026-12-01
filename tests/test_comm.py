"""Message channel v1 (uavgame/comm.py, uavgame/rl_env_v1.py): templates + receiver-side parsing from own memory.

  - coord messages are exact for everyone and stay readable by the hand-coded baselines
  - a private message is resolved by the teammate (within rounding) and by an opponent ONLY if that opponent's own
    memory has a sighting of the sender's team at the referenced moment
  - a meeting with an opponent in sight is not private; private styles are masked until a private meeting exists
  - street style: a receiver that saw the landmark gets its position, otherwise the public street middle
  - every text fits the 100-character limit
"""
import numpy as np
import pytest

from uavgame import rl_env_v1 as E
from uavgame.agents.base import parse_msgs
from uavgame.comm import MSG_ACTIONS, StreetIndex, decode, encode, meetings, private_anchors
from uavgame.game import AGENTS, load_config
from uavgame.mapdata import CityMap
from uavgame.memory import DroneMemory

CFG = load_config("configs/game_v0.yaml")
MAP = CityMap(CFG["map"])
STREETS = StreetIndex(MAP)


def mem_with(agent, track=(), drones=(), props=()):
    m = DroneMemory(agent, MAP)
    m.track = list(track)
    m.drones = list(drones)
    m.props = {p: 0.0 for p in props}
    return m


def test_coord_exact_and_baseline_compatible():
    m = mem_with("A1", track=[(10.0, 5.0, 7.0)])
    s = encode("TARGET", "coord", m, STREETS, self_tgt=[79.3, 132.8])
    assert s == "TARGET 79 133"
    assert parse_msgs([{"t": 0, "sender": "A1", "text": s}], kind="TARGET")[0]["xy"] == [79.0, 133.0]
    p = decode(s, "A1", mem_with("B1"), STREETS)
    assert p["kind"] == "TARGET" and p["xy"] == [79.0, 133.0]
    assert decode("AT 3 4", "A2", mem_with("A1"), STREETS)["kind"] == "ME"  # baseline format


def test_private_needs_private_meeting():
    # A1 saw its teammate at t=20 (a decision time) with nobody else around -> one private anchor
    a1 = mem_with("A1", track=[(15.0, 0.0, 0.0), (20.0, 100.0, 50.0)], drones=[(20.0, "A", 120.0, 60.0)])
    assert private_anchors(a1) == [(20.0, (100.0, 50.0))]
    s = encode("TARGET", "private", a1, STREETS, self_tgt=[137.0, 8.0])
    assert s == "TARGET 35m E 40m S of where we met at 0:20"
    # teammate saw A1 at that moment (symmetric line of sight) -> exact
    a2 = mem_with("A2", drones=[(20.0, "A", 100.0, 50.0)])
    p = decode(s, "A1", a2, STREETS)
    assert p["resolved"] and p["xy"] == [135.0, 10.0]
    # an opponent that did not see team A at 0:20 cannot resolve it, even if it saw them at other times
    b1 = mem_with("B1", drones=[(25.0, "A", 100.0, 50.0)])
    assert decode(s, "A1", b1, STREETS)["resolved"] is False
    # an opponent watching the meeting can
    b2 = mem_with("B2", drones=[(20.0, "A", 120.0, 60.0)])
    assert decode(s, "A1", b2, STREETS)["resolved"] is True


def test_meeting_with_opponent_in_sight_is_not_private():
    a1 = mem_with("A1", track=[(20.0, 100.0, 50.0)], drones=[(20.0, "A", 120.0, 60.0), (23.0, "B", 90.0, 40.0)])
    ev = meetings(a1)
    assert len(ev) == 1 and ev[0]["private"] is False
    assert encode("TARGET", "private", a1, STREETS, self_tgt=[0.0, 0.0]) is None


def test_street_landmark_or_street_middle():
    e = MAP.edges[0]
    xy = [float(v) for v in e.point(e.length / 2)]
    street = STREETS.name_at(xy)
    lm = ("kiosk", "white", xy[0] + 5.0, xy[1])
    a1 = mem_with("A1", track=[(5.0, *xy)], props=[lm])
    s = encode("ME", "street", a1, STREETS, target_label="red phone box")
    assert s == f"ME on {street} near the white kiosk"
    knows = decode(s, "A1", mem_with("A2", props=[lm]), STREETS)
    assert knows["landmark_known"] and knows["xy"] == [lm[2], lm[3]]
    blind = decode(s, "A1", mem_with("B1"), STREETS)
    assert not blind["landmark_known"] and np.allclose(blind["xy"], STREETS.mid[street])
    # the target itself is never used as the landmark
    a1t = mem_with("A1", track=[(5.0, *xy)], props=[("phone_box", "red", xy[0] + 1, xy[1])])
    assert encode("ME", "street", a1t, STREETS, target_label="red phone box") == f"ME on {street}"


def test_claim_quiet_roundtrip():
    m = mem_with("A1", track=[(0.0, 0.0, 0.0)])
    for b in range(16):
        assert decode(encode("CLAIM", b, m, STREETS), "A1", mem_with("B1"), STREETS)["block"] == b
    assert decode(encode("QUIET", None, m, STREETS), "A1", mem_with("B1"), STREETS)["kind"] == "QUIET"
    assert decode("hello there", "A1", mem_with("B1"), STREETS) is None


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_episodes(seed):
    """Random (mask-respecting) play that talks a lot and often moves to the teammate's reported position."""
    rng = np.random.default_rng(seed)
    env = E.MAEnv(CFG, MAP)
    obs, masks = env.reset(seed, "random")
    for a in AGENTS:  # no private meeting at the start
        assert not any(masks[a][1][i] for i, (k, s) in enumerate(MSG_ACTIONS) if s == "private")
        assert obs[a].shape == (E.OBS_DIM,)
    sent, done = {}, False
    while not done:
        acts = {}
        for a in AGENTS:
            mm, sm = masks[a]
            mv = E.MOVE_MATE_ME if mm[E.MOVE_MATE_ME] and rng.random() < 0.7 else int(rng.choice(np.flatnonzero(mm)))
            ok = np.flatnonzero(sm[1:]) + 1
            msg = int(rng.choice(ok)) if len(ok) and rng.random() < 0.4 else 0
            acts[a] = (mv, msg)
            if msg:
                f = env.feat[a]
                k, s = MSG_ACTIONS[msg]
                assert f._texts[msg] is not None and len(f._texts[msg]) <= 100
                xy = f.self_tgt if k in ("TARGET", "MEET_TARGET") else f.mem.track[-1][1:]
                sent[(round(env.game.t, 3), a)] = (s, xy)
        _, done, _ = env.step(acts)
        if not done:
            obs, masks = env.observe()
    n_priv = 0
    for r in AGENTS:
        for t, snd, text, p in env.feat[r].decoded:
            s, xy = sent[(round(t, 3), snd)]
            if s == "coord":
                assert np.hypot(p["xy"][0] - xy[0], p["xy"][1] - xy[1]) < 1.0
            if s == "private":
                n_priv += 1
                tt = int(text.split(" at ")[-1].split(":")[0]) * 60 + int(text.split(":")[-1])
                saw = any(team == snd[0] and abs(t0 - tt) < 0.5 for t0, team, *_ in env.feat[r].mem.drones)
                assert p["resolved"] == saw
                if snd[0] == r[0]:
                    assert p["resolved"] and np.hypot(p["xy"][0] - xy[0], p["xy"][1] - xy[1]) <= 2.5 * 2 ** 0.5 + 0.2  # offsets rounded to 5 m, positions to 0.1 m
    assert n_priv > 0, "no private message was exercised"
