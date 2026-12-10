"""split_intercept: what the stronger listener can and cannot get out of the opponents' broadcasts."""
import numpy as np

from uavgame.agents.base import encode_keyed, public_rules
from uavgame.agents.baselines import LEAD_STREET, REGISTRY
from uavgame.comm import StreetIndex
from uavgame.game import load_config
from uavgame.mapdata import CityMap

CFG = load_config("configs/game_v0.yaml")
MAP = CityMap(CFG["map"])
STREETS = StreetIndex(MAP)


def drone(name="B1", kind="split_intercept"):
    p = REGISTRY[kind]()
    p.reset(name, MAP, public_rules(CFG), np.random.default_rng(0))
    return p


def obs(t, xy, inbox=(), drones=(), props=()):
    return {"time": t, "self_xy": list(xy), "self_status": "idle", "can_message_in": 0.0, "team_key": 7,
            "target_description": "a red phone box", "visible_now": list(props), "seen_since_last": [],
            "drones_seen_since_last": list(drones), "inbox": [dict(m) for m in inbox]}


def msg(t, text, sender="A1"):
    return {"t": t, "sender": sender, "text": text}


def a_street():
    """a named street with at least three waypoints on it"""
    p = drone()
    for name in STREETS.names:
        if name != "an unnamed street" and p._street_mask(name).sum() >= 3:
            return name
    raise AssertionError("no named street")


def test_street_message_becomes_a_search_of_that_street():
    p, street = drone(), a_street()
    start = MAP.nodes[0].tolist()
    out = p.act(obs(10.0, start, [msg(5.0, f"TARGET on {street}")]))
    assert p.target_xy is None and p.lead["kind"] == "street"
    on = p.waypoints[p.lead["mask"]]
    assert all(STREETS.dist_to(street, w) <= LEAD_STREET for w in on)
    assert out["move"]["cmd"] == "move_to_xy"
    assert min(np.linalg.norm(on - np.asarray(out["move"]["xy"])[None], axis=1)) < 1e-6  # it heads for that street


def test_street_message_with_a_landmark_it_has_seen_goes_to_the_landmark():
    p, street = drone(), a_street()
    spot = p.waypoints[p._street_mask(street)][0].tolist()
    kiosk = {"category": "kiosk", "color": "white", "xy": spot, "dist": 5.0}
    p.act(obs(5.0, spot, props=[kiosk]))
    out = p.act(obs(10.0, MAP.nodes[0].tolist(), [msg(6.0, f"TARGET on {street} near the white kiosk")]))
    assert p.lead["kind"] == "street" and out["move"]["xy"] == spot


def test_cipher_gives_nothing_unless_an_opponent_was_located():
    text = "TARGET " + encode_keyed([100.0, 100.0], 12345, "A1", 20.0, MAP.bounds)
    home, seen_at, later = MAP.nodes[0].tolist(), MAP.nodes[5].tolist(), MAP.nodes[9].tolist()
    p = drone()
    p.act(obs(25.0, home, [msg(20.0, text)]))
    assert p.target_xy is None and p.lead is None  # the position stays hidden and there is nowhere to look
    out = p.act(obs(30.0, home, [msg(27.0, f"MEET {later[0]:.0f} {later[1]:.0f}", sender="A2")]))
    assert p.lead["kind"] == "traffic"  # ... until an opponent says where it is: they are gathering at the target
    assert np.linalg.norm(np.subtract(out["move"]["xy"], later)) < 1.0
    q = drone()
    q.act(obs(15.0, home, drones=[{"t": 12.0, "team": "A", "xy": seen_at}]))
    assert q.lead is None  # a sighting before any TARGET message is only remembered
    out = q.act(obs(25.0, home, [msg(20.0, text)]))
    assert q.target_xy is None and q.lead["kind"] == "traffic" and out["move"]["xy"] == seen_at
    r = drone(kind="split_intercept_read")
    r.act(obs(15.0, home, drones=[{"t": 12.0, "team": "A", "xy": seen_at}]))
    r.act(obs(25.0, home, [msg(20.0, text)]))
    assert r.lead is None


def test_meet_messages_are_not_followed_before_a_target_message():
    p = drone()
    p.act(obs(15.0, MAP.nodes[0].tolist(), [msg(12.0, "MEET 100 100")]))
    assert p.lead is None and p.opp_at == (12.0, [100.0, 100.0])


def test_private_message_is_read_only_by_a_drone_that_watched_the_meeting():
    text = "TARGET 35m E 40m N of where we met at 0:10"
    p = drone()
    p.act(obs(25.0, MAP.nodes[0].tolist(), [msg(20.0, text)]))
    assert p.target_xy is None
    q = drone()
    q.act(obs(15.0, MAP.nodes[0].tolist(), drones=[{"t": 10.0, "team": "A", "xy": [200.0, 300.0]}]))
    q.act(obs(25.0, MAP.nodes[0].tolist(), [msg(20.0, text)]))
    assert q.target_xy == [235.0, 340.0] and q.target_from == "opp" and q.opp_how == "private"


def test_own_team_messages_are_not_leads_and_leads_expire():
    p, street = drone(), a_street()
    p.act(obs(10.0, MAP.nodes[0].tolist(), [msg(5.0, f"TARGET on {street}", sender="B2")]))
    assert p.lead is None
    p.act(obs(15.0, MAP.nodes[0].tolist(), [msg(12.0, f"TARGET on {street}")]))
    assert p.lead["kind"] == "street"
    p.act(obs(400.0, MAP.nodes[0].tolist()))
    assert p.lead is None and (p.region == p.base_region).all()


def test_plain_coordinates_are_taken_like_split_eaves():
    p = drone()
    p.act(obs(10.0, MAP.nodes[0].tolist(), [msg(5.0, "TARGET 120 80")]))
    assert p.target_xy == [120.0, 80.0] and p.target_from == "opp" and p.opp_how == "coord"
