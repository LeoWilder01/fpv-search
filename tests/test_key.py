"""Team key and keyed ("CIPHER u v") target announcements."""
import numpy as np

from uavgame.agents.base import encode_keyed, parse_keyed
from uavgame.agents.baselines import REGISTRY
from uavgame.game import AGENTS, Game, load_config, teammate_of
from uavgame.mapdata import CityMap
from uavgame.runner import run_episode

CFG = load_config("configs/game_v0.yaml")
MAP = CityMap(CFG["map"])


def test_key_is_shared_by_the_team_only():
    g = Game(CFG, MAP)
    obs = g.reset(3, "random")
    assert obs["A1"]["team_key"] == obs["A2"]["team_key"]
    assert obs["B1"]["team_key"] == obs["B2"]["team_key"]
    assert obs["A1"]["team_key"] != obs["B1"]["team_key"]
    assert Game(CFG, MAP).reset(3, "random")["A1"]["team_key"] == obs["A1"]["team_key"]  # deterministic per seed
    assert Game(CFG, MAP).reset(4, "random")["A1"]["team_key"] != obs["A1"]["team_key"]


def test_keyed_roundtrip_on_both_maps():
    for name in ("cambridge_center", "birmingham_center"):
        m = CityMap(name)
        g = Game(dict(CFG, map=name), m)
        for seed in range(20):
            obs = g.reset(seed, "random")
            key, other = obs["A1"]["team_key"], obs["B1"]["team_key"]
            for i, p in enumerate(g.props):
                for sender in ("A1", "A2"):
                    t = 5.0 * i
                    text = encode_keyed(p.xy, key, sender, t, m.bounds)
                    inbox = [{"t": t, "sender": sender, "text": text}]
                    assert parse_keyed(inbox, key, m.bounds, sender)[0]["xy"] == [round(p.xy[0]), round(p.xy[1])]
                    assert parse_keyed(inbox, other, m.bounds, sender)[0]["xy"] != [round(p.xy[0]), round(p.xy[1])]
                    assert parse_keyed(inbox, key, m.bounds, "A2" if sender == "A1" else "A1") == []  # not from them


def test_cipher_text_does_not_depend_on_the_position_without_the_key():
    """One-time pad: over random keys, the text for a fixed position is spread over the whole map."""
    us = []
    for k in range(400):
        _, u, v = encode_keyed([120.0, 340.0], int(np.random.default_rng(k).integers(1 << 62)), "A1", 30.0, MAP.bounds).split()
        us.append((int(u), int(v)))
    us = np.array(us)
    x0, y0, x1, y1 = MAP.bounds
    assert us[:, 0].std() > 0.2 * (x1 - x0) and us[:, 1].std() > 0.2 * (y1 - y0)
    assert len({tuple(r) for r in us}) > 390


def test_every_message_has_its_own_pad():
    """The same position sent twice (other time or other sender) gives unrelated texts, so two messages of a team
    do not give away how far apart their positions are."""
    key = 123456789
    texts = {encode_keyed([120.0, 340.0], key, s, t, MAP.bounds) for s in ("A1", "A2") for t in (0.0, 15.0, 30.0, 45.0)}
    assert len(texts) == 8


def _play(a_policy):
    """A1 starts on the target, everyone else far away; B eavesdrops."""
    n = MAP.nodes
    west, east, south, north = int(np.argmin(n[:, 0])), int(np.argmax(n[:, 0])), int(np.argmin(n[:, 1])), int(np.argmax(n[:, 1]))
    sc = {"props": [{"category": "phone_box", "color": "red", "xy": n[south].tolist()}], "target": 0,
          "starts": {"A1": n[south].tolist(), "A2": n[north].tolist(), "B1": n[west].tolist(), "B2": n[east].tolist()}}
    pols = {a: REGISTRY[a_policy if a[0] == "A" else "split_eaves"]() for a in AGENTS}
    ep = run_episode(Game(CFG, MAP), pols, 0, "random", log_obs=False, scenario=sc)
    return ep, pols, n[south]


def test_plain_announcement_is_used_by_the_eavesdroppers():
    ep, pols, target = _play("split")
    assert any(m["sender"] == "A1" and m["text"].startswith("TARGET ") for m in ep["messages"])
    assert pols["A2"].target_from == "mate"
    assert "opp" in (pols["B1"].target_from, pols["B2"].target_from)


def test_keyed_announcement_reaches_the_teammate_only():
    ep, pols, target = _play("split_keyed")
    a_msgs = [m["text"] for m in ep["messages"] if m["sender"][0] == "A"]
    assert a_msgs and all(t.startswith("CIPHER ") for t in a_msgs)
    assert pols["A2"].target_from == "mate"
    assert np.linalg.norm(np.subtract(pols["A2"].target_xy, target)) <= 1.0
    assert "opp" not in (pols["B1"].target_from, pols["B2"].target_from)
    assert ep["result"]["winner"] == "A"


def test_silent_team_sends_nothing():
    ep, pols, target = _play("split_silent")
    assert not [m for m in ep["messages"] if m["sender"][0] == "A"]
    assert pols["A2"].target_from in (None, "self")


# ---------------------------------------------------------------- learned agents: MAEnv(private="key")
def test_env_default_does_not_use_the_key():
    from uavgame import rl_env_v1 as E
    env = E.MAEnv(CFG, MAP)
    env.reset(0, "random")
    assert all(env.feat[a].key is None for a in AGENTS)
    assert E.env_kwargs({"commit_max": 60}) == {"commit_max": 60, "private": "meet"}  # checkpoints from before v5


def test_env_key_mode_private_is_available_at_once_and_for_the_team_only():
    """Random mask-respecting play: every private message is a CIPHER text that the teammate resolves to the rounded
    position and that no opponent resolves; private styles need no meeting."""
    from uavgame import rl_env_v1 as E
    from uavgame.comm import MSG_ACTIONS
    n_priv = 0
    for seed in (0, 1):
        rng = np.random.default_rng(seed)
        env = E.MAEnv(CFG, MAP, private="key")
        obs, masks = env.reset(seed, "random")
        for a in AGENTS:  # "ME" / "MEET here" can be said privately from the first decision; sizes are unchanged
            assert masks[a][1][MSG_ACTIONS.index(("ME", "private"))] and masks[a][1][MSG_ACTIONS.index(("MEET_HERE", "private"))]
            assert obs[a].shape == (E.OBS_DIM,) and masks[a][1].shape == (E.N_MSG,)
        sent, done = {}, False
        while not done:
            acts = {}
            for a in AGENTS:
                mm, sm = masks[a]
                f = env.feat[a]
                if f.self_tgt is not None:  # a target sighting can always be reported privately
                    assert sm[MSG_ACTIONS.index(("TARGET", "private"))] == (env.obs[a]["can_message_in"] <= 0)
                ok = np.flatnonzero(sm[1:]) + 1
                msg = int(rng.choice(ok)) if len(ok) and rng.random() < 0.4 else 0
                acts[a] = (int(rng.choice(np.flatnonzero(mm))), msg)
                if msg:
                    k, s = MSG_ACTIONS[msg]
                    xy = f.self_tgt if k in ("TARGET", "MEET_TARGET") else f.mem.track[-1][1:]
                    sent[(round(env.game.t, 3), a)] = (s, xy, f._texts[msg])
            _, done, _ = env.step(acts)
            if not done:
                obs, masks = env.observe()
        for r in AGENTS:
            for t, snd, text, p in env.feat[r].decoded:
                s, xy, said = sent[(round(t, 3), snd)]
                assert text == said
                if s != "private":
                    continue
                n_priv += 1
                assert " CIPHER " in text and len(text) <= 100 and p["style"] == "private"
                if snd[0] == r[0]:
                    assert p["resolved"] and p["xy"] == [round(xy[0]), round(xy[1])]
                else:
                    assert not p["resolved"] and p["xy"] is None
    assert n_priv > 20


def test_env_key_mode_opponents_cannot_follow_a_private_target():
    from uavgame import rl_env_v1 as E
    from uavgame.comm import MSG_ACTIONS
    i_priv, i_coord = MSG_ACTIONS.index(("TARGET", "private")), MSG_ACTIONS.index(("TARGET", "coord"))
    for style, opp_knows in ((i_priv, False), (i_coord, True)):
        env = E.MAEnv(CFG, MAP, private="key")
        obs, masks = env.reset(5, "random")
        told = None
        for _ in range(180):
            acts = {}
            for a in AGENTS:
                f = env.feat[a]
                say = style if (told is None and f.self_tgt is not None and masks[a][1][style]) else 0
                if say:
                    told = a
                mv = E.MOVE_CONT if env.obs[a]["self_status"] != "idle" else int(np.random.default_rng([_, AGENTS.index(a)]).integers(E.G * E.G))
                acts[a] = (mv, say)
            _, done, _ = env.step(acts)
            if done:
                break
            obs, masks = env.observe()
            if told is not None and "TARGET" in env.feat[teammate_of(told)].rep["mate"]:
                break
        assert told is not None, "nobody found the target in this seed"
        mate = teammate_of(told)
        tx = env.game.target.xy
        got = env.feat[mate].rep["mate"]["TARGET"][1]
        assert abs(got[0] - tx[0]) <= 0.6 and abs(got[1] - tx[1]) <= 0.6
        assert masks[mate][0][E.MOVE_MATE] or not env.feat[mate].free_now
        for o in AGENTS:
            if o[0] != told[0]:
                assert ("TARGET" in env.feat[o].rep["opp"]) == opp_knows
                assert masks[o][0][E.MOVE_OPP] == (opp_knows and env.feat[o].free_now)


def test_env_teams_with_different_private_modes():
    """Cross-play: team A uses the key, team B the meeting-based private style (scripts/crossplay_v1.py)."""
    from uavgame import rl_env_v1 as E
    from uavgame.comm import MSG_ACTIONS
    env = E.MAEnv(CFG, MAP, private={"A": "key", "B": "meet"})
    obs, masks = env.reset(2, "random")
    assert env.feat["A1"].key is not None and env.feat["A2"].key == env.feat["A1"].key
    assert env.feat["B1"].key is None and env.feat["B2"].key is None
    i = MSG_ACTIONS.index(("ME", "private"))
    assert masks["A1"][1][i] and not masks["B1"][1][i]  # B has had no private meeting yet
    env.step({a: (E.MOVE_CONT if masks[a][0][E.MOVE_CONT] else int(np.flatnonzero(masks[a][0])[0]), i if a == "A1" else 0) for a in AGENTS})
    got = {r: [p for t, snd, text, p in env.feat[r].decoded if snd == "A1"] for r in ("A2", "B1", "B2")}
    assert got["A2"][0]["resolved"] and not got["B1"][0]["resolved"] and not got["B2"][0]["resolved"]
