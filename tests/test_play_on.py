"""Game.play_on (v4f): after a win the losing team keeps playing until it finishes or the timeout."""
import numpy as np

from uavgame.agents.base import public_rules
from uavgame.agents.baselines import REGISTRY
from uavgame.game import AGENTS, Game, load_config
from uavgame.mapdata import CityMap

CFG = load_config("configs/game_v0.yaml")
CMAP = CityMap(CFG["map"])


def play(seed, play_on):
    g = Game(CFG, CMAP)
    g.play_on = play_on
    obs = g.reset(seed, "random")
    pols = {a: REGISTRY["solo" if a[0] == "A" else "split"]() for a in AGENTS}
    for a, p in pols.items():
        p.reset(a, CMAP, public_rules(CFG), np.random.default_rng([seed, AGENTS.index(a)]))
    done = False
    while not done:
        obs, rew, done, info = g.step({a: pols[a].act(obs[a]) for a in AGENTS})
    return g, rew, info


def test_play_on_matches_normal_until_win():
    n = 0
    for seed in range(1000, 1012):
        g0, r0, i0 = play(seed, False)
        g1, r1, i1 = play(seed, True)
        if i0["end_reason"] != "both_in_zone":
            assert i1["winner"] == i0["winner"] and i1["t"] == i0["t"]  # draws are unchanged
            continue
        n += 1
        assert i1["winner"] == i0["winner"] and g1.win_t == i0["t"]  # same first winner at the same time
        assert i1["t"] >= i0["t"] and i1["end_reason"] in ("loser_finished", "timeout_after_win")
        if i1["end_reason"] == "loser_finished":
            loser = "B" if i1["winner"] == "A" else "A"
            assert all(g1.in_zone(a) for a in AGENTS if a[0] == loser)
    assert n > 0
