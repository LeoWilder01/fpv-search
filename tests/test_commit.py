"""v3 move commitment (uavgame/rl_env_v1.py, MAEnv(commit_max=...))."""
import numpy as np  # noqa: I001
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from uavgame.game import AGENTS, load_config  # noqa: E402
from uavgame.mapdata import CityMap  # noqa: E402
from uavgame.rl_env_v1 import G, MOVE_CONT, MAEnv  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CFG = load_config(os.path.join(ROOT, "configs/game_v0.yaml"))
CMAP = CityMap("cambridge_center")


def far_cell(env, a):
    """A grid cell whose centre is far from drone a (so the trip takes many decisions)."""
    f, p = env.feat[a], env.game.pos(a)
    return max(range(G * G), key=lambda k: np.linalg.norm(np.array(f.cell_centre(k)) - p))


def silent_step(env, moves):
    rew, done, info = env.step({a: (moves.get(a, MOVE_CONT), 0) for a in AGENTS})
    return env.observe() if not done else (None, None)


def test_off_by_default_moves_always_free():
    env = MAEnv(CFG, CMAP)
    obs, masks = env.reset(1, "random")
    obs, masks = silent_step(env, {a: far_cell(env, a) for a in AGENTS})
    assert all(masks[a][0].sum() > 1 for a in AGENTS)


def test_committed_drone_can_only_continue_then_free_after_commit_max():
    for seed in range(1, 20):  # a game where A1 gets no new information in the first decisions
        env = MAEnv(CFG, CMAP, commit_max=30)
        obs, masks = env.reset(seed, "random")
        assert all(masks[a][0].sum() > 1 for a in AGENTS)  # first decision is free
        assert env.feat["A1"].event  # the start counts as new information
        obs, masks = silent_step(env, {a: far_cell(env, a) for a in AGENTS})
        f = env.feat["A1"]
        if not f.event and env.obs["A1"]["self_status"] != "idle":
            break
    else:
        raise AssertionError("no quiet start found")
    m = masks["A1"][0]
    assert m.sum() == 1 and m[MOVE_CONT]  # committing cleared the start event
    freed = None
    for k in range(10):
        if masks["A1"][0].sum() > 1:
            freed = env.game.t
            break
        obs, masks = silent_step(env, {})
    assert freed is not None and freed - f.commit_t <= 30 + 1e-6


def test_new_information_frees_the_move():
    env = MAEnv(CFG, CMAP, commit_max=300)
    obs, masks = env.reset(2, "random")
    obs, masks = silent_step(env, {a: far_cell(env, a) for a in AGENTS})
    f = env.feat["A2"]
    f.event = False
    obs, masks = env.observe()
    if env.obs["A2"]["self_status"] == "idle":
        return
    assert masks["A2"][0].sum() == 1
    f.event = True  # e.g. a new teammate report was parsed
    obs, masks = env.observe()
    assert masks["A2"][0].sum() > 1


def test_free_continue_does_not_start_a_commitment():
    env = MAEnv(CFG, CMAP, commit_max=300)
    obs, masks = env.reset(3, "random")
    obs, masks = silent_step(env, {})  # everyone continues (idle at start)
    assert all(env.feat[a].commit_t is None for a in AGENTS)
    assert all(masks[a][0].sum() > 1 for a in AGENTS)
