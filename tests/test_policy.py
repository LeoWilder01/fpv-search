"""Hierarchical (two-level) action heads: valid distributions over the same flat actions and masks as the env."""
import numpy as np  # noqa: I001  (numpy before torch)
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from uavgame.policy import FlatActor, HierActor, load_actor, v1_specs  # noqa: E402
from uavgame.rl_env_v1 import MSG_ACTIONS, N_MOVE, N_MSG, OBS_DIM  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def _random_masks(b, rng):
    mm = rng.random((b, N_MOVE)) < 0.7
    mm[:, :64] = True  # grid cells are always allowed in the env
    sm = rng.random((b, N_MSG)) < 0.5
    sm[:, 0] = True  # silent is always allowed
    return torch.as_tensor(mm), torch.as_tensor(sm)


def _full_probs(d, n_flat, b):
    return torch.stack([d.log_prob(torch.full((b,), f)).exp() for f in range(n_flat)], -1)


def test_spec_covers_every_flat_action_once():
    move, msg, kinds = v1_specs()
    assert kinds == ["SILENT", "TARGET", "ME", "MEET_HERE", "MEET_TARGET", "CLAIM", "QUIET"]
    for spec, n in ((move, N_MOVE), (msg, N_MSG)):
        fo = spec.flat_of[spec.flat_of >= 0]
        assert sorted(fo.tolist()) == list(range(n))
    assert msg.n_arg == 16 and move.n_arg == 64
    claim = kinds.index("CLAIM")
    assert all(MSG_ACTIONS[int(f)][0] == "CLAIM" for f in msg.flat_of[claim])


def test_probabilities_sum_to_one_and_respect_masks():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    actor = HierActor(OBS_DIM, *v1_specs()[:2])
    b = 32
    mm, sm = _random_masks(b, rng)
    with torch.no_grad():
        dm, ds = actor.dists(torch.randn(b, OBS_DIM), mm, sm)
        for d, n, m in ((dm, N_MOVE, mm), (ds, N_MSG, sm)):
            p = _full_probs(d, n, b)
            assert torch.allclose(p.sum(-1), torch.ones(b), atol=1e-4)
            assert (p[~m] < 1e-6).all()
            for _ in range(20):
                a = d.sample()
                assert m[torch.arange(b), a].all()
            assert m[torch.arange(b), d.mode()].all()


def test_sampling_matches_log_prob():
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    actor = HierActor(OBS_DIM, *v1_specs()[:2])
    mm, sm = _random_masks(1, rng)
    obs = torch.randn(1, OBS_DIM)
    with torch.no_grad():
        _, ds = actor.dists(obs.expand(20000, -1), mm.expand(20000, -1), sm.expand(20000, -1))
        emp = torch.bincount(ds.sample(), minlength=N_MSG).float() / 20000
        _, ds1 = actor.dists(obs, mm, sm)
        p = _full_probs(ds1, N_MSG, 1)[0]
    assert (emp - p).abs().max() < 0.02


def test_initial_kind_probabilities_are_not_dominated_by_claim():
    """The reason for the change: with flat heads CLAIM (16 options) starts with most of the message mass."""
    torch.manual_seed(0)
    b = 256
    sm = torch.ones(b, N_MSG, dtype=torch.bool)
    mm = torch.ones(b, N_MOVE, dtype=torch.bool)
    claim = [i for i, (k, _) in enumerate(MSG_ACTIONS) if k == "CLAIM"]
    with torch.no_grad():
        obs = torch.randn(b, OBS_DIM)
        _, ds_h = HierActor(OBS_DIM, *v1_specs()[:2]).dists(obs, mm, sm)
        _, ds_f = FlatActor(OBS_DIM, N_MOVE, N_MSG).dists(obs, mm, sm)
        p_h = _full_probs(ds_h, N_MSG, b)[:, claim].sum(-1).mean()
        p_f = ds_f.probs[:, claim].sum(-1).mean()
    assert p_f > 0.4 and p_h < 0.3


def test_old_flat_checkpoint_still_loads():
    ck = os.path.join(ROOT, "runs/mappo_v1_s0/ckpt_0050.pt")
    if not os.path.exists(ck):
        return
    actor = load_actor(ck, OBS_DIM, N_MOVE, N_MSG)
    assert isinstance(actor, FlatActor)


def test_gru_step_by_step_equals_whole_sequence():
    """Rollout runs the GRU one decision at a time; PPO reruns it over whole (padded) trajectories. Same log-probs."""
    torch.manual_seed(2)
    rng = np.random.default_rng(2)
    for actor in (HierActor(OBS_DIM, *v1_specs()[:2], rnn=True), FlatActor(OBS_DIM, N_MOVE, N_MSG, rnn=True)):
        lens = [7, 3, 5]
        T = max(lens)
        obs = torch.randn(len(lens), T, OBS_DIM)
        mm, sm = (x.reshape(len(lens), T, -1) for x in _random_masks(len(lens) * T, rng))
        valid = torch.arange(T)[None] < torch.tensor(lens)[:, None]
        with torch.no_grad():
            lp_step, acts = [], []
            for k, L in enumerate(lens):
                h = actor.init_hidden(1)
                for t in range(L):
                    (dm, ds), h = actor.step(obs[k, t][None], h, mm[k, t][None], sm[k, t][None])
                    a, b = dm.sample(), ds.sample()
                    acts.append((a, b))
                    lp_step.append(dm.log_prob(a) + ds.log_prob(b))
            dm, ds = actor.dists_seq(obs, valid, mm, sm)
            am = torch.cat([a for a, _ in acts])
            asg = torch.cat([b for _, b in acts])
            lp_seq = dm.log_prob(am) + ds.log_prob(asg)
        assert torch.allclose(torch.cat(lp_step), lp_seq, atol=1e-4)


def test_gru_hidden_state_carries_memory():
    """Same current observation, different past -> different action distribution (an MLP could not do this)."""
    torch.manual_seed(3)
    actor = HierActor(OBS_DIM, *v1_specs()[:2], rnn=True)
    mm = torch.ones(1, N_MOVE, dtype=torch.bool)
    sm = torch.ones(1, N_MSG, dtype=torch.bool)
    now = torch.randn(1, OBS_DIM)
    with torch.no_grad():
        out = []
        for past in (torch.randn(1, OBS_DIM), torch.randn(1, OBS_DIM)):
            _, h = actor.step(past, actor.init_hidden(1), mm, sm)
            (dm, _), _ = actor.step(now, h, mm, sm)
            out.append(dm.kind_probs())
    assert (out[0] - out[1]).abs().max() > 1e-3
