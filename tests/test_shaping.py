"""v2 training options: coverage bonus (A), message cost (C), auxiliary position head (E)."""
import numpy as np  # noqa: I001  (numpy before torch)
import os
import sys
import tempfile

import pytest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from uavgame.policy import load_actor, make_actor  # noqa: E402
from uavgame.rl_env_v1 import N_MOVE, N_MSG, OBS_DIM, STATE_DIM  # noqa: E402
from uavgame.shaping import AUX_MATE, AUX_TARGET, CoverageBonus, message_cost  # noqa: E402

BOUNDS = (0.0, 0.0, 800.0, 800.0)  # 8 x 8 cells of 100 m


def test_coverage_bonus_once_per_team_cell():
    cov = CoverageBonus(BOUNDS, 0.002)
    assert cov("A1", (50, 50), False) == 0.002      # new cell for team A
    assert cov("A1", (60, 70), False) == 0.0        # same cell again
    assert cov("A2", (90, 10), False) == 0.0        # teammate already covered it
    assert cov("B1", (50, 50), False) == 0.002      # the other team has its own coverage
    assert cov("A2", (150, 50), False) == 0.002     # next cell to the east
    assert cov.cell((799.9, 799.9)) == 63 and cov.cell((-5, 900)) == 56  # clipped to the map


def test_no_bonus_once_target_known_but_cell_is_marked():
    cov = CoverageBonus(BOUNDS, 0.002)
    assert cov("A1", (250, 250), True) == 0.0       # knows the target: no bonus
    assert cov("A2", (250, 250), False) == 0.0      # ... but the cell counts as covered for the team
    assert sum(cov("A1", (100 * i + 50, 100 * j + 50), False) for i in range(8) for j in range(8)) == pytest.approx(0.002 * 63)


def test_message_cost_only_for_non_silent():
    assert message_cost(0, 0.001) == 0.0
    assert all(message_cost(m, 0.001) == -0.001 for m in range(1, N_MSG))


def test_aux_slices_pick_mate_and_target_from_state():
    assert STATE_DIM == 15
    st = np.arange(STATE_DIM)
    assert st[AUX_MATE].tolist() == [2, 3] and st[AUX_TARGET].tolist() == [8, 9]


def _masks(b):
    mm = torch.ones(b, N_MOVE, dtype=torch.bool)
    sm = torch.ones(b, N_MSG, dtype=torch.bool)
    return mm, sm


def test_aux_head_outputs_and_checkpoint_roundtrip():
    torch.manual_seed(0)
    for heads in ("flat", "hier"):
        for rnn in (False, True):
            a = make_actor(heads, OBS_DIM, N_MOVE, N_MSG, rnn=rnn, aux=True)
            b0 = make_actor(heads, OBS_DIM, N_MOVE, N_MSG, rnn=rnn)
            assert a.aux is not None and b0.aux is None
            if rnn:
                o = torch.randn(3, 5, OBS_DIM)
                valid = torch.ones(3, 5, dtype=torch.bool)
                valid[1, 3:] = False
                mm, sm = _masks(15)
                out = a.dists_seq(o, valid, mm.view(3, 5, -1), sm.view(3, 5, -1), with_aux=True)
                assert len(out) == 3 and out[2].shape == (int(valid.sum()), 4)
                assert len(a.dists_seq(o, valid, mm.view(3, 5, -1), sm.view(3, 5, -1))) == 2
            else:
                o = torch.randn(6, OBS_DIM)
                mm, sm = _masks(6)
                out = a.dists(o, mm, sm, with_aux=True)
                assert len(out) == 3 and out[2].shape == (6, 4)
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "ck.pt")
                torch.save({"heads": heads, "rnn": "gru" if rnn else "none", "aux": True, "actor": a.state_dict()}, p)
                b = load_actor(p, OBS_DIM, N_MOVE, N_MSG)
                assert b.aux is not None
                for x, y in zip(a.state_dict().values(), b.state_dict().values()):
                    assert torch.equal(x, y)


def test_aux_loss_trains_the_body():
    torch.manual_seed(0)
    a = make_actor("hier", OBS_DIM, N_MOVE, N_MSG, rnn=True, aux=True)
    o = torch.randn(2, 4, OBS_DIM)
    valid = torch.ones(2, 4, dtype=torch.bool)
    mm, sm = _masks(8)
    *_, pred = a.dists_seq(o, valid, mm.view(2, 4, -1), sm.view(2, 4, -1), with_aux=True)
    (pred ** 2).mean().backward()
    assert a.body[0].weight.grad.abs().sum() > 0 and a.gru.weight_hh_l0.grad.abs().sum() > 0
    assert a.msg_top.weight.grad is None  # the policy heads are not touched by the aux loss
