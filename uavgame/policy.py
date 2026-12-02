"""Actor networks for MAPPO (shared by training and analysis scripts).

Body: MLP, or Linear+tanh then a GRU (--rnn gru), see ActorBase.
FlatActor: body -> one categorical over all move options, one over all message options (v0 / v1 runs).
HierActor: body -> two-level (autoregressive) heads. Level 1 picks a kind (e.g. message intent: SILENT / TARGET / ME /
  MEET_HERE / MEET_TARGET / CLAIM / QUIET; move kind: grid cell / own sighting / teammate report / ...), level 2 picks
  the argument of that kind (style, CLAIM block, grid cell) conditioned on the level-1 choice. Kinds without an argument
  have a single option at level 2 (log-prob 0). Both work on the SAME flat action indices and flat masks as the
  environment, so rollout storage, env.to_game_action and logging are unchanged.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class HierSpec:
    """Maps flat indices <-> (kind, arg). groups: list of lists of flat indices, one list per kind (arg = position)."""

    def __init__(self, groups):
        self.n_top = len(groups)
        self.n_arg = max(len(g) for g in groups)
        n_flat = sum(len(g) for g in groups)
        top_of = torch.full((n_flat,), -1, dtype=torch.long)
        arg_of = torch.full((n_flat,), -1, dtype=torch.long)
        flat_of = torch.full((self.n_top, self.n_arg), -1, dtype=torch.long)
        for t, g in enumerate(groups):
            for a, f in enumerate(g):
                top_of[f], arg_of[f], flat_of[t, a] = t, a, f
        assert (top_of >= 0).all(), "every flat action must belong to exactly one kind"
        self.top_of, self.arg_of, self.flat_of = top_of, arg_of, flat_of


def v1_specs():
    """Hierarchy for the v1 action space (uavgame/rl_env_v1.py)."""
    from .rl_env_v1 import G, MOVE_CONT, MOVE_MATE, MOVE_MATE_ME, MOVE_MATE_MEET, MOVE_OPP, MOVE_SELF, MSG_ACTIONS
    move = HierSpec([list(range(G * G)), [MOVE_SELF], [MOVE_MATE], [MOVE_OPP], [MOVE_CONT], [MOVE_MATE_MEET],
                     [MOVE_MATE_ME]])
    kinds = []
    for k, _ in MSG_ACTIONS:  # keep the table order: SILENT, TARGET, ME, MEET_HERE, MEET_TARGET, CLAIM, QUIET
        if k not in kinds:
            kinds.append(k)
    msg = HierSpec([[i for i, (k, _) in enumerate(MSG_ACTIONS) if k == kk] for kk in kinds])
    return move, msg, kinds


class HierDist:
    """Two-level categorical over flat indices. Level-2 logits depend on the level-1 choice."""

    def __init__(self, top_logits, arg_fn, flat_mask, spec: HierSpec):
        self.spec, self.arg_fn, self.mask = spec, arg_fn, flat_mask
        fo = spec.flat_of  # (T, A)
        valid = fo >= 0
        # top mask: a kind is allowed if any of its arguments is allowed
        sub = flat_mask[:, fo.clamp(min=0)] & valid  # (B, T, A)
        self.sub_mask = sub
        self.top = torch.distributions.Categorical(logits=top_logits.masked_fill(~sub.any(-1), -1e9))

    def _arg(self, t):
        logits = self.arg_fn(t)
        m = self.sub_mask[torch.arange(len(t)), t]
        return torch.distributions.Categorical(logits=logits.masked_fill(~m, -1e9))

    def _flat(self, t, a):
        return self.spec.flat_of[t, a]

    def sample(self):
        t = self.top.sample()
        return self._flat(t, self._arg(t).sample())

    def mode(self):
        t = self.top.probs.argmax(-1)
        return self._flat(t, self._arg(t).probs.argmax(-1))

    def log_prob(self, flat):
        t, a = self.spec.top_of[flat], self.spec.arg_of[flat]
        return self.top.log_prob(t) + self._arg(t).log_prob(a)

    def entropy(self, flat):
        """H(kind) + H(arg | the kind actually taken) (single-sample estimate of the second term)."""
        t = self.spec.top_of[flat]
        return self.top.entropy() + self._arg(t).entropy()

    def kind_probs(self):
        return self.top.probs


class FlatDist(torch.distributions.Categorical):
    def mode(self):
        return self.probs.argmax(-1)

    def entropy(self, flat=None):  # noqa: ARG002  (same signature as HierDist)
        return super().entropy()


class ActorBase(nn.Module):
    """Body: MLP (2 x Linear+tanh), or with rnn=True Linear+tanh followed by a GRU (recurrent MAPPO).
    Recurrent actors carry a hidden state per drone, zero at the start of each game:
      step(obs (B,D), h (B,H), masks)        -> (move dist, msg dist), new h      [acting]
      dists_seq(obs (N,T,D), valid (N,T), masks (N,T,.)) -> dists over the valid steps, in row-major order [training]
    Non-recurrent actors: dists(obs, masks); step() ignores h (so acting code can treat both alike).
    aux=True (fix E, training only): a linear head on the body output predicting [teammate x, y, target x, y]
    (normalized map coords); with_aux=True on dists / dists_seq also returns that prediction. Acting never uses it."""

    def _make_body(self, obs_dim, h, rnn, aux=False):
        self.hidden = h
        self.recurrent = rnn
        self.aux = nn.Linear(h, 4) if aux else None
        if rnn:
            self.body = nn.Sequential(nn.Linear(obs_dim, h), nn.Tanh())
            self.gru = nn.GRU(h, h, batch_first=True)
        else:
            self.body = nn.Sequential(nn.Linear(obs_dim, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh())

    def init_hidden(self, b):
        return torch.zeros(b, self.hidden)

    def dists(self, obs, mmask, smask, with_aux=False):
        assert not self.recurrent, "recurrent actor: use step() or dists_seq()"
        z = self.body(obs)
        d = self.heads(z, mmask, smask)
        return (*d, self.aux(z)) if with_aux else d

    def step(self, obs, h, mmask, smask):
        if not self.recurrent:
            return self.heads(self.body(obs), mmask, smask), h
        z, hn = self.gru(self.body(obs)[:, None], h[None].contiguous())
        return self.heads(z[:, 0], mmask, smask), hn[0]

    def dists_seq(self, obs, valid, mmask, smask, with_aux=False):
        z, _ = self.gru(self.body(obs))  # zero initial state = start of the game
        zv = z[valid]
        d = self.heads(zv, mmask[valid], smask[valid])
        return (*d, self.aux(zv)) if with_aux else d


class FlatActor(ActorBase):
    def __init__(self, obs_dim, n_move, n_msg, h=256, rnn=False, aux=False):
        super().__init__()
        self._make_body(obs_dim, h, rnn, aux)
        self.move = nn.Linear(h, n_move)
        self.msg = nn.Linear(h, n_msg)

    def heads(self, z, mmask, smask):
        return (FlatDist(logits=self.move(z).masked_fill(~mmask, -1e9)),
                FlatDist(logits=self.msg(z).masked_fill(~smask, -1e9)))


class HierActor(ActorBase):
    def __init__(self, obs_dim, move_spec: HierSpec, msg_spec: HierSpec, h=256, rnn=False, aux=False):
        super().__init__()
        self.ms, self.ss = move_spec, msg_spec
        self._make_body(obs_dim, h, rnn, aux)
        self.move_top = nn.Linear(h, move_spec.n_top)
        self.move_arg = nn.Linear(h + move_spec.n_top, move_spec.n_arg)
        self.msg_top = nn.Linear(h, msg_spec.n_top)
        self.msg_arg = nn.Linear(h + msg_spec.n_top, msg_spec.n_arg)

    @staticmethod
    def _cond(head, z, n_top):
        return lambda t: head(torch.cat([z, nn.functional.one_hot(t, n_top).float()], -1))

    def heads(self, z, mmask, smask):
        dm = HierDist(self.move_top(z), self._cond(self.move_arg, z, self.ms.n_top), mmask, self.ms)
        ds = HierDist(self.msg_top(z), self._cond(self.msg_arg, z, self.ss.n_top), smask, self.ss)
        return dm, ds


def make_actor(heads, obs_dim, n_move, n_msg, rnn=False, aux=False):
    if heads == "flat":
        return FlatActor(obs_dim, n_move, n_msg, rnn=rnn, aux=aux)
    move_spec, msg_spec, _ = v1_specs()
    return HierActor(obs_dim, move_spec, msg_spec, rnn=rnn, aux=aux)


def load_actor(ckpt_path, obs_dim, n_move, n_msg):
    """Builds the right actor class from a checkpoint (old checkpoints have no 'heads' key -> flat)."""
    ck = torch.load(ckpt_path)
    actor = make_actor(ck.get("heads", "flat"), obs_dim, n_move, n_msg, rnn=ck.get("rnn", "none") == "gru",
                       aux=ck.get("aux", False))
    actor.load_state_dict(ck["actor"])
    # MAEnv options the checkpoint was trained with (v3: commit_max, v5: private)
    actor.env_kw = {"commit_max": ck.get("commit_max"), "private": ck.get("private", "meet")}
    return actor
