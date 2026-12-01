"""Training-only reward shaping for MAPPO v1 (v2 runs). Never seen by policies, never used in evaluation.

CoverageBonus (fix A): a drone gets `per_cell` when it is in an 8 x 8 map cell its TEAM has not been in yet this game,
  but only while that drone does not know where the target is (own sighting or a parsed teammate TARGET report), so
  the bonus pays for searching, not for wandering off after the target is known. Max per team per game: 64 * per_cell.
message_cost (fix C): -cost for every non-silent message action a drone takes.
Rewards are added to the game's terminal +1 / -1 / 0, which stays the only reward that decides the game.
"""
from __future__ import annotations

import numpy as np

AUX_MATE, AUX_TARGET = slice(2, 4), slice(8, 10)  # rl_env_v1.MAEnv.state(): mate x, y and target x, y (normalized)


class CoverageBonus:
    def __init__(self, bounds, per_cell: float, grid: int = 8):
        self.x0, self.y0, self.x1, self.y1 = bounds
        self.per_cell, self.g = per_cell, grid
        self.seen = {"A": set(), "B": set()}

    def cell(self, xy):
        i = int(np.clip((xy[0] - self.x0) / (self.x1 - self.x0) * self.g, 0, self.g - 1))
        j = int(np.clip((xy[1] - self.y0) / (self.y1 - self.y0) * self.g, 0, self.g - 1))
        return j * self.g + i

    def __call__(self, agent, xy, knows_target: bool) -> float:
        """Bonus for this drone at position xy; marks the cell as covered for its team either way."""
        c = self.cell(xy)
        team = self.seen[agent[0]]
        new = c not in team
        team.add(c)
        return self.per_cell if new and not knows_target else 0.0


def knows_target(feat) -> bool:
    """rl_env_v1.DroneFeatV1: own sighting or a parsed teammate TARGET report."""
    return feat.self_tgt is not None or "TARGET" in feat.rep["mate"]


def message_cost(msg_action: int, cost: float) -> float:
    return -cost if msg_action != 0 else 0.0
