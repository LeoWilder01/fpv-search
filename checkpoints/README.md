# Selected MAPPO checkpoints (v3, v4)

All are hierarchical heads + GRU actors (`--env v1 --heads hier --rnn gru`) with move commitment (`commit_max 60`),
coverage bonus 0.01 annealed to 0 over updates 1000-1600, trained on `cambridge_center` with seeds 0-999.
Each file holds `actor`, `critic`, `opt`, `heads`, `rnn`, `aux`, `commit_max`.

| file | run | what differs |
|---|---|---|
| `mappo_v3_s0_u1800.pt` | v3, seed 0, update 1800 | self-play + 50% games vs past checkpoints |
| `mappo_v3_s1_u1950.pt` | v3, seed 1, update 1950 | same as above |
| `mappo_v4b_s0_u2000.pt` | v4b, seed 0, final | + 25% games vs rule baselines solo/split (`--base_frac 0.25 --pool_frac 0.25`) |
| `mappo_v4b_s1_u1900.pt` | v4b, seed 1, update 1900 | same as above |
| `mappo_v4f_s0_u1600.pt` | v4f, seed 0, update 1600 | play-on after a win (`--finish_lambda 0.5 --pool_frac 0.5`) |

## Evaluation (2026-12-02)

Greedy actions, held-out seeds 1000-1049, both sides, `cambridge_center`: 100 games per cell, so about +-0.05 is noise.
Win/loss of the learned team. solo and split appear in v4b training; together and split_eaves are never trained against.

| checkpoint | vs solo | vs split | vs together | vs split_eaves | mean(win-loss) |
|---|---|---|---|---|---|
| v3_s0 u1800 | 0.53/0.20 | 0.55/0.36 | 0.38/0.36 | 0.54/0.37 | +0.18 |
| v3_s1 u1950 | 0.53/0.21 | 0.53/0.36 | 0.48/0.31 | 0.52/0.37 | +0.20 |
| v4b_s0 u2000 | 0.32/0.34 | 0.59/0.33 | 0.35/0.40 | 0.58/0.34 | +0.11 |
| v4b_s1 u1900 | 0.51/0.24 | 0.61/0.33 | 0.40/0.33 | 0.61/0.33 | +0.23 |
| v4f_s0 u1600 | 0.41/0.29 | 0.57/0.32 | 0.42/0.32 | 0.56/0.33 | +0.17 |

Use of the opponents' public TARGET broadcast vs split (`scripts/eavesdrop_check_v1.py`). "Follow rate" is the share
of decisions that pick "go to opponent TARGET" once split has broadcast it and the team does not know the target yet.
"deaf_opp" is the same match with the learned drones not receiving opponent messages (`scripts/comm_tests_v1.py`).

| checkpoint | follow rate | wins in broadcast games | vs split, normal -> deaf_opp |
|---|---|---|---|
| v3_s0 u1800 | 0.23 | 26/55 | 0.55 -> 0.39 |
| v3_s1 u1950 | 0.20 | 24/54 | 0.53 -> 0.41 |
| v4b_s0 u2000 | 0.37 | 32/66 | 0.59 -> 0.27 |
| v4b_s1 u1900 | 0.31 | 31/64 | 0.61 -> 0.41 |
| v4f_s0 u1600 | 0.28 | 30/64 | 0.57 -> 0.40 |

For comparison, the final checkpoints (u2000) of v3_s0, v4f_s0 and v4f_s1 have follow rates of 0.09, 0.15 and 0.08,
and win 0.42, 0.38 and 0.33 vs split.

## Use

```bash
python scripts/eval_ckpt_v1.py --ckpts checkpoints/mappo_v4b_s1_u1900.pt --opponent split
python scripts/comm_tests_v1.py --ckpts checkpoints/mappo_v4b_s1_u1900.pt --opponents solo split
```

```python
import numpy as np  # import numpy before torch
from uavgame.policy import load_actor
from uavgame.rl_env_v1 import OBS_DIM, N_MOVE, N_MSG
actor = load_actor("checkpoints/mappo_v4b_s1_u1900.pt", OBS_DIM, N_MOVE, N_MSG)
# build the env with MAEnv(cfg, cmap, **actor.env_kw) so commit_max matches training
```

## Last checkpoints (u2000) for evaluation standard v1 (2026-12-12)

The standard (`docs/EVAL_STANDARD_v1.md`) evaluates the last checkpoint of every run. These replace the selected ones
above in `configs/eval_v1_teams.txt`; the selected files stay, as the reference opponents of measure 8.

| file | run | what differs |
|---|---|---|
| `mappo_v3_s0_u2000.pt` | v3, seed 0, final | as v3 above |
| `mappo_v3_s1_u2000.pt` | v3, seed 1, final | as v3 above |
| `mappo_v3c_s0_u2000.pt` | v3c, seed 0, final | ablation of v3: `--commit_max 60` only (no coverage bonus, no past-checkpoint games) |
| `mappo_v3c_s1_u2000.pt` | v3c, seed 1, final | same as above |
| `mappo_v4b_s1_u2000.pt` | v4b, seed 1, final | as v4b above |
| `mappo_v4f_s0_u2000.pt` | v4f, seed 0, final | as v4f above |
| `mappo_v4f_s1_u2000.pt` | v4f, seed 1, final | as v4f above |

Results: `runs/eval_v1_results_20261212.zip` (unzips to `runs/eval_v1/`), 62,400 games, all 12 teams of
`configs/eval_v1_teams.txt` on one machine (ORCD CPU node, see `env.txt` inside). Setup check of section 7 passed:
v5key_s0/s1, v5meet_s0/s1 won 0.46 / 0.53 / 0.45 / 0.48, the same as the reference numbers.
