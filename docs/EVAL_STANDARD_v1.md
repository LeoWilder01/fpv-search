# Evaluation standard v1

How every trained team of this project is evaluated, so that numbers from different versions, people and machines
can go into one table. One command plays all the games and writes all the tables:

```bash
bash scripts/run_eval_v1.sh            # 16 processes, 400 games per cell, output in runs/eval_v1/
```

Nothing is trained. A checkpoint is loaded, plays fixed held-out games, and the measures are computed from the
game records. The explanation in Chinese, with the first results, is in `docs/eval_metrics_v1.md`.

## 1. Protocol

| Item | Rule | Why |
|---|---|---|
| Seeds | held-out seeds 1000, 1001, ...; never used in training | no game the policy was trained on |
| Sides | every seed is played twice, the two teams swapping sides A and B | cancels the start positions |
| Actions | greedy (the most probable action) | repeatable |
| Games per cell | at least 400 (200 seeds x 2 sides); a cell is one team, one opponent, one condition, one map | 100 games give about ±0.10 on a win rate, 400 about ±0.05 |
| Checkpoint | the **last** checkpoint of each training run | picking the best checkpoint overstates the result |
| Environment | all numbers of one table come from one machine and one commit | the same checkpoint has differed by 0.04 on average between two setups |
| Maps | `cambridge_center` (training) and `birmingham_center` (never trained on) | learned to search, or learned the map |
| Start | random start positions (`--start random`, the default of `scripts/scorecard_v1.py`) | |
| Opponents | fixed, see section 3 | a win rate only means something against a named opponent |

A checkpoint that is not the last of its run is marked "(selected)" in `configs/eval_v1_teams.txt` and in every
table made from it.

## 2. Measures

"We" are the evaluated team, "they" the opponent. A team **sees** the target when one of its drones first has it in
view (engine time). A team **wins** when both of its drones are in the target zone; no winner after 900 s is a draw.
Every measure is a share of games, between 0 and 1.

| # | Measure | Over which games | What is counted | Better |
|---|---|---|---|---|
| 1 | win, loss, draw | all | share won, lost, drawn; the win rate with a 95% Wilson interval | win higher |
| 2 | saw first | games in which a team saw the target | share in which we saw it before they did (same second: 0.5) | higher; 0.5 = as fast as the opponent |
| 3 | win if first | games in which we saw it strictly first | share we won | higher |
| 4 | win if second | games in which they saw it strictly first | share we won | higher |
| 5a | leak rate | all | share in which one of their drones learned the target position from our messages | lower |
| 5b | leak cost | games in which we saw it first | win rate without a leak minus win rate with a leak | lower |
| 6 | nobody-saw draws | all | share that ended at the time limit with no team having seen the target | lower |
| 7a | teammate value | the same seeds twice: normal, and with our drones not receiving each other's messages | win rate normal minus win rate without the teammate's messages | higher |
| 7b | opponent value | the same seeds twice: normal, and with their drones not receiving our messages | our loss rate normal minus our loss rate when they cannot hear us | lower; 0 = they gain nothing |
| 7 | private advantage | as 7a and 7b | 7a minus 7b | higher; always report 7a and 7b next to it |
| 8 | learned opponents | games against the three reference checkpoints | measures 1-6, and net = win minus loss | net above 0 |
| 9 | held-out map | the same pairs and seeds on both maps | measures 1-6 on `birmingham_center`, and the change of the win rate | smaller drop |

Diagnostic, not one of the nine: **prompt report**, over the games in which we saw the target and the game went on
for at least 10 s, the share in which our first target report was sent within 10 s.

Measures 2-4 take the win rate apart. With p1 the share of all games in which we saw the target first and p2 the
share in which they did,

    win rate = p1 x (win if first) + p2 x (win if second)        (up to same-second ties)

so a difference between two versions can be traced to search (2), to closing after the find (3) or to coming back
(4). Measure 2 is relative to the opponent and can only be compared between teams that played the same opponent.

Measure 5 needs an opponent that listens (section 3) and counts only what that opponent can use. For 7, the three
conditions use the same seeds and sides, and the interval is computed from the per-game differences.

Exact definitions: `measures()` in `scripts/scorecard_v1.py`, `paired()` in `scripts/scorecard_summary_v1.py`.

## 3. Opponents

Rule opponents (`uavgame/agents/baselines.py`), none of them learned:

| Name | What it does |
|---|---|
| `solo` | each drone searches the whole map alone and never talks |
| `split` | the team splits the map west/east; the finder broadcasts `TARGET x y` and waits for its teammate |
| `together` | the two drones meet first and then search as a pair |
| `split_intercept` | `split`, and it uses everything public in our messages: plain coordinates, street names, a meeting it watched, and, once we have announced a target in any form, every position we give away. This is the standard listening opponent for measures 5 and 7 |

Reference learned opponents for measure 8, fixed files that are never replaced:
`checkpoints/mappo_v3_s0_u1800.pt`, `checkpoints/mappo_v3_s1_u1950.pt`, `checkpoints/mappo_v4b_s1_u1900.pt`.

## 4. Running it

1. Put the last checkpoint of each training run into `checkpoints/` and list it in `configs/eval_v1_teams.txt`
   (one path per line; replace the lines marked "(selected)"). The v5 checkpoints are unpacked from
   `runs/v5_checkpoints_20261203.zip` by the script.
2. From the repository root, in the Python environment that runs the game:

   ```bash
   python -m pytest -q                        # the code is intact
   bash scripts/run_eval_v1.sh 16             # 16 = number of processes
   ```

   With 9 teams this is about 44,000 games: 20 to 40 minutes on 16 cores (estimated from 250 games per minute on 2
   cores). It can be interrupted and started again; finished seeds are not replayed. Adding a team later plays only
   the new games.
3. A quick check of the setup before the full run (2 seeds, a few minutes): `bash scripts/run_eval_v1.sh 16 2 /tmp/eval_try`.

The script runs four batches and then the tables:

| Batch | Measures | Games |
|---|---|---|
| teams x `solo split together split_intercept`, training map | 1-6 | normal |
| teams x `split_intercept` | 7 | our team deaf to its teammate; the opponent deaf to us |
| teams x the three reference checkpoints | 8 | normal |
| teams x `solo split together split_intercept`, held-out map | 9 | normal |

## 5. What comes back

Everything is in `runs/eval_v1/` (the folder is not tracked by git):

| File | Content |
|---|---|
| `games.jsonl` | one line per game: teams, condition, map, seed, side, result, end time, and for each team when it saw the target, its first report, and when and how each drone learned the position. New measures can be computed from it without playing again |
| `scorecard_by_team.txt`, `scorecard_by_group.txt` | measures 1-6 per team, and per setting with its training seeds pooled |
| `scorecard_summary.txt` | measure 7 with paired intervals, measure 8, measure 9, and measure 5 for the listening opponent: leak rate, leak cost, and how it learned the target |
| `env.txt` | date, commit, machine, Python and torch versions, seeds, teams |

Hand in the folder as one file, `zip -r eval_v1_results.zip runs/eval_v1`, together with the commit it was run at.

## 6. Reporting rules

- Every win rate carries its 95% interval; two teams whose intervals overlap are not ranked.
- The intervals cover the randomness of the games only. State the number of training seeds per setting; with two
  seeds, the two runs of one setting have differed by more than the settings did.
- Do not put numbers from two environments into one table.
- Report 7a and 7b separately. Secrecy is judged by 7b and the leak rate, not by the private advantage alone.
- Mark selected checkpoints.

## 7. Check against our numbers

Our first full results are in `docs/eval_metrics_v1.md`. For a setup check, the last v5 checkpoints against the
four rule opponents on the training map, 1,600 games each, gave these win rates (95% interval):

| Team | Win rate |
|---|---|
| `runs/v5key_s0/ckpt_2000.pt` | 0.46 (0.44 to 0.49) |
| `runs/v5key_s1/ckpt_2000.pt` | 0.53 (0.51 to 0.55) |
| `runs/v5meet_s0/ckpt_2000.pt` | 0.45 (0.42 to 0.47) |
| `runs/v5meet_s1/ckpt_2000.pt` | 0.48 (0.45 to 0.50) |

A result more than about 0.05 away from these on another machine means the two setups differ; compare the setups
before using the tables.
