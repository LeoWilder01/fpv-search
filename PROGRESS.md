# Progress

Status as of 2026-12-01. Win rates are win / loss on held-out evaluation seeds (100 games, both sides); the rest
are draws. One evaluation varies by about ±0.05.

## Setup

A learned team (one shared actor for all four drones, MAPPO, self-play, reward only +1 win / −1 loss / 0 draw)
plays against two rule teams:

- **solo**: each drone searches alone, never talks.
- **split**: the team splits the map and broadcasts the target coordinates when found. The broadcast is
  public, so the opponents can use it too.

Vision during training is rule-based (distance + line of sight), not rendered images.

## Rule baselines (2000 games)

Scattered starts, Cambridge (Birmingham, held out, in brackets):

| matchup | A win / B win |
|---|---|
| split vs solo | 0.76 / 0.14 (0.86 / 0.12) |
| split vs split_eaves | 0.38 / 0.54 (0.38 / 0.60) |
| together vs split | 0.30 / 0.60 (0.32 / 0.66) |

Broadcasting the target beats staying silent, but an eavesdropping opponent gains from it.

## Main findings so far

1. **Telling the teammate is learned most reliably.** After seeing the target, the drone reports it at the first
   chance about 90% of the time, and the teammate almost always goes there. Without the teammate's messages,
   the win rate against solo drops to 0.07–0.13.
2. **Search is the biggest weakness.** The learned search looked like a random walk until v3 added move
   commitment. Since then the learned team clearly beats solo.
3. **Listening to the opponent decays late in training.** In v3 (update 1800 → 2000), the share of
   decisions that follow the opponent's target report fell from 0.23 to 0.09.
4. **Messages are still mostly plain coordinates.** A teammate-only encoding exists in the message channel,
   but no policy has learned to use it on purpose yet.

## Rounds

| round | change | finding |
|---|---|---|
| v0 | One message type: report target coordinates. Two runs: from scratch, and behaviour cloning of the rule team first. | Learned to listen to the opponent: in 29 of the BC run's 48 wins against split, the team first learned the target from the opponent's broadcast. Almost never sent messages itself; lost more than it won against solo. |
| v1 | Structured messages: target, own position, meet, claim a region, quiet. Each can be sent as coordinates, a street name, or a teammate-only form (relative to where the two last met). | Best against split around update 1350 (0.65–0.69), then a slow decline. About 0.3 against solo throughout. |
| v1h | Hierarchical action: first what to do, then where. | Worst communication: seed 1 never sends TARGET, and seed 0's teammate follows only 15–21%. But seed 1 has the best search coverage. |
| v1hg | Hierarchical action + GRU memory. | Reliable reporting: TARGET at the first chance 72–86%, and the teammate follows 94–100%. Loses to solo because of search: it never sees the target in 58–68% of games (solo 23–31%). |
| v2a | Coverage reward: a small bonus for each grid cell new to the team, until the target is known. | Search barely improved: 37–52% of the streets covered in 600 s (solo 72%). The goal changes at 92–98% of decisions, close to a random walk. |
| v2acde | Coverage reward + message cost + a separate entropy coefficient for the message head + an auxiliary loss predicting the teammate and target positions. | Similar to v2a. |
| v3c | Move commitment: keep the chosen goal until it is reached, there is new information, or 60 s pass. | This change alone raises the win rate against solo to about 0.4–0.5. Against split it drops to about 0.35 late in training. |
| v3 | Move commitment + coverage reward annealed to 0 over updates 1000–1600 + half of the games against past checkpoints. | First clear win over solo (seed 0, update 1800: 0.59 / 0.18), but listening to the opponent decays. |
| v4b | v3 + a quarter of the games against the rule teams solo and split. | Mean win over updates 1000–2000: solo 0.40 / 0.48, split 0.52 / 0.56 (two seeds). Against split_eaves (never seen in training) it stays at 0.5–0.57. |
| v4f | v3 + play-on after a win: the losing team keeps flying to the target, and the penalty shrinks the sooner it arrives (−1 → at best −0.5). | No improvement: solo 0.43 / 0.47, split 0.49 / 0.41. |

Overall, v4 is not clearly better than v3 in win rate (v3 means over updates 1000–2000: solo 0.48 / 0.48,
split 0.49 / 0.51). Whether v4 keeps listening to the opponent still needs to be measured.

## Open problems

- **Listening to the opponent decays.** In self-play the opponent's second drone arrives within 40–60 s,
  so following its report rarely pays off. v4 tried two fixes; the listening analysis is still pending.
- **No teammate-only language yet.** The channel allows it, but it has not been tested whether a policy
  uses it on purpose.
- **Other message types are not learned.** Except for reporting the target, the choices (claim, quiet,
  most position and meet messages) are close to uniform random.
- **Win rate against split rises, then falls in every round.** The "best checkpoint" is partly luck. Report
  the mean over the last evaluations instead.
- **Small props are hard to see in images.** Rule vision counts anything within 40 m, but in 448×336
  renders bicycles and benches beyond ~20 m are only a few pixels (image-encoder top-5 hit rate: bicycle
  0.12, bench 0.31). Options: make small props bigger, or use a size-dependent vision range.
- **Training does not use rendered images yet.** First-person views can be rendered in Isaac Sim 6.2
  (rendering code is not in this repository), but they are not part of the training loop.

Partly solved: search coverage. Before v3 it was close to a random walk; move commitment fixed the win rate,
but coverage has not been re-measured.

## Next steps

1. Measure whether v4 keeps listening to the opponent (share of decisions that follow the opponent's
   report, and wins when the opponent broadcasts first).
2. Decide how to handle small props in images, then connect rendered images to the agents.
3. Work towards a teammate-only language: test whether policies use the teammate-only encoding on purpose,
   and add pressure for it (e.g. more eavesdropping opponents).
