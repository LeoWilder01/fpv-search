# fpv-search

A 2-vs-2 drone search game on real city maps, with rule-based baselines and multi-agent RL (MAPPO).

Two teams of two drones fly over the streets of a real city block (from OpenStreetMap). Everyone gets the same
text description of a target (e.g. "the red kiosk"). A team wins when **both** of its drones are inside the
target zone at the same time. Drones only see what is within 40 m and in line of sight, and the only way to share
information is a short text message that is **public**: the opponents receive it too. So telling your teammate
where the target is also helps the other team.

## Rules (`configs/game_v0.yaml`)

- 4 drones, teams A = {A1, A2}, B = {B1, B2}. Constant speed 5 m/s along streets; a decision every 5 s.
- Vision: props and drones within 40 m with line of sight. Target zone: 12 m radius.
- Messages: at most 100 characters, at most one per drone every 15 s, delivered to all four drones.
- First team with both drones in the zone wins; same tick → draw; 900 s → draw.
- Maps: `cambridge_center` (training) and `birmingham_center` (held out). 70 props per episode
  (8 categories × 6 colours).

## Layout

```
uavgame/            game engine and agents
  game.py           rules, movement, vision, win check (fast, no rendering)
  mapdata.py        street graph, buildings, paths, line of sight
  comm.py           structured message channel used by the RL agents
  memory.py         per-drone memory of what it has seen and heard
  agents/           rule baselines: random, solo, split, split_eaves, together, together_eaves
  rl_env.py         RL wrapper, v0 (simple message channel)
  rl_env_v1.py      RL wrapper, v1 (message types × encodings; used for all current training)
  policy.py         actor (flat or hierarchical heads, optional GRU) and critic
  shaping.py        optional shaped rewards (coverage bonus, message cost)
  runner.py         play an episode, save trace + metrics
  replay.py         top-down replay video of a saved episode
configs/            game rules and the fixed evaluation set
maps/               preprocessed OSM maps
scripts/            entry points (below)
tests/              pytest
web/index.html      3D viewer for an exported episode (three.js)
```

Baselines: `solo` searches alone and never talks; `split` splits the map and broadcasts the target when found;
`together` searches as a pair; `*_eaves` also follow the opponents' broadcasts; `random` is a random walk.

## Install

Python 3.11.

```bash
pip install -r requirements.txt
pytest -q
```

## Usage

Run all scripts from the repo root. Outputs go to `runs/` (git-ignored).

```bash
# Baseline vs baseline on the fixed test set (10 matchups × 2 maps × 2 start modes × 50 seeds)
python scripts/run_matchups.py --testset configs/testset_v0.yaml --out runs/baselines_v0 --replays 1

# Train MAPPO self-play (settings of the current runs; ~13 s per update on 8 CPU threads)
python scripts/train_mappo.py --env v1 --heads hier --rnn gru --updates 2000 --episodes_per_update 16 \
  --eval_every 50 --eval_seeds 50 --threads 8 --commit_max 60 --cov_reward 0.01 --cov_anneal 1000 1600 \
  --pool_frac 0.25 --base_frac 0.25 --base_opps solo split \
  --eval_opps solo split together split_eaves --seed 0 --out runs/mappo_s0
# train_log.jsonl gets one line per update; "vs_<opponent>" holds win/loss/draw on held-out seeds.
# See the docstring of scripts/train_mappo.py for all options.

# Re-evaluate checkpoints against a baseline (greedy and sampled actions)
python scripts/eval_ckpt_v1.py --ckpts runs/mappo_s0/ckpt_2000.pt --opponent split

# Message-channel tests: force speaking/listening, or make drones deaf to teammate / opponent messages
python scripts/comm_tests_v1.py --ckpts runs/mappo_s0/ckpt_2000.pt --opponents solo split

# 3D viewer: export one saved episode, then serve web/ (e.g. python -m http.server -d web)
python scripts/export_web_scene.py --episode <episode.json.gz> --out web/scene.json

# Fetch a new map from OpenStreetMap
python scripts/fetch_osm.py --name cambridge_center --lat 52.2050 --lon 0.1185 --dist 350
```

Seeds 0–999 are for training, 1000–1049 are reserved for evaluation.

Results so far, open problems and next steps: [PROGRESS.md](PROGRESS.md).

## Map data

Maps are derived from OpenStreetMap, © OpenStreetMap contributors, available under the
[Open Database License](https://www.openstreetmap.org/copyright).

## License

Code: MIT (see `LICENSE`). Map data: ODbL (above).
