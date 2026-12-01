"""Export one episode (map + props + drone trace + messages) to a JSON file for the web 3D viewer.

  $PY scripts/export_web_scene.py --episode runs/baselines_v0/episodes/split_vs_solo/cambridge_center/random/seed1001.json.gz \
      --out web/scene.json
"""
import argparse
import gzip
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from shapely.geometry import Polygon  # noqa: E402

from uavgame.mapdata import CityMap  # noqa: E402
STREET_HALF_WIDTH = 4.0  # m, street half-width used for drawing

ap = argparse.ArgumentParser()
ap.add_argument("--episode", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

ep = json.load(gzip.open(args.episode))
m = CityMap(ep["map"])


def r(pts):
    return [[round(float(x), 2), round(float(y), 2)] for x, y in pts]


buildings = []
for b in m.buildings:
    p = Polygon(b["poly"])
    if not p.is_valid:
        p = p.buffer(0)
    for part in (list(p.geoms) if hasattr(p, "geoms") else [p]):
        if part.is_empty or part.area < 5:
            continue
        buildings.append({"poly": r(list(part.exterior.coords)[:-1]), "h": round(float(b["h"]), 1)})

data = {
    "map": ep["map"],
    "bounds": [round(float(v), 1) for v in m.bounds],
    "street_half_width": STREET_HALF_WIDTH,
    "streets": [{"pts": r(e.line.coords), "name": e.name} for e in m.edges],
    "buildings": buildings,
    "props": ep["scenario"]["props"],
    "target_description": ep["scenario"]["target_description"],
    "policies": ep["policies"],
    "result": ep["result"],
    "messages": ep["messages"],
    "trace": [{"t": s["t"], "pos": s["pos"], "in_zone": s["in_zone"]} for s in ep["trace"]],
    "seed": ep["seed"],
    "start_mode": ep["start_mode"],
}
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, "w") as f:
    json.dump(data, f, separators=(",", ":"))
print(f"wrote {args.out}: {len(buildings)} buildings, {len(data['streets'])} streets, {len(data['props'])} props, "
      f"{len(data['trace'])} ticks, {len(data['messages'])} messages, {os.path.getsize(args.out)/1e6:.2f} MB")
