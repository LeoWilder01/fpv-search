"""Top-down replay video of a saved episode (god view: shows the target and all drones)."""
from __future__ import annotations

import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

from .game import AGENTS  # noqa: E402
from .mapdata import CityMap  # noqa: E402

COLORS = {"red": "#d62728", "yellow": "#e6c200", "blue": "#1f77b4", "green": "#2ca02c", "white": "#f4f4f4", "black": "#111111"}
MARKERS = {"tree": "^", "statue": "P", "kiosk": "s", "phone_box": "D", "bench": "_", "car": "h", "fountain": "o", "bicycle": "x"}
TEAMC = {"A": "#0b5fff", "B": "#ff6a00"}

ff = shutil.which("ffmpeg") or os.path.join(os.path.dirname(os.path.realpath(__import__("sys").executable)), "ffmpeg")
plt.rcParams["animation.ffmpeg_path"] = ff


def render(ep: dict, out_path: str, every: int = 2, fps: int = 12, vision_radius: float = 40.0, target_radius: float = 12.0):
    m = CityMap(ep["map"])
    sc = ep["scenario"]
    fig, ax = plt.subplots(figsize=(8, 9), dpi=90)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.2)
    for b in m.buildings:
        xs, ys = zip(*b["poly"])
        ax.fill(xs, ys, color="#c9c9c9", lw=0, zorder=1)
    for e in m.edges:
        ax.plot(e.pts[:, 0], e.pts[:, 1], color="#9db4d0", lw=1.2, zorder=2)
    for p in sc["props"]:
        ax.scatter(p["xy"][0], p["xy"][1], marker=MARKERS.get(p["category"], "o"), s=40 if not p["is_target"] else 120,
                   c=COLORS.get(p["color"], "gray"), edgecolors="k", linewidths=0.6, zorder=4)
    tx, ty = sc["target_xy"]
    ax.add_patch(plt.Circle((tx, ty), target_radius, fill=False, ec="magenta", lw=2, zorder=5))
    ax.text(tx + 14, ty + 14, "TARGET", color="magenta", fontsize=8, weight="bold", zorder=6)
    ax.set_aspect("equal")
    x0, y0, x1, y1 = m.bounds
    ax.set_xlim(x0 - 30, x1 + 30)
    ax.set_ylim(y0 - 30, y1 + 30)
    ax.set_xticks([])
    ax.set_yticks([])

    dots, trails, labels, vis = {}, {}, {}, {}
    for a in AGENTS:
        c = TEAMC[a[0]]
        trails[a], = ax.plot([], [], color=c, lw=1.5, alpha=0.6, zorder=6, ls="-" if a[1] == "1" else "--")
        dots[a], = ax.plot([], [], "o", ms=8, color=c, mec="k", zorder=8)
        labels[a] = ax.text(0, 0, a, fontsize=8, weight="bold", color=c, zorder=9)
        vis[a] = plt.Circle((0, 0), vision_radius, fill=True, fc=c, alpha=0.06, zorder=3)
        ax.add_patch(vis[a])
    title = ax.set_title("", fontsize=10)
    ticker = fig.text(0.03, 0.02, "", fontsize=8, family="monospace", va="bottom")
    pol = ep["policies"]
    res = ep["result"]

    tr = ep["trace"]
    pos = {a: np.array([s["pos"][a] for s in tr]) for a in AGENTS}
    msgs = ep["messages"]
    writer = FFMpegWriter(fps=fps, bitrate=1800)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with writer.saving(fig, out_path, dpi=90):
        frames = list(range(0, len(tr), every)) + [len(tr) - 1] * fps
        for i in frames:
            t = tr[i]["t"]
            for a in AGENTS:
                lo = max(0, i - 60)
                trails[a].set_data(pos[a][lo:i + 1, 0], pos[a][lo:i + 1, 1])
                dots[a].set_data([pos[a][i, 0]], [pos[a][i, 1]])
                labels[a].set_position((pos[a][i, 0] + 6, pos[a][i, 1] + 6))
                vis[a].center = tuple(pos[a][i])
            status = ""
            if i == len(tr) - 1:
                status = f"  ->  winner: {res['winner']} ({res['end_reason']})"
            title.set_text(f"seed {ep['seed']} | {ep['start_mode']} start | A={pol['A1']} vs B={pol['B1']} | "
                           f"t={t:5.0f}s{status}\ntarget: {sc['target_description']}")
            recent = [x for x in msgs if x["t"] <= t][-6:]
            ticker.set_text("\n".join(f"[{x['t']:5.0f}s] {x['sender']}: {x['text'][:90]}" for x in recent) or "(no messages)")
            writer.grab_frame()
    plt.close(fig)
    return out_path
