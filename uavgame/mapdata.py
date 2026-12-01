"""Static city map: street graph (flyable corridors), building footprints, named POIs.

Positions on the network are represented as Loc(eid, s): edge index and arc length
from the edge's `u` endpoint. Free xy goals are snapped to the closest Loc.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import networkx as nx
import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon

MAP_DIR = os.path.join(os.path.dirname(__file__), "..", "maps")


@dataclass(frozen=True)
class Loc:
    eid: int
    s: float


class Edge:
    def __init__(self, eid, u, v, pts, name=""):
        self.eid, self.u, self.v, self.name = eid, u, v, name
        self.pts = np.asarray(pts, dtype=float)
        seg = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.cum[-1])
        self.line = LineString(self.pts)

    def point(self, s: float) -> np.ndarray:
        s = min(max(s, 0.0), self.length)
        i = int(np.searchsorted(self.cum, s, side="right") - 1)
        i = min(i, len(self.pts) - 2)
        seg = self.cum[i + 1] - self.cum[i]
        t = 0.0 if seg <= 0 else (s - self.cum[i]) / seg
        return self.pts[i] + t * (self.pts[i + 1] - self.pts[i])


class CityMap:
    def __init__(self, name: str):
        path = os.path.join(MAP_DIR, name, "map.json")
        with open(path) as f:
            m = json.load(f)
        self.name = name
        self.meta = m["meta"]
        self.nodes = np.asarray(m["nodes"], dtype=float)
        self.edges = [Edge(i, e["u"], e["v"], e["pts"], e.get("name", "")) for i, e in enumerate(m["edges"])]
        self.buildings = [b for b in m["buildings"] if len(b["poly"]) >= 4]
        self.pois = m["pois"]

        self.G = nx.Graph()
        for e in self.edges:
            if self.G.has_edge(e.u, e.v) and self.G[e.u][e.v]["length"] <= e.length:
                continue
            self.G.add_edge(e.u, e.v, length=e.length, eid=e.eid)
        self.node_ids = sorted(self.G.nodes())
        n = len(self.nodes)
        self.D = np.full((n, n), np.inf)
        self.paths = {}
        for src, (dist, path) in nx.all_pairs_dijkstra(self.G, weight="length"):
            for dst, d in dist.items():
                self.D[src, dst] = d
            self.paths[src] = path
        self.adj_edges = {k: [] for k in range(n)}
        for e in self.edges:
            self.adj_edges[e.u].append(e.eid)
            self.adj_edges[e.v].append(e.eid)

        # occluders: shrink footprints by 1 m so that a street centreline grazing a wall still sees along the street
        polys = []
        for b in self.buildings:
            p = Polygon(b["poly"])
            if not p.is_valid:
                p = p.buffer(0)
            p = p.buffer(-1.0)
            if not p.is_empty and p.area > 1.0:
                polys.append(p)
        self.occluders = polys
        self.occ_tree = STRtree(polys)
        self.edge_tree = STRtree([e.line for e in self.edges])
        self.total_street_length = sum(e.length for e in self.edges)
        xs, ys = self.nodes[:, 0], self.nodes[:, 1]
        self.bounds = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))

    # ---------- locations ----------
    def node_loc(self, k: int) -> Loc:
        eid = self.adj_edges[k][0]
        e = self.edges[eid]
        return Loc(eid, 0.0 if e.u == k else e.length)

    def xy(self, loc: Loc) -> np.ndarray:
        return self.edges[loc.eid].point(loc.s)

    def snap(self, xy) -> Loc:
        p = Point(float(xy[0]), float(xy[1]))
        idx = self.edge_tree.nearest(p)
        e = self.edges[int(idx)]
        return Loc(e.eid, float(e.line.project(p)))

    def nearest_node(self, xy) -> int:
        d = np.linalg.norm(self.nodes - np.asarray(xy, dtype=float)[None], axis=1)
        return int(np.argmin(d))

    # ---------- routing ----------
    def route(self, a: Loc, b: Loc):
        """Shortest feasible path from a to b along the street network.
        Returns (length, segments) with segments = [(eid, s_from, s_to), ...]."""
        ea, eb = self.edges[a.eid], self.edges[b.eid]
        best = (np.inf, None)
        if a.eid == b.eid:
            best = (abs(b.s - a.s), [(a.eid, a.s, b.s)])
        for na, da in ((ea.u, a.s), (ea.v, ea.length - a.s)):
            for nb, db in ((eb.u, b.s), (eb.v, eb.length - b.s)):
                d = da + self.D[na, nb] + db
                if d < best[0] - 1e-9:
                    best = (d, (na, nb))
        length, how = best
        if isinstance(how, list):
            return length, how
        na, nb = how
        segs = [(a.eid, a.s, 0.0 if na == ea.u else ea.length)]
        path = self.paths[na][nb]
        for x, y in zip(path[:-1], path[1:]):
            eid = self.G[x][y]["eid"]
            e = self.edges[eid]
            segs.append((eid, 0.0, e.length) if e.u == x else (eid, e.length, 0.0))
        segs.append((b.eid, 0.0 if nb == eb.u else eb.length, b.s))
        segs = [sg for sg in segs if abs(sg[2] - sg[1]) > 1e-9]
        return float(length), segs

    def path_dist(self, a: Loc, b: Loc) -> float:
        return self.route(a, b)[0]

    # ---------- perception ----------
    def line_of_sight(self, p, q) -> bool:
        p, q = np.asarray(p, float), np.asarray(q, float)
        if np.allclose(p, q):
            return True
        seg = LineString([p, q])
        for i in self.occ_tree.query(seg, predicate="intersects"):
            return False
        return True

    def visible(self, p, q, radius: float) -> bool:
        return float(np.linalg.norm(np.asarray(p) - np.asarray(q))) <= radius and self.line_of_sight(p, q)

    # ---------- static map given to every agent ----------
    def static_description(self, max_pois: int = 80) -> dict:
        """Everything that every agent knows in advance (no props, no target, no drone positions)."""
        keep = [p for p in self.pois if p["kind"].split("=")[0] in ("tourism", "historic", "amenity", "leisure")]
        keep = keep[:max_pois]
        return {
            "name": self.name,
            "nodes": self.nodes.round(1).tolist(),
            "edges": [{"u": e.u, "v": e.v, "length": round(e.length, 1), "name": e.name} for e in self.edges],
            "landmarks": [{"name": p["name"], "kind": p["kind"], "xy": p["xy"]} for p in keep],
            "bounds": self.bounds,
        }
