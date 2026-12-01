"""Download a real city block from OpenStreetMap and convert it into the compact
map JSON used by the game core.

Default block: Cambridge (UK) city centre around King's Parade / Market Square.
This area is covered by SensatUrban photogrammetry, which CityNav (ICCV 2025)
aligned with OSM, so the same block can later be upgraded to real 3D meshes.

Output (maps/<name>/):
  raw_graph.graphml, raw_buildings.geojson, raw_pois.geojson   (raw OSM, projected)
  map.json   compact: street graph nodes/edges, building footprints+heights, named POIs
Coordinates are metres in a local frame (UTM shifted so the block centre is ~origin).

Usage:
  python scripts/fetch_osm.py --name cambridge_center --lat 52.2050 --lon 0.1185 --dist 350
"""
import argparse
import json
import os

import networkx as nx
import numpy as np
import osmnx as ox
from shapely.geometry import MultiPolygon, Polygon, mapping


def building_height(row):
    for key in ("height", "building:height"):
        v = row.get(key)
        if isinstance(v, str):
            try:
                return float(v.replace("m", "").strip())
            except ValueError:
                pass
    lv = row.get("building:levels")
    if isinstance(lv, str):
        try:
            return 3.2 * float(lv) + 1.0
        except ValueError:
            pass
    return 12.0  # typical 3-4 storey Cambridge building


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cambridge_center")
    ap.add_argument("--lat", type=float, default=52.2050)
    ap.add_argument("--lon", type=float, default=0.1185)
    ap.add_argument("--dist", type=float, default=350.0, help="half side of bbox (m)")
    ap.add_argument("--overpass", default="", help="Overpass endpoint override (mirror)")
    args = ap.parse_args()

    out = os.path.join(os.path.dirname(__file__), "..", "maps", args.name)
    os.makedirs(out, exist_ok=True)
    ox.settings.use_cache = True
    ox.settings.cache_folder = os.path.join(out, "osm_cache")
    if args.overpass:
        ox.settings.overpass_url = args.overpass

    center = (args.lat, args.lon)
    # Drones fly low along open corridors: use the walkable network (streets, lanes, squares)
    G = ox.graph_from_point(center, dist=args.dist, dist_type="bbox", network_type="walk", simplify=True)
    G = ox.project_graph(G)
    crs = G.graph["crs"]
    G = ox.consolidate_intersections(G, tolerance=6, rebuild_graph=True, dead_ends=False)
    Gu = ox.convert.to_undirected(G)
    largest = max(nx.connected_components(Gu), key=len)
    Gu = Gu.subgraph(largest).copy()
    ox.save_graphml(G, os.path.join(out, "raw_graph.graphml"))

    b = ox.features_from_point(center, tags={"building": True}, dist=args.dist)
    b = b.to_crs(crs)
    b = b[b.geometry.type.isin(["Polygon", "MultiPolygon"])]
    pois = ox.features_from_point(
        center,
        tags={"amenity": True, "tourism": True, "historic": True, "shop": True, "leisure": True},
        dist=args.dist,
    ).to_crs(crs)
    pois = pois[pois["name"].notna()] if "name" in pois.columns else pois.iloc[0:0]

    xs = np.array([d["x"] for _, d in Gu.nodes(data=True)])
    ys = np.array([d["y"] for _, d in Gu.nodes(data=True)])
    ox0, oy0 = float((xs.min() + xs.max()) / 2), float((ys.min() + ys.max()) / 2)

    idmap = {n: i for i, n in enumerate(Gu.nodes())}
    nodes = [[round(d["x"] - ox0, 2), round(d["y"] - oy0, 2)] for _, d in Gu.nodes(data=True)]
    edges = []
    seen = set()
    for u, v, d in Gu.edges(data=True):
        a, c = idmap[u], idmap[v]
        if a == c or (min(a, c), max(a, c)) in seen:
            continue
        seen.add((min(a, c), max(a, c)))
        geom = d.get("geometry")
        if geom is not None:
            pts = [[round(x - ox0, 2), round(y - oy0, 2)] for x, y in geom.coords]
            # orient polyline from a to c
            if np.hypot(pts[0][0] - nodes[a][0], pts[0][1] - nodes[a][1]) > np.hypot(
                pts[-1][0] - nodes[a][0], pts[-1][1] - nodes[a][1]
            ):
                pts = pts[::-1]
            pts[0], pts[-1] = nodes[a], nodes[c]
        else:
            pts = [nodes[a], nodes[c]]
        edges.append({"u": a, "v": c, "pts": pts, "name": str(d.get("name", "")) if d.get("name") else ""})

    buildings = []
    for _, row in b.iterrows():
        geom = row.geometry
        polys = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
        h = building_height(row)
        for p in polys:
            if p.area < 15:
                continue
            p = p.simplify(0.5)
            coords = [[round(x - ox0, 2), round(y - oy0, 2)] for x, y in p.exterior.coords]
            buildings.append({"poly": coords, "h": round(h, 1), "name": str(row.get("name")) if isinstance(row.get("name"), str) else ""})

    poi_list = []
    for _, row in pois.iterrows():
        c = row.geometry.centroid
        kind = next((k for k in ("tourism", "historic", "amenity", "leisure", "shop") if isinstance(row.get(k), str)), "poi")
        poi_list.append({"name": row["name"], "kind": f"{kind}={row.get(kind)}", "xy": [round(c.x - ox0, 2), round(c.y - oy0, 2)]})

    meta = {
        "name": args.name,
        "source": "OpenStreetMap contributors (ODbL), fetched via OSMnx",
        "center_latlon": [args.lat, args.lon],
        "half_side_m": args.dist,
        "crs": str(crs),
        "origin_projected": [ox0, oy0],
    }
    m = {"meta": meta, "nodes": nodes, "edges": edges, "buildings": buildings, "pois": poi_list}
    with open(os.path.join(out, "map.json"), "w") as f:
        json.dump(m, f)
    print(f"nodes={len(nodes)} edges={len(edges)} buildings={len(buildings)} pois={len(poi_list)}")
    print("extent x", min(n[0] for n in nodes), max(n[0] for n in nodes), "y", min(n[1] for n in nodes), max(n[1] for n in nodes))


if __name__ == "__main__":
    main()
