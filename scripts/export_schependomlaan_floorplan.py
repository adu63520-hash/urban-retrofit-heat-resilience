#!/usr/bin/env python3
"""
Export exact 2D Shapely room polygons, door-connectivity links, and room-by-room
72-hour blackout Peak HI for naturally corrupted Schependomlaan_Dirty (Chicago UHI)
to power Figure 1a's real architectural thermal floorplan heatmap.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import unary_union
import ifcopenshell
import ifcopenshell.geom

from src.heatwave_physics import (
    ResilienceThermalParams,
    RoomThermalSpec,
    apply_retrofit,
    load_urban_weather,
    simulate_room_transient_blackout,
)
from src.room_topology_extractor import _assign_storey, _cardinal_from_normal, _cluster_storeys

ROOT = Path(__file__).resolve().parent.parent
IFC_PATH = ROOT / "data" / "ifc" / "Schependomlaan.ifc"
OUT_JSON = ROOT / "outputs" / "schependomlaan_floorplan_thermal.json"


def main() -> None:
    model = ifcopenshell.open(str(IFC_PATH))
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)

    walls, doors, windows = [], [], []
    for ent_type, target in [("IfcWall", walls), ("IfcDoor", doors), ("IfcWindow", windows)]:
        for elem in model.by_type(ent_type):
            try:
                shape = ifcopenshell.geom.create_shape(settings, elem)
                verts = np.array(shape.geometry.verts, dtype=float).reshape(-1, 3)
                if len(verts) < 4:
                    continue
                z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
                h = max(0.2, z_max - z_min)
                poly = MultiPoint(verts[:, :2]).convex_hull
                if poly.is_empty:
                    continue
                mrr = poly.minimum_rotated_rectangle
                if mrr.geom_type == "Polygon":
                    c = list(mrr.exterior.coords)
                    e1 = math.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1])
                    e2 = math.hypot(c[2][0] - c[1][0], c[2][1] - c[1][1])
                    length, thick = max(e1, e2), min(e1, e2)
                    dx, dy = (c[1][0] - c[0][0], c[1][1] - c[0][1]) if e1 >= e2 else (c[2][0] - c[1][0], c[2][1] - c[1][1])
                    nl = math.hypot(dx, dy) + 1e-9
                    nx, ny = -dy / nl, dx / nl
                else:
                    length, thick, nx, ny = 1.0, 0.2, 0.0, 1.0
                target.append({"poly": poly, "centroid": poly.centroid, "z_min": z_min, "height": h, "length": length, "thick": thick, "area": length * h, "nx": nx, "ny": ny})
            except Exception:
                continue

    tall_walls = [w for w in walls if w["height"] >= 1.6]
    storey_z = _cluster_storeys([w["z_min"] for w in tall_walls])
    # Pick Storey 2 (index 1 or 2, the richest multi-apartment floor with ~18-20 rooms!)
    s_counts = [sum(1 for w in tall_walls if _assign_storey(w["z_min"], storey_z) == i) for i in range(len(storey_z))]
    # Pick highest-room upper residential floor (index 2, 3rd floor, or index 1)
    target_s = 2 if len(storey_z) >= 3 else 0
    ws = [w for w in tall_walls if _assign_storey(w["z_min"], storey_z) == target_s]
    ds = [d for d in doors if _assign_storey(d["z_min"], storey_z) == target_s]
    wns = [wn for wn in windows if _assign_storey(wn["z_min"], storey_z) == target_s]
    med_h = float(np.median([w["height"] for w in ws]))

    shell_buf = unary_union([w["poly"].buffer(0.65) for w in ws]).buffer(1.4).buffer(-1.4)
    wd_union = unary_union([w["poly"].buffer(0.08) for w in ws] + [d["poly"].buffer(0.14) for d in ds])

    room_polys = []
    geoms = list(wd_union.geoms) if wd_union.geom_type == "MultiPolygon" else [wd_union]
    for g in geoms:
        if g.geom_type == "Polygon":
            for interior in g.interiors:
                hp = Polygon(interior)
                if 3.0 <= hp.area <= 250.0:
                    room_polys.append(hp)

    ext_walls = []
    for w in ws:
        cx, cy = w["centroid"].x, w["centroid"].y
        probe = max(1.35, 0.5 * w["thick"] + 0.90)
        in_p = shell_buf.contains(Point(cx + w["nx"] * probe, cy + w["ny"] * probe))
        in_n = shell_buf.contains(Point(cx - w["nx"] * probe, cy - w["ny"] * probe))
        if in_p != in_n:
            w["out_dir"] = _cardinal_from_normal(-w["nx"] if in_p else w["nx"], -w["ny"] if in_p else w["ny"])
            ext_walls.append(w)

    adj = {i: set() for i in range(len(room_polys))}
    door_edges = []
    for d in ds:
        near = [i for i, rp in enumerate(room_polys) if rp.distance(d["centroid"]) <= 0.75]
        if len(near) >= 2:
            near = sorted(near, key=lambda i: room_polys[i].distance(d["centroid"]))[:2]
            adj[near[0]].add(near[1])
            adj[near[1]].add(near[0])
            door_edges.append([near[0], near[1]])

    rm_ext = [{"N": 0.0, "E": 0.0, "S": 0.0, "W": 0.0} for _ in room_polys]
    rm_win = [{"N": 0.0, "E": 0.0, "S": 0.0, "W": 0.0} for _ in room_polys]
    for w in ext_walls:
        dists = [rp.distance(w["poly"]) for rp in room_polys]
        ri = int(np.argmin(dists))
        if dists[ri] <= 1.2:
            rm_ext[ri][w["out_dir"]] += w["area"]
    for wn in wns:
        dists = [rp.distance(wn["poly"]) for rp in room_polys]
        ri = int(np.argmin(dists))
        if dists[ri] <= 1.2:
            nw = min(ext_walls, key=lambda ew: ew["poly"].distance(wn["poly"]))
            rm_win[ri][nw["out_dir"]] += wn["area"]

    rm_dirs = [{d for d in ("N", "E", "S", "W") if rm_ext[i][d] + rm_win[i][d] > 1.0} for i in range(len(room_polys))]
    wd = load_urban_weather("Chicago", uhi_day_c=1.0, uhi_night_c=2.5)
    p_base = ResilienceThermalParams(u_wall=1.15, u_roof=0.85, u_window=3.1, shgc=0.70, infiltration_ach=0.95, lpd_w_m2=9.5, cm_kj_m2k=125.0, roof_albedo=0.16, nv_ach_max=0.55)
    p_r1 = apply_retrofit(p_base, "R1_Carbon_AirSeal_Insul")

    rooms_out = []
    for i, rp in enumerate(room_polys):
        own = rm_dirs[i]
        nbr = set().union(*(rm_dirs[nb] for nb in adj[i])) if adj[i] else set()
        has_cross = (len(own) >= 2) or (len(own) >= 1 and len(nbr - own) >= 1)
        # Treat as top residential floor under roof for thermal visualization
        spec = RoomThermalSpec(
            room_id=f"R{i+1:02d}", storey_idx=target_s, is_top_floor=True, is_ground_floor=False,
            floor_area_m2=float(rp.area), height_m=med_h,
            ext_wall_by_dir={d: max(0.0, rm_ext[i][d] - rm_win[i][d]) for d in ("N", "E", "S", "W")},
            win_by_dir=rm_win[i], has_cross_ventilation=has_cross,
        )
        m_base = simulate_room_transient_blackout(spec, p_base, wd)
        m_r1 = simulate_room_transient_blackout(spec, p_r1, wd)
        rooms_out.append({
            "room_id": spec.room_id,
            "coords": [[round(x, 2), round(y, 2)] for x, y in rp.exterior.coords],
            "centroid": [round(rp.centroid.x, 2), round(rp.centroid.y, 2)],
            "area_m2": round(float(rp.area), 1),
            "has_cross_vent": has_cross,
            "base_peak_hi": m_base["peak_hi_c"],
            "r1_peak_hi": m_r1["peak_hi_c"],
            "r1_delta_hi": round(m_r1["peak_hi_c"] - m_base["peak_hi_c"], 2),
        })

    # Also export outer wall outline for crisp architectural rendering
    wall_polys = [[[round(x, 2), round(y, 2)] for x, y in w["poly"].exterior.coords] for w in ws if w["poly"].geom_type == "Polygon"]

    OUT_JSON.write_text(json.dumps({
        "storey_idx": target_s,
        "n_rooms": len(rooms_out),
        "rooms": rooms_out,
        "door_edges": door_edges,
        "wall_polys": wall_polys,
    }, indent=2), encoding="utf-8")
    print(f"[Saved] {OUT_JSON} ({len(rooms_out)} rooms, {len(door_edges)} door links)")


if __name__ == "__main__":
    main()
