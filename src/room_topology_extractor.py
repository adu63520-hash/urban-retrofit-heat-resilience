"""
Zero-Metadata 3D Room-Level Thermal & Cross-Ventilation Topology Extractor:
Fuses 3D room-shell & door-connectivity recovery (zero IfcSpace / IfcBuildingStorey)
with cardinal facade & glazing orientation extraction to produce room-level
`RoomThermalSpec` objects for compound heatwave-blackout survivability physics.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple
import math
import time
import numpy as np
import trimesh
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import unary_union
import ifcopenshell
import ifcopenshell.geom

from .heatwave_physics import RoomThermalSpec


INDEPENDENT_CORPUS = [
    ("AC20-FZK-Haus", "data/ifc/AC20-FZK-Haus.ifc", "Residential"),
    ("Duplex_A", "data/ifc/Duplex_A_20110907.ifc", "Residential"),
    ("buildingSMART_AHB", "data/ifc/corpus/IBPSA_WP22/IFC_Files/MISC/BuildingSmartAnwenderhandbuch/buildingSMART-Anwenderhandbuch_AC13-V8.ifc", "Residential"),
    ("KIT-EDC", "data/ifc/corpus/IBPSA_WP22/Use Cases/KIT-EDC - Ifc4/KIT-EDC.ifc", "Industrial/Lab"),
    ("DigitalHub_v1_SB", "data/ifc/DigitalHub/Version_1/FM_ARC_DigitalHub_with_SB_v1.ifc", "Office/Mixed"),
    ("AC20-Institute-Var-2", "data/ifc/AC20-Institute-Var-2.ifc", "Institutional"),
    ("Office_LiNear", "data/ifc/corpus/IBPSA_WP22/Use Cases/LiNear building - Ifc2x3/Office Building Architectural.ifc", "Office"),
    ("Schependomlaan_Design", "data/ifc/corpus/Schependomlaan_Design/Design model IFC/IFC Schependomlaan.ifc", "Apartment"),
    ("RE16_E3D", "data/ifc/corpus/IBPSA_WP22/IFC_Files/MISC/RE16_E3D_Building_2x3_Testversion.ifc", "Office"),
    ("RAC_Advanced", "data/ifc/rac_advanced_sample_project.ifc", "CurtainWall/School"),
    ("Smiley_West_10", "data/ifc/corpus/IBPSA_WP22/IFC_Files/MISC/AC-20-Smiley-West-10-Bldg.ifc", "Apartment"),
    ("Clinic_A", "data/ifc/corpus/IBPSA_WP22/IFC_Files/MISC/2011-09-14-Clinic-IFC/Clinic_A_20110906.ifc", "Healthcare"),
]

DIRTY_CORPUS = [
    ("Schependomlaan_Dirty", "data/ifc/Schependomlaan.ifc", "Apartment"),
]


def _geom_to_verts(shape) -> np.ndarray:
    v = np.array(shape.geometry.verts, dtype=float).reshape(-1, 3)
    return v


def _cluster_storeys(z_mins: List[float], gap_m: float = 1.6) -> List[float]:
    if not z_mins:
        return [0.0]
    zs = sorted(z_mins)
    clusters = [[zs[0]]]
    for z in zs[1:]:
        if z - clusters[-1][-1] > gap_m:
            clusters.append([z])
        else:
            clusters[-1].append(z)
    # Keep clusters with >= 3 walls (or largest if all small)
    valid = [c for c in clusters if len(c) >= 3]
    if not valid:
        valid = [max(clusters, key=len)]
    centers = [float(np.median(c)) for c in valid]
    # Merge centers within 1.8m
    merged = [centers[0]]
    for c in centers[1:]:
        if c - merged[-1] >= 1.8:
            merged.append(c)
    return merged


def _assign_storey(z: float, centers: List[float]) -> int:
    return int(np.argmin([abs(z - c) for c in centers]))


def _cardinal_from_normal(nx: float, ny: float) -> str:
    if abs(ny) >= abs(nx):
        return "N" if ny >= 0 else "S"
    return "E" if nx >= 0 else "W"


def extract_building_room_topology(ifc_path: Path, project_id: str) -> Dict:
    """
    Pure 3D geometry extraction (zero IfcSpace, zero IfcBuildingStorey, zero Psets)
    producing room-level thermal & cross-ventilation specs plus whole-building summary.
    """
    t0 = time.perf_counter()
    model = ifcopenshell.open(str(ifc_path))
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)

    walls = []
    doors = []
    windows = []

    for ent_type, target in [("IfcWall", walls), ("IfcDoor", doors), ("IfcWindow", windows)]:
        for elem in model.by_type(ent_type):
            try:
                shape = ifcopenshell.geom.create_shape(settings, elem)
                verts = _geom_to_verts(shape)
                if len(verts) < 4:
                    continue
                z_min = float(verts[:, 2].min())
                z_max = float(verts[:, 2].max())
                h = max(0.2, z_max - z_min)
                pts2d = verts[:, :2]
                poly = MultiPoint(pts2d).convex_hull
                if poly.is_empty:
                    continue
                # Estimate major axis length and thickness from minimum rotated rectangle
                mrr = poly.minimum_rotated_rectangle
                if mrr.geom_type == "Polygon":
                    coords = list(mrr.exterior.coords)
                    e1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
                    e2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
                    length = max(e1, e2)
                    thick = min(e1, e2)
                    if e1 >= e2:
                        dx, dy = coords[1][0] - coords[0][0], coords[1][1] - coords[0][1]
                    else:
                        dx, dy = coords[2][0] - coords[1][0], coords[2][1] - coords[1][1]
                    norm_len = math.hypot(dx, dy) + 1e-9
                    # Candidate normal perpendicular to major axis
                    nx, ny = -dy / norm_len, dx / norm_len
                else:
                    length, thick, nx, ny = 1.0, 0.2, 0.0, 1.0
                target.append({
                    "id": elem.GlobalId,
                    "poly": poly,
                    "centroid": poly.centroid,
                    "z_min": z_min,
                    "z_max": z_max,
                    "height": h,
                    "length": length,
                    "thick": thick,
                    "area": length * h,
                    "nx": nx,
                    "ny": ny,
                })
            except Exception:
                continue

    # Filter very short/parapet walls for storey clustering
    tall_walls = [w for w in walls if w["height"] >= 1.6]
    if not tall_walls:
        tall_walls = walls
    storey_z = _cluster_storeys([w["z_min"] for w in tall_walls])
    n_storeys = len(storey_z)

    # Group elements by recovered storey
    s_walls: Dict[int, List[Dict]] = {i: [] for i in range(n_storeys)}
    s_doors: Dict[int, List[Dict]] = {i: [] for i in range(n_storeys)}
    s_wins: Dict[int, List[Dict]] = {i: [] for i in range(n_storeys)}
    for w in tall_walls:
        s_walls[_assign_storey(w["z_min"], storey_z)].append(w)
    for d in doors:
        s_doors[_assign_storey(d["z_min"], storey_z)].append(d)
    for wn in windows:
        s_wins[_assign_storey(wn["z_min"], storey_z)].append(wn)

    all_rooms: List[RoomThermalSpec] = []
    total_door_edges = 0
    storey_heights = []

    for s_idx in range(n_storeys):
        ws = s_walls[s_idx]
        ds = s_doors[s_idx]
        wns = s_wins[s_idx]
        if not ws:
            continue
        med_h = float(np.median([w["height"] for w in ws]))
        storey_heights.append(med_h)

        # Build storey exterior shell footprint (morphological closing)
        shell_buf = unary_union([w["poly"].buffer(0.65) for w in ws]).buffer(1.4).buffer(-1.4)
        # Build room-recovery wall+door union (dilate walls 0.08m, doors 0.14m)
        wd_union = unary_union(
            [w["poly"].buffer(0.08) for w in ws] + [d["poly"].buffer(0.14) for d in ds]
        )

        # Extract enclosed room polygons from interior holes
        room_polys: List[Polygon] = []
        geoms = list(wd_union.geoms) if wd_union.geom_type == "MultiPolygon" else [wd_union]
        for g in geoms:
            if g.geom_type != "Polygon":
                continue
            for interior in g.interiors:
                hp = Polygon(interior)
                if 3.0 <= hp.area <= 250.0:
                    room_polys.append(hp)

        # Fallback if a storey is open-plan (e.g., studio/small house): split footprint into N/E/S/W perimeter zones
        if not room_polys:
            fp = shell_buf
            if fp.geom_type == "MultiPolygon":
                fp = max(fp.geoms, key=lambda g: g.area)
            if fp.geom_type == "Polygon" and fp.area >= 12.0:
                minx, miny, maxx, maxy = fp.bounds
                mx, my = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
                quads = [
                    Polygon([(minx, miny), (mx, miny), (mx, my), (minx, my)]),
                    Polygon([(mx, miny), (maxx, miny), (maxx, my), (mx, my)]),
                    Polygon([(minx, my), (mx, my), (mx, maxy), (minx, maxy)]),
                    Polygon([(mx, my), (maxx, my), (maxx, maxy), (mx, maxy)]),
                ]
                for q in quads:
                    inter = fp.intersection(q)
                    if not inter.is_empty and inter.area >= 4.0:
                        if inter.geom_type == "MultiPolygon":
                            inter = max(inter.geoms, key=lambda g: g.area)
                        room_polys.append(inter)

        # Classify exterior walls using opposing normal probe on shell_buf
        ext_walls = []
        for w in ws:
            cx, cy = w["centroid"].x, w["centroid"].y
            probe = max(1.35, 0.5 * w["thick"] + 0.90)
            p_pos = Point(cx + w["nx"] * probe, cy + w["ny"] * probe)
            p_neg = Point(cx - w["nx"] * probe, cy - w["ny"] * probe)
            in_pos = shell_buf.contains(p_pos)
            in_neg = shell_buf.contains(p_neg)
            if in_pos != in_neg:
                # Outward normal points toward the side outside shell_buf
                out_nx = -w["nx"] if in_pos else w["nx"]
                out_ny = -w["ny"] if in_pos else w["ny"]
                w["out_dir"] = _cardinal_from_normal(out_nx, out_ny)
                ext_walls.append(w)

        # Door-connectivity adjacency among recovered rooms on this storey
        adj: Dict[int, set] = {i: set() for i in range(len(room_polys))}
        for d in ds:
            dc = d["centroid"]
            near = [i for i, rp in enumerate(room_polys) if rp.distance(dc) <= 0.75]
            if len(near) >= 2:
                near = sorted(near, key=lambda i: room_polys[i].distance(dc))[:2]
                adj[near[0]].add(near[1])
                adj[near[1]].add(near[0])
                total_door_edges += 1

        # Map exterior walls & windows to nearest room polygon
        rm_ext_wall: List[Dict[str, float]] = [{"N": 0.0, "E": 0.0, "S": 0.0, "W": 0.0} for _ in room_polys]
        rm_win: List[Dict[str, float]] = [{"N": 0.0, "E": 0.0, "S": 0.0, "W": 0.0} for _ in room_polys]

        if room_polys:
            for w in ext_walls:
                dists = [rp.distance(w["poly"]) for rp in room_polys]
                ri = int(np.argmin(dists))
                if dists[ri] <= 1.2:
                    rm_ext_wall[ri][w["out_dir"]] += w["area"]

            for wn in wns:
                dists = [rp.distance(wn["poly"]) for rp in room_polys]
                ri = int(np.argmin(dists))
                if dists[ri] <= 1.2:
                    # Determine outward direction from nearest exterior wall or centroid-to-room vector
                    if ext_walls:
                        nw = min(ext_walls, key=lambda ew: ew["poly"].distance(wn["poly"]))
                        d_card = nw["out_dir"]
                    else:
                        rc = room_polys[ri].centroid
                        d_card = _cardinal_from_normal(wn["centroid"].x - rc.x, wn["centroid"].y - rc.y)
                    rm_win[ri][d_card] += wn["area"]

            # Compute room orientations and cross-ventilation topology
            rm_dirs = [
                {d for d in ("N", "E", "S", "W") if rm_ext_wall[i][d] + rm_win[i][d] > 1.0}
                for i in range(len(room_polys))
            ]
            for i, rp in enumerate(room_polys):
                own_dirs = set(rm_dirs[i])
                nbr_dirs = set()
                for nb in adj[i]:
                    nbr_dirs |= rm_dirs[nb]
                has_cross = (len(own_dirs) >= 2) or (len(own_dirs) >= 1 and len(nbr_dirs - own_dirs) >= 1)
                # Ensure net wall area >= 0
                net_wall = {
                    d: round(max(0.0, rm_ext_wall[i][d] - rm_win[i][d]), 2)
                    for d in ("N", "E", "S", "W")
                }
                win_d = {d: round(min(rm_win[i][d], max(rm_ext_wall[i][d] * 0.85, rm_win[i][d])), 2) for d in ("N", "E", "S", "W")}
                all_rooms.append(RoomThermalSpec(
                    room_id=f"F{s_idx+1}_R{i+1:02d}",
                    storey_idx=s_idx,
                    is_top_floor=(s_idx == n_storeys - 1),
                    is_ground_floor=(s_idx == 0),
                    floor_area_m2=round(float(rp.area), 2),
                    height_m=round(med_h, 2),
                    ext_wall_by_dir=net_wall,
                    win_by_dir=win_d,
                    has_cross_ventilation=bool(has_cross),
                ))

    # Build whole-building aggregated single-zone representation (Topology-Blind baseline)
    tot_floor = sum(r.floor_area_m2 for r in all_rooms)
    tot_wall = {d: round(sum(r.ext_wall_by_dir[d] for r in all_rooms), 2) for d in ("N", "E", "S", "W")}
    tot_win = {d: round(sum(r.win_by_dir[d] for r in all_rooms), 2) for d in ("N", "E", "S", "W")}
    mean_h = float(np.mean(storey_heights)) if storey_heights else 2.8

    # Select representative thermal-exposure rooms for fast multi-zone EnergyPlus (up to 6 rooms covering worst-case to best-case)
    # Rank by thermal vulnerability score: top_floor + West/South glazing ratio + lack of cross-ventilation
    def _vuln_score(r: RoomThermalSpec) -> float:
        sw_win = (r.win_by_dir["S"] + 1.3 * r.win_by_dir["W"]) / max(r.floor_area_m2, 1.0)
        ext_exp = sum(r.ext_wall_by_dir.values()) / max(r.floor_area_m2, 1.0)
        return (2.0 if r.is_top_floor else 0.0) + 4.0 * sw_win + 0.5 * ext_exp + (0.0 if r.has_cross_ventilation else 0.8)

    ranked_rooms = sorted(all_rooms, key=_vuln_score, reverse=True)
    # Pick top 2 hottest, 1 median, 1 coolest/ground room (unique)
    rep_ids = []
    if ranked_rooms:
        cand_indices = [0, min(1, len(ranked_rooms) - 1), len(ranked_rooms) // 2, len(ranked_rooms) - 1]
        for ci in cand_indices:
            rid = ranked_rooms[ci].room_id
            if rid not in rep_ids:
                rep_ids.append(rid)

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "project_id": project_id,
        "n_storeys": n_storeys,
        "n_rooms": len(all_rooms),
        "n_door_edges": total_door_edges,
        "n_top_floor_rooms": sum(1 for r in all_rooms if r.is_top_floor),
        "n_cross_vent_rooms": sum(1 for r in all_rooms if r.has_cross_ventilation),
        "total_floor_area_m2": round(tot_floor, 2),
        "mean_storey_height_m": round(mean_h, 2),
        "total_ext_wall_by_dir": tot_wall,
        "total_win_by_dir": tot_win,
        "representative_room_ids": rep_ids,
        "rooms": [asdict(r) for r in all_rooms],
        "elapsed_sec": elapsed,
    }
