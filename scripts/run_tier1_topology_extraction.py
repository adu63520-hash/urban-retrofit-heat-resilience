#!/usr/bin/env python3
"""
Extract zero-metadata 3D room-level thermal & cross-ventilation topology across
all 12 strictly independent real IFC projects + Schependomlaan naturally corrupted dirty BIM.
"""

from __future__ import annotations

import json
from pathlib import Path
from src.room_topology_extractor import (
    INDEPENDENT_CORPUS,
    DIRTY_CORPUS,
    extract_building_room_topology,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "outputs" / "tier1_room_topology_corpus.json"


def main() -> None:
    results = {"independent_projects": [], "dirty_counterparts": []}
    for pid, rel_path, typology in INDEPENDENT_CORPUS:
        p = ROOT / rel_path
        print(f"[Extract] {pid} ({typology})...", flush=True)
        rec = extract_building_room_topology(p, pid)
        rec["typology"] = typology
        results["independent_projects"].append(rec)
        print(
            f"   -> {rec['n_storeys']} storeys, {rec['n_rooms']} rooms "
            f"({rec['n_top_floor_rooms']} top-fl, {rec['n_cross_vent_rooms']} cross-vent, "
            f"{rec['n_door_edges']} door links), {rec['total_floor_area_m2']} m2 in {rec['elapsed_sec']}s",
            flush=True,
        )

    for pid, rel_path, typology in DIRTY_CORPUS:
        p = ROOT / rel_path
        print(f"[Extract Dirty] {pid} ({typology})...", flush=True)
        rec = extract_building_room_topology(p, pid)
        rec["typology"] = typology
        results["dirty_counterparts"].append(rec)
        print(
            f"   -> {rec['n_storeys']} storeys, {rec['n_rooms']} rooms "
            f"({rec['n_top_floor_rooms']} top-fl, {rec['n_cross_vent_rooms']} cross-vent, "
            f"{rec['n_door_edges']} door links), {rec['total_floor_area_m2']} m2 in {rec['elapsed_sec']}s",
            flush=True,
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Saved] {OUT_JSON}")


if __name__ == "__main__":
    main()
