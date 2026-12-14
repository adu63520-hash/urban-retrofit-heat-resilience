#!/usr/bin/env python3
"""
Macro-Scale Global Urban Regime Analysis (25 Global Megacities across 6 Continents):
  Simulates 72-hour compound heatwave + grid blackout across 25 real global EPW files
  under Current UHI (+1.0C day / +2.5C night) and +2.0C Warming, across 4 retrofit packages
  (Baseline, R1 Carbon AirSeal+Insul, R3 Passive CoolRoof+Shade+NightFlush, R4 Co-Opt)
  and 3 urban residential thermal-mass archetypes (Lightweight, Medium, Heavy).
  Classifies global megacities into three universal physical-policy regimes:
    - Regime I:   Temperate Maladaptation Trap (high R1 penalty, rescued by R4)
    - Regime II:  Humid Night-Flush Failure (high humidity limits passive cooling)
    - Regime III: Extreme-Heat Thermodynamic Ceiling (residual danger persists even under R4)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from src.heatwave_physics import (
    ResilienceThermalParams,
    RoomThermalSpec,
    WeatherData,
    adjust_rh_for_warming,
    apply_retrofit,
    heat_index_c,
    simulate_room_transient_blackout,
)

ROOT = Path(__file__).resolve().parent.parent
EPW_GLOBAL_DIR = ROOT / "data" / "epw_global"
OUT_JSON = ROOT / "outputs" / "macro_global_25cities.json"

# Exact city metadata: (epw_stem, display_name, lon, lat, region, global_south)
GLOBAL_25_CITIES = [
    ("London", "London", -0.13, 51.51, "Europe", False),
    ("Paris", "Paris", 2.35, 48.86, "Europe", False),
    ("Madrid", "Madrid", -3.70, 40.42, "Europe", False),
    ("Athens", "Athens", 23.73, 37.98, "Europe", False),
    ("Istanbul", "Istanbul", 28.98, 41.01, "Europe/W.Asia", False),
    ("Chicago", "Chicago", -87.63, 41.88, "N.America", False),
    ("Los_Angeles", "Los Angeles", -118.24, 34.05, "N.America", False),
    ("Phoenix", "Phoenix", -112.07, 33.45, "N.America", False),
    ("Houston", "Houston", -95.37, 29.76, "N.America", False),
    ("Miami", "Miami", -80.19, 25.76, "N.America", False),
    ("Beijing", "Beijing", 116.41, 39.90, "E.Asia", False),
    ("Shanghai", "Shanghai", 121.47, 31.23, "E.Asia", False),
    ("Tokyo", "Tokyo", 139.69, 35.69, "E.Asia", False),
    ("New_Delhi", "New Delhi", 77.21, 28.61, "S.Asia", True),
    ("Mumbai", "Mumbai", 72.88, 19.08, "S.Asia", True),
    ("Karachi", "Karachi", 67.01, 24.86, "S.Asia", True),
    ("Manila", "Manila", 120.98, 14.60, "SE.Asia", True),
    ("Singapore", "Singapore", 103.82, 1.35, "SE.Asia", True),
    ("Cairo", "Cairo", 31.24, 30.04, "MENA", True),
    ("Riyadh", "Riyadh", 46.68, 24.71, "MENA", True),
    ("Dakar", "Dakar", -17.45, 14.72, "Africa", True),
    ("Cape_Town", "Cape Town", 18.42, -33.92, "Africa", True),
    ("Sao_Paulo", "São Paulo", -46.63, -23.55, "S.America", True),
    ("Buenos_Aires", "Buenos Aires", -58.38, -34.60, "S.America", True),
    ("Santiago", "Santiago", -70.67, -33.45, "S.America", True),
]


def load_epw_path(epw_path: Path, city: str, uhi_day: float = 1.0, uhi_night: float = 2.5, warming: float = 0.0) -> WeatherData:
    t_db, rh, ghi, dni, dhi, ws, mo, dy, hr = [], [], [], [], [], [], [], [], []
    with open(epw_path, "r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if idx < 8:
                continue
            p = line.strip().split(",")
            if len(p) < 22:
                continue
            mo.append(int(p[1]))
            dy.append(int(p[2]))
            hr.append(int(p[3]))
            t_db.append(float(p[6]))
            rh.append(float(p[8]))
            ghi.append(float(p[13]))
            dni.append(float(p[14]))
            dhi.append(float(p[15]))
            ws.append(float(p[21]))
    t_a = np.array(t_db[:8760], dtype=float)
    r_a = np.array(rh[:8760], dtype=float)
    hr_a = np.array(hr[:8760], dtype=int)
    nw = 0.5 * (1.0 + np.cos(2.0 * np.pi * (hr_a - 3.0) / 24.0))
    dt = uhi_day + (uhi_night - uhi_day) * nw + warming
    r_adj = adjust_rh_for_warming(t_a, r_a, dt)
    t_adj = t_a + dt
    hi = heat_index_c(t_adj, r_adj)
    roll = np.convolve(hi, np.ones(72) / 72.0, mode="valid")
    hw_s = int(np.argmax(roll))
    hw_s = max(72, min(8760 - 72, (hw_s // 24) * 24))
    return WeatherData(
        city=city, t_db=t_adj, rh=r_adj,
        ghi=np.array(ghi[:8760], dtype=float),
        dni=np.array(dni[:8760], dtype=float),
        dhi=np.array(dhi[:8760], dtype=float),
        wind_speed=np.array(ws[:8760], dtype=float),
        month=np.array(mo[:8760], dtype=int),
        day=np.array(dy[:8760], dtype=int),
        hour=hr_a, heatwave_start_hr=hw_s,
    )


def main() -> None:
    # Standardized urban top-floor corner apartment room (26 m2, SW exposure, 22% WWR)
    room = RoomThermalSpec(
        room_id="Urban_TopCorner", storey_idx=3, is_top_floor=True, is_ground_floor=False,
        floor_area_m2=26.0, height_m=2.7,
        ext_wall_by_dir={"S": 9.8, "W": 9.8, "N": 0.0, "E": 0.0},
        win_by_dir={"S": 3.0, "W": 3.0, "N": 0.0, "E": 0.0},
        has_cross_ventilation=True,
    )
    # Existing urban apartment baseline (average across lightweight 85 / medium 145 / heavy 230 kJ/m2K)
    cm_archetypes = [85.0, 145.0, 230.0]

    cities_out = []
    for stem, name, lon, lat, region, is_gs in GLOBAL_25_CITIES:
        epw = EPW_GLOBAL_DIR / f"{stem}.epw"
        wd0 = load_epw_path(epw, name, uhi_day=1.0, uhi_night=2.5, warming=0.0)
        wd2 = load_epw_path(epw, name, uhi_day=1.0, uhi_night=2.5, warming=2.0)

        h0 = wd0.heatwave_start_hr
        out_t_max = float(wd0.t_db[h0:h0+72].max())
        out_t_min = float(wd0.t_db[h0:h0+72].min())
        out_rh_mean = float(wd0.rh[h0:h0+72].mean())
        diurnal_swing = out_t_max - out_t_min

        def _eval_wd(wd):
            res = {}
            for rid in ["Baseline", "R1_Carbon_AirSeal_Insul", "R3_Passive_CoolRoof_Shade", "R4_CoOpt_Resilient_Decarb"]:
                his, dhrs, tws = [], [], []
                for cm in cm_archetypes:
                    base = ResilienceThermalParams(
                        u_wall=1.15, u_roof=0.85, u_window=3.0, shgc=0.68,
                        infiltration_ach=0.95, lpd_w_m2=9.0, cm_kj_m2k=cm, roof_albedo=0.18, nv_ach_max=0.60,
                    )
                    m = simulate_room_transient_blackout(room, apply_retrofit(base, rid), wd)
                    his.append(m["peak_hi_c"])
                    dhrs.append(m["danger_hours_hi39"])
                    tws.append(m["peak_tw_c"])
                res[rid] = {
                    "peak_hi_c": round(float(np.mean(his)), 2),
                    "danger_hrs": round(float(np.mean(dhrs)), 1),
                    "peak_tw_c": round(float(np.mean(tws)), 2),
                }
            return res

        c0 = _eval_wd(wd0)
        c2 = _eval_wd(wd2)

        r1_maladapt_dhi = round(c0["R1_Carbon_AirSeal_Insul"]["peak_hi_c"] - c0["Baseline"]["peak_hi_c"], 2)
        r4_relief_dhi = round(c0["Baseline"]["peak_hi_c"] - c0["R4_CoOpt_Resilient_Decarb"]["peak_hi_c"], 2)
        r4_res_hi = c0["R4_CoOpt_Resilient_Decarb"]["peak_hi_c"]
        r4_res_hi_2050 = c2["R4_CoOpt_Resilient_Decarb"]["peak_hi_c"]
        r4_res_dhrs = c0["R4_CoOpt_Resilient_Decarb"]["danger_hrs"]
        r4_res_dhrs_2050 = c2["R4_CoOpt_Resilient_Decarb"]["danger_hrs"]

        # Classify into 3 universal physical-policy urban regimes:
        # Regime III (Thermodynamic Ceiling): R4 still hits >= 43.0C Peak HI OR >= 24h Danger under Current UHI
        # Regime II  (Humid Night-Flush Failure): R4 residual Peak HI in [38.5, 43.0) with high humidity (>= 55% RH) or small diurnal swing (< 10C)
        # Regime I   (Temperate Maladaptation Trap): R4 rescues below 38.5C Peak HI (safe!), yet R1 worsens overheating!
        if r4_res_hi >= 43.0 or r4_res_dhrs >= 24.0:
            regime = "Regime III: Thermodynamic Ceiling"
        elif (r4_res_hi >= 38.0) and (out_rh_mean >= 55.0 or diurnal_swing < 10.5):
            regime = "Regime II: Humid Night-Flush Limit"
        else:
            regime = "Regime I: Temperate Maladaptation Trap"

        cities_out.append({
            "city": name,
            "lon": lon,
            "lat": lat,
            "region": region,
            "global_south": is_gs,
            "outdoor_hw_peak_t_c": round(out_t_max, 1),
            "outdoor_hw_min_t_c": round(out_t_min, 1),
            "outdoor_diurnal_swing_c": round(diurnal_swing, 1),
            "outdoor_hw_mean_rh_pct": round(out_rh_mean, 1),
            "current_uhi": c0,
            "warming_2050_plus2c": c2,
            "r1_maladapt_delta_hi_c": r1_maladapt_dhi,
            "r4_cooling_relief_c": r4_relief_dhi,
            "r4_residual_peak_hi_c": r4_res_hi,
            "r4_2050_peak_hi_c": r4_res_hi_2050,
            "r4_residual_danger_hrs": r4_res_dhrs,
            "r4_2050_danger_hrs": r4_res_dhrs_2050,
            "regime": regime,
        })

    # Summary statistics: Global North vs Global South & 3 Regimes
    gn = [c for c in cities_out if not c["global_south"]]
    gs = [c for c in cities_out if c["global_south"]]
    reg_counts = {}
    for c in cities_out:
        reg_counts[c["regime"]] = reg_counts.get(c["regime"], 0) + 1

    summary = {
        "n_cities": len(cities_out),
        "n_maladaptive_r1_cities": sum(1 for c in cities_out if c["r1_maladapt_delta_hi_c"] > 0.5),
        "mean_r1_maladapt_dhi_all_c": round(float(np.mean([c["r1_maladapt_delta_hi_c"] for c in cities_out])), 2),
        "global_north_mean_r1_dhi_c": round(float(np.mean([c["r1_maladapt_delta_hi_c"] for c in gn])), 2),
        "global_south_mean_r1_dhi_c": round(float(np.mean([c["r1_maladapt_delta_hi_c"] for c in gs])), 2),
        "global_north_r4_residual_dhrs": round(float(np.mean([c["r4_residual_danger_hrs"] for c in gn])), 1),
        "global_south_r4_residual_dhrs": round(float(np.mean([c["r4_residual_danger_hrs"] for c in gs])), 1),
        "global_north_r4_2050_dhrs": round(float(np.mean([c["r4_2050_danger_hrs"] for c in gn])), 1),
        "global_south_r4_2050_dhrs": round(float(np.mean([c["r4_2050_danger_hrs"] for c in gs])), 1),
        "regime_counts": reg_counts,
    }

    OUT_JSON.write_text(json.dumps({"summary": summary, "cities": cities_out}, indent=2), encoding="utf-8")
    print("=== GLOBAL 25-CITY SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\n=== PER-CITY REGIME TABLE ===")
    for c in sorted(cities_out, key=lambda x: -x["r4_residual_peak_hi_c"]):
        print(
            f"  {c['city']:13s} ({'GS' if c['global_south'] else 'GN'}) | "
            f"BaseHI={c['current_uhi']['Baseline']['peak_hi_c']:5.1f}C | "
            f"R1_dHI={c['r1_maladapt_delta_hi_c']:+5.1f}C | "
            f"R4_HI={c['r4_residual_peak_hi_c']:5.1f}C (2050:{c['r4_2050_peak_hi_c']:5.1f}C) | "
            f"R4_DH={c['r4_residual_danger_hrs']:4.1f}h (2050:{c['r4_2050_danger_hrs']:4.1f}h) | {c['regime']}"
        )


if __name__ == "__main__":
    main()
