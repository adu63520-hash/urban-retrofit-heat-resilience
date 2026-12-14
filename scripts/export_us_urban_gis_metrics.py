#!/usr/bin/env python3
"""
Compute State-Level U.S. Urban GIS Choropleth Metrics from Real EIA RECS 2020
Urban Microdata (UATYP10 in U, C; N = 14,415 urban homes representing 100.44M units)
to project urban blackout risk, R1 maladaptation, and socioeconomic equity disparities
directly onto a U.S. GIS map for Nature Cities Figure 5.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np

from scripts.run_tier2_tier3_urban_policy import (
    RECS_CSV,
    _f,
    load_recs_urban_arrays,
    simulate_stock_vectorized,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "outputs" / "us_urban_gis_state_metrics.json"


def main() -> None:
    # Extract state_name aligned with load_recs_urban_arrays filter
    state_names = []
    state_postals = []
    with open(RECS_CSV, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("UATYP10") not in ("U", "C"):
                continue
            if _f(r, "TOTSQFT_EN", 0.0) <= 100.0 or _f(r, "TOTALBTU", 0.0) <= 0.0 or _f(r, "NWEIGHT", 0.0) <= 0.0:
                continue
            state_names.append(r.get("state_name", "").strip())
            state_postals.append(r.get("state_postal", "").strip())

    data = load_recs_urban_arrays()
    assert len(state_names) == data["n"], "State array mismatch!"
    state_arr = np.array(state_names)

    sim_curr = simulate_stock_vectorized(data, uhi_day_c=1.0, uhi_night_c=2.5, climate_warming_c=0.0)
    sim_2050 = simulate_stock_vectorized(data, uhi_day_c=1.0, uhi_night_c=2.5, climate_warming_c=2.0)

    w = data["nweight"]
    base_d = sim_curr["Baseline"]["is_danger"].astype(float)
    r4_d = sim_curr["R4_CoOpt_Resilient_Decarb"]["is_danger"].astype(float)
    r4_d50 = sim_2050["R4_CoOpt_Resilient_Decarb"]["is_danger"].astype(float)
    r1_mal = (
        (sim_curr["R1_Carbon_AirSeal_Insul"]["peak_hi"] > sim_curr["Baseline"]["peak_hi"] + 0.5)
        | (sim_curr["R1_Carbon_AirSeal_Insul"]["danger_hrs"] > sim_curr["Baseline"]["danger_hrs"])
    ).astype(float)
    r1_dhi = sim_curr["R1_Carbon_AirSeal_Insul"]["peak_hi"] - sim_curr["Baseline"]["peak_hi"]
    lifted = ((sim_curr["Baseline"]["is_danger"]) & (~sim_curr["R4_CoOpt_Resilient_Decarb"]["is_danger"])).astype(float)
    low_inc = data["low_inc"] == 1
    non_low = ~low_inc
    vuln = data["vuln_flag"] == 1

    states_out = {}
    for st in sorted(set(state_names)):
        m = state_arr == st
        ws = w[m]
        W = float(ws.sum())
        if W <= 0:
            continue
        # Low-income vs higher-income maladaptation gap (equity disparity!)
        m_li = m & low_inc
        m_hi = m & non_low
        li_mal = 100.0 * float((w[m_li] * r1_mal[m_li]).sum()) / (float(w[m_li].sum()) + 1e-9)
        hi_mal = 100.0 * float((w[m_hi] * r1_mal[m_hi]).sum()) / (float(w[m_hi].sum()) + 1e-9)
        li_r4 = 100.0 * float((w[m_li] * r4_d[m_li]).sum()) / (float(w[m_li].sum()) + 1e-9)
        hi_r4 = 100.0 * float((w[m_hi] * r4_d[m_hi]).sum()) / (float(w[m_hi].sum()) + 1e-9)

        states_out[st] = {
            "n_records": int(m.sum()),
            "urban_homes_millions": round(W / 1e6, 3),
            "base_danger_pct": round(100.0 * float((ws * base_d[m]).sum()) / W, 2),
            "r1_maladaptation_pct": round(100.0 * float((ws * r1_mal[m]).sum()) / W, 2),
            "r1_mean_delta_hi_c": round(float((ws * r1_dhi[m]).sum()) / W, 2),
            "r4_residual_danger_pct": round(100.0 * float((ws * r4_d[m]).sum()) / W, 2),
            "r4_2050_danger_pct": round(100.0 * float((ws * r4_d50[m]).sum()) / W, 2),
            "r4_lifted_millions": round(float((ws * lifted[m]).sum()) / 1e6, 3),
            "low_inc_maladapt_pct": round(li_mal, 2),
            "non_low_maladapt_pct": round(hi_mal, 2),
            "equity_maladapt_gap_pp": round(li_mal - hi_mal, 2),
            "equity_r4_danger_gap_pp": round(li_r4 - hi_r4, 2),
            "vuln_danger_millions": round(float((w[m & vuln] * base_d[m & vuln]).sum()) / 1e6, 3),
        }

    OUT_JSON.write_text(json.dumps(states_out, indent=2), encoding="utf-8")
    print(f"[Saved] {OUT_JSON} ({len(states_out)} states/DC)")
    # Print top 8 states by maladaptation and top 8 by equity gap
    top_mal = sorted(states_out.items(), key=lambda x: -x[1]["r1_maladaptation_pct"])[:6]
    top_eq = sorted(states_out.items(), key=lambda x: -x[1]["equity_maladapt_gap_pp"])[:6]
    print("Top maladaptation states:", [(k, v["r1_maladaptation_pct"], v["equity_maladapt_gap_pp"]) for k, v in top_mal])
    print("Top low-income equity gap states:", [(k, v["equity_maladapt_gap_pp"], v["low_inc_maladapt_pct"]) for k, v in top_eq])


if __name__ == "__main__":
    main()
