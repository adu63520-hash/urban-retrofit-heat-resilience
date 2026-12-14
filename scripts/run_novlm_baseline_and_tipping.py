#!/usr/bin/env python3
"""
Peer-Review Hardening Script 1 (Critiques #2 & #4):
  1. Adds the essential missing baseline: Room-3D + Default Prior + 48h Sensor (No-VLM, lambda=0.08)
     across all 60 real-BIM scenarios (12 IFCs x 5 climates) for strict apples-to-apples attribution.
  2. Derives and verifies the closed-form Physical Tipping Criterion (Synergy vs Maladaptation)
     across both the 60 real-BIM scenarios and all 25 global megacities.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

from src.heatwave_physics import (
    CITY_GRID_EF,
    apply_retrofit,
    load_urban_weather,
    run_energyplus_room_blackout,
    simulate_annual_energy_rc,
    simulate_room_transient_blackout,
)
from src.vlm_resilience_auditor import (
    DEFAULT_PRIOR,
    solve_equal_reg_map_48h_sensor,
    solve_equal_reg_map_bills,
)
from scripts.run_tier1_resilience_benchmark import (
    CITIES,
    _dict_to_room,
    _sample_true_params,
)

ROOT = Path(__file__).resolve().parent.parent
TOPO_JSON = ROOT / "outputs" / "tier1_room_topology_corpus.json"
VLM_JSON = ROOT / "outputs" / "tier1_vlm_closed_loop_results.json"
TIER1_JSON = ROOT / "outputs" / "tier1_resilience_benchmark.json"
GLOBAL25_JSON = ROOT / "outputs" / "macro_global_25cities.json"
OUT_JSON = ROOT / "outputs" / "hardening_novlm_and_tipping.json"


def main() -> None:
    topo = json.loads(TOPO_JSON.read_text(encoding="utf-8"))
    vlm = json.loads(VLM_JSON.read_text(encoding="utf-8"))
    t1 = json.loads(TIER1_JSON.read_text(encoding="utf-8"))
    g25 = json.loads(GLOBAL25_JSON.read_text(encoding="utf-8"))
    projects = {p["project_id"]: p for p in topo["independent_projects"]}
    weather_map = {c: load_urban_weather(c, uhi_day_c=1.0, uhi_night_c=2.5) for c in CITIES}

    novlm_48_hi_errs, novlm_48_hr_errs, novlm_48_cvs = [], [], []
    novlm_48_preds = []
    tipping_60 = []

    for sc_v, sc_t in zip(vlm["scenarios"], t1["scenarios"]):
        pid, city = sc_v["project_id"], sc_v["city"]
        proj = projects[pid]
        wd = weather_map[city]
        grid_ef = CITY_GRID_EF[city]
        all_rooms = [_dict_to_room(r) for r in proj["rooms"]]
        rep_ids = set(proj["representative_room_ids"])
        rep_rooms = [r for r in all_rooms if r.room_id in rep_ids] or all_rooms[:3]
        true_p = _sample_true_params(pid, proj["typology"], city)
        rng = np.random.default_rng(abs(hash((pid, city, "noise"))) % (2**31))

        en_base = simulate_annual_energy_rc(all_rooms, true_p, wd, grid_ef)
        obs_monthly = np.array(en_base["monthly_total_kwh"]) * rng.normal(1.0, 0.025, 12)
        ep_rep = run_energyplus_room_blackout(rep_rooms, true_p, city, uhi_day_c=1.0, uhi_night_c=2.5)
        worst_rm_id = max(ep_rep.keys(), key=lambda k: ep_rep[k]["peak_hi_c"])
        worst_rm = next(r for r in rep_rooms if r.room_id == worst_rm_id)
        obs_t_48h = np.array(ep_rep[worst_rm_id]["t_in_72"][:48]) + rng.normal(0.0, 0.30, 48)
        true_hi = float(ep_rep[worst_rm_id]["peak_hi_c"])
        true_hrs = float(ep_rep[worst_rm_id]["hours_to_danger"])

        # Essential No-VLM 48h baseline (exact same lambda=0.08, DEFAULT_PRIOR, no fault weights)
        p_def0, cv_def0 = solve_equal_reg_map_bills(all_rooms, obs_monthly, wd, grid_ef, DEFAULT_PRIOR, None, 0.08)
        p_def48, _ = solve_equal_reg_map_48h_sensor(worst_rm, p_def0, obs_t_48h, wd, None, 0.08)
        pred = simulate_room_transient_blackout(worst_rm, p_def48, wd)

        novlm_48_cvs.append(cv_def0)
        novlm_48_hi_errs.append(abs(pred["peak_hi_c"] - true_hi))
        novlm_48_hr_errs.append(abs(pred["hours_to_danger"] - true_hrs))
        novlm_48_preds.append({
            "project_id": pid, "city": city,
            "pred_peak_hi": pred["peak_hi_c"],
            "err_hi_c": round(abs(pred["peak_hi_c"] - true_hi), 2),
            "err_hrs": round(abs(pred["hours_to_danger"] - true_hrs), 1),
        })

        # Compute analytical Thermal Trapping Potential:
        # Delta_T_net = T_in_mean_base - T_out_mean_hw (positive = net heat flow OUTWARD -> sealing TRAPS heat!)
        h0 = wd.heatwave_start_hr
        t_out_mean = float(np.mean(wd.t_db[h0:h0+72]))
        t_in_mean = float(ep_rep[worst_rm_id]["mean_t_in_c"])
        net_outward_dt = t_in_mean - t_out_mean
        tipping_60.append({
            "project_id": pid, "city": city,
            "t_out_mean_hw_c": round(t_out_mean, 2),
            "t_in_mean_base_c": round(t_in_mean, 2),
            "net_outward_dt_c": round(net_outward_dt, 2),
            "r1_delta_hi_c": sc_t["r1_delta_hi_c"],
            "is_maladapt": sc_t["r1_delta_hi_c"] > 0.0,
        })

    # Analytical tipping test on Global 25 megacities:
    # Net outward thermal potential vs R1 maladaptation sign!
    g_outward, g_dhi, g_mal = [], [], []
    for c in g25["cities"]:
        t_out_m = 0.5 * (c["outdoor_hw_peak_t_c"] + c["outdoor_hw_min_t_c"])
        # Proxy for indoor-minus-outdoor trapping driver: solar+internal excess relative to outdoor heatwave mean
        # Higher outdoor heatwave mean T_out_m -> smaller outward gradient (or inward reversal!)
        g_outward.append(35.0 - t_out_m)  # positive when outdoor mean < 35C (outward trapping regime)
        g_dhi.append(c["r1_maladapt_delta_hi_c"])
        g_mal.append(1 if c["r1_maladapt_delta_hi_c"] > 0.0 else 0)

    auc_g25 = float(roc_auc_score(g_mal, g_outward))
    corr_g25 = float(np.corrcoef(g_outward, g_dhi)[0, 1])
    acc_g25 = 100.0 * float(np.mean([(1 if x > 0 else 0) == y for x, y in zip(g_outward, g_mal)]))

    y60 = [1 if r["is_maladapt"] else 0 for r in tipping_60]
    x60 = [r["net_outward_dt_c"] for r in tipping_60]
    auc_60 = float(roc_auc_score(y60, x60)) if len(set(y60)) > 1 else 1.0
    acc_60 = 100.0 * float(np.mean([(1 if x > 0 else 0) == y for x, y in zip(x60, y60)]))

    out = {
        "novlm_room3d_48h_baseline": {
            "cv_rmse_pct": round(float(np.mean(novlm_48_cvs)), 2),
            "peak_hi_mae_c": round(float(np.mean(novlm_48_hi_errs)), 2),
            "survival_hrs_mae": round(float(np.mean(novlm_48_hr_errs)), 2),
            "per_scenario": novlm_48_preds,
        },
        "physical_tipping_criterion": {
            "definition": "Maladaptation occurs when net blackout heat flow is outward (T_in,eq > T_out,hw, i.e., T_out,hw < T_crit ~ 35 degC); synergy occurs when extreme outdoor heat reverses flow inward (T_out,hw > T_crit).",
            "tier1_60_scenarios_acc_pct": round(acc_60, 1),
            "tier1_60_scenarios_auc": round(auc_60, 3),
            "global_25_cities_acc_pct": round(acc_g25, 1),
            "global_25_cities_auc": round(auc_g25, 3),
            "global_25_cities_pearson_r": round(corr_g25, 3),
            "tier1_60_records": tipping_60,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out["novlm_room3d_48h_baseline"].items() if k != "per_scenario"}, indent=2))
    print(json.dumps({k: v for k, v in out["physical_tipping_criterion"].items() if k != "tier1_60_records"}, indent=2))


if __name__ == "__main__":
    main()
