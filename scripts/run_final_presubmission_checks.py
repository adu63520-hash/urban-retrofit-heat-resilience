#!/usr/bin/env python3
"""
Pre-Submission Final Quantitative Checks (Items 3 & 4 of Peer-Review Round 2):
  1. Independent Two-Node Surrogate vs. Multi-Zone EnergyPlus 26.2 Cross-Validation
     across all 60 real-BIM scenarios (12 IFCs x 5 U.S. climates) — Peak HI MAE,
     Pearson r, bias, and R1 maladaptation sign agreement (%).
  2. National U.S. Physical-Parameter + RECS Survey Replicate 500-Draw Monte Carlo
     (perturbing Cm +/-30%, U-values +/-25%, ACH +/-30%, SHGC +/-25%, night-flush
     behavior +/-40%, outdoor heatwave +/-1.5 C, and 60 EIA jackknife replicate weights)
     to verify whether the 65.3% maladaptation and 31.1% R4 residual danger conclusions
     hold under broad physical modeling uncertainty.
  3. Complete `Room-3D + 48 h + CRC (No-VLM)` benchmark in both Nested LOBO CRC
     (FN risk, FP rate, sensor trigger rate) and 500-draw $10B Municipal Policy Budget
     allocation (lifted homes, CO2 abated, maladaptation %, paired diff vs Full CL-VLM).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from src.heatwave_physics import (
    _directional_solar_wm2,
    apply_retrofit,
    heat_index_c,
    load_urban_weather,
    sat_vapor_pressure_hpa,
    simulate_room_transient_blackout,
)
from scripts.run_tier1_resilience_benchmark import (
    CITIES,
    _dict_to_room,
    _sample_true_params,
)
from scripts.run_tier1_vlm_closed_loop import run_lobo_crc_comparison
from scripts.run_tier2_tier3_urban_policy import (
    load_recs_urban_arrays,
    simulate_stock_vectorized,
)
from scripts.run_recs_jackknife_and_mc500 import load_replicate_weights_and_states

ROOT = Path(__file__).resolve().parent.parent
TOPO_JSON = ROOT / "outputs" / "tier1_room_topology_corpus.json"
TIER1_JSON = ROOT / "outputs" / "tier1_resilience_benchmark.json"
VLM_JSON = ROOT / "outputs" / "tier1_vlm_closed_loop_results.json"
NOVLM_JSON = ROOT / "outputs" / "hardening_novlm_and_tipping.json"
OUT_JSON = ROOT / "outputs" / "final_presubmission_checks.json"


def check1_twonode_vs_energyplus() -> dict:
    """Independent validation of our implicit 2-node surrogate vs EnergyPlus 26.2 (60 scenarios)."""
    topo = json.loads(TOPO_JSON.read_text(encoding="utf-8"))
    t1 = json.loads(TIER1_JSON.read_text(encoding="utf-8"))
    projs = {p["project_id"]: p for p in topo["independent_projects"]}
    weather_map = {c: load_urban_weather(c, uhi_day_c=1.0, uhi_night_c=2.5) for c in CITIES}

    ep_base_hi, sur_base_hi = [], []
    ep_r1_delta, sur_r1_delta = [], []
    sign_agree = []

    for sc in t1["scenarios"]:
        pid, city = sc["project_id"], sc["city"]
        proj = projs[pid]
        wd = weather_map[city]
        all_rooms = [_dict_to_room(r) for r in proj["rooms"]]
        rep_ids = set(proj.get("representative_room_ids", []))
        rep_rooms = [r for r in all_rooms if r.room_id in rep_ids] or all_rooms[:3]
        true_p = _sample_true_params(pid, proj["typology"], city)

        s_reps = [(r, simulate_room_transient_blackout(r, true_p, wd)) for r in rep_rooms]
        worst_rm, s_base = max(s_reps, key=lambda x: x[1]["peak_hi_c"])
        s_r1 = simulate_room_transient_blackout(worst_rm, apply_retrofit(true_p, "R1_Carbon_AirSeal_Insul"), wd)

        ep_b = float(sc["true_base_worst_peak_hi"])
        su_b = float(s_base["peak_hi_c"])
        ep_d = float(sc["r1_delta_hi_c"])
        su_d = float(s_r1["peak_hi_c"] - s_base["peak_hi_c"])

        ep_base_hi.append(ep_b)
        sur_base_hi.append(su_b)
        ep_r1_delta.append(ep_d)
        sur_r1_delta.append(su_d)
        sign_agree.append((ep_d > 0.0) == (su_d > 0.0))

    ep_b_arr, su_b_arr = np.array(ep_base_hi), np.array(sur_base_hi)
    ep_d_arr, su_d_arr = np.array(ep_r1_delta), np.array(sur_r1_delta)
    mae = float(np.mean(np.abs(su_b_arr - ep_b_arr)))
    rmse = float(np.sqrt(np.mean((su_b_arr - ep_b_arr) ** 2)))
    bias = float(np.mean(su_b_arr - ep_b_arr))
    r_hi = float(np.corrcoef(ep_b_arr, su_b_arr)[0, 1])
    r_delta = float(np.corrcoef(ep_d_arr, su_d_arr)[0, 1])

    return {
        "n_scenarios": len(ep_base_hi),
        "baseline_peak_hi_mae_c": round(mae, 2),
        "baseline_peak_hi_rmse_c": round(rmse, 2),
        "baseline_peak_hi_bias_c": round(bias, 2),
        "baseline_peak_hi_pearson_r": round(r_hi, 3),
        "r1_maladaptation_sign_agreement_pct": round(100.0 * float(np.mean(sign_agree)), 1),
        "r1_delta_hi_pearson_r": round(r_delta, 3),
    }


def _fast_blackout_only_3ret(data: dict, city_cache: dict, t_shift: float) -> dict:
    """Exact bit-for-bit vectorized 72h blackout kernel for Baseline, R1, and R4 using pre-cached EPW weather."""
    n = data["n"]
    rids = ("Baseline", "R1_Carbon_AirSeal_Insul", "R4_CoOpt_Resilient_Decarb")
    out = {rid: {"peak_hi": np.zeros(n), "danger_hrs": np.zeros(n), "is_danger": np.zeros(n, dtype=bool)} for rid in rids}

    for city, cc in city_cache.items():
        idx = cc["idx"]
        m = len(idx)
        a_rm, vol_rm, a_wall_rm, a_win_rm, a_roof_rm = cc["a_rm"], cc["vol_rm"], cc["a_wall_rm"], cc["a_win_rm"], cc["a_roof_rm"]
        has_ac = cc["has_ac"]
        t_ground = cc["t_ground"] + t_shift
        t_out_seq = cc["t_out_seq"] + t_shift
        e_out_seq = cc["e_out_seq"]  # humidity conservation under warming perturbation
        sol_sw = cc["sol_sw"]
        sol_roof = cc["sol_roof"]
        n_steps = len(t_out_seq)
        cross_mult = data["has_cross_vent"][idx]
        h_ground = cc["h_ground"]

        for rid in rids:
            u_w = data["u_wall"][idx].copy()
            u_r = data["u_roof"][idx].copy()
            u_g = data["u_win"][idx].copy()
            shgc = data["shgc"][idx].copy()
            ach = data["ach"][idx].copy()
            albedo = data["roof_albedo"][idx].copy()
            cm = data["cm"][idx].copy()
            lpd = data["lpd"][idx].copy()
            nv_max = np.full(m, 0.45)

            if rid == "R1_Carbon_AirSeal_Insul":
                u_w = np.minimum(u_w, 0.22)
                u_r = np.minimum(u_r, 0.18)
                ach = np.minimum(ach, 0.20)
                nv_max = np.full(m, 0.20)
            elif rid == "R4_CoOpt_Resilient_Decarb":
                u_w = np.minimum(u_w, 0.24)
                u_r = np.minimum(u_r, 0.18)
                albedo = np.maximum(albedo, 0.72)
                shgc = np.minimum(shgc, 0.22)
                u_g = np.minimum(u_g, 1.30)
                ach = np.minimum(ach, 0.28)
                nv_max = np.full(m, 3.2)

            h_wall = u_w * a_wall_rm
            h_roof = u_r * a_roof_rm
            h_win = u_g * a_win_rm
            c_mass = cm * 1000.0 * a_rm * 2.2
            h_am = 14.0 * a_rm
            c_air = 1200.0 * vol_rm * 3.5
            nv_cap = nv_max * cross_mult
            alpha_roof = 1.0 - albedo

            t_air = np.where(has_ac, 24.5, t_out_seq[0])
            t_mass = t_air.copy()
            e_in = np.where(has_ac, np.minimum(e_out_seq[0], 0.52 * sat_vapor_pressure_hpa(24.5)), e_out_seq[0])
            t_blk = np.zeros((72, m))
            rh_blk = np.zeros((72, m))
            dt = 1800.0

            for step in range(n_steps):
                is_blk = step >= 72
                t_o, e_o, s_sw, s_rf = t_out_seq[step], e_out_seq[step], sol_sw[step], sol_roof[step]
                q_sol_win = a_win_rm * s_sw * shgc
                q_wall_sol = a_wall_rm * u_w * (0.04 * 0.62 * s_sw)
                q_roof_sol = a_roof_rm * u_r * (0.04 * alpha_roof * s_rf)
                q_int = ((0.25 * lpd + 3.2) if is_blk else (lpd + 3.2)) * a_rm
                q_air_g = 0.35 * (q_sol_win + q_int) + q_wall_sol + q_roof_sol
                q_mass_g = 0.65 * (q_sol_win + q_int)
                for _ in range(2):
                    ach_eff = ach
                    if is_blk:
                        can_nv = (t_o < t_air - 1.0) & (t_air > 25.0)
                        ach_eff = np.where(can_nv, ach + nv_cap, ach)
                    h_tr = h_wall + h_roof + h_win + 0.34 * vol_rm * ach_eff
                    a11 = c_air / dt + h_tr + h_ground + h_am
                    a22 = c_mass / dt + h_am
                    b1 = (c_air / dt) * t_air + h_tr * t_o + h_ground * t_ground + q_air_g
                    b2 = (c_mass / dt) * t_mass + q_mass_g
                    det = a11 * a22 - h_am * h_am
                    t_air = (b1 * a22 + h_am * b2) / det
                    t_mass = (a11 * b2 + h_am * b1) / det
                    if not is_blk:
                        cool_on = has_ac & (t_air > 24.5)
                        t_air = np.where(cool_on, 24.5, t_air)
                        e_in = np.where(cool_on, np.minimum(e_in, 0.52 * sat_vapor_pressure_hpa(24.5)), e_in)
                    tau_m = np.maximum(0.08, ach_eff) / 3600.0
                    e_in = e_in + (e_o - e_in) * (1.0 - np.exp(-tau_m * dt)) + 0.000045 * dt
                if is_blk and (step - 72) < 72:
                    bi = step - 72
                    t_blk[bi] = t_air
                    rh_blk[bi] = np.clip(100.0 * e_in / np.maximum(sat_vapor_pressure_hpa(t_air), 1e-6), 8.0, 98.0)

            hi_blk = heat_index_c(t_blk, rh_blk)
            peak_hi = np.max(hi_blk, axis=0)
            danger_hrs = np.sum(hi_blk >= 39.4, axis=0)
            out[rid]["peak_hi"][idx] = peak_hi
            out[rid]["danger_hrs"][idx] = danger_hrs
            out[rid]["is_danger"][idx] = (danger_hrs >= 4.0) | (peak_hi >= 40.6)
    return out


def check2_national_physical_mc(data: dict, w_rep: np.ndarray, n_draws: int = 500) -> dict:
    """
    500-draw National Physical-Parameter + RECS Replicate Weight Monte Carlo on all 14,415 homes.
    Perturbs Cm (+/-30%), U-wall/U-roof (+/-25%), ACH (+/-30%), SHGC (+/-25%),
    operable cross-ventilation/night-flush (+/-40%), and outdoor heatwave severity (+/-1.5 C).
    """
    # Pre-cache city weather & static geometry ONCE (100x faster!)
    city_cache = {}
    for city in set(data["cities"].tolist()):
        idx = np.where(data["cities"] == city)[0]
        if len(idx) == 0:
            continue
        wd = load_urban_weather(city, uhi_day_c=1.0, uhi_night_c=2.5, climate_warming_c=0.0)
        sol = _directional_solar_wm2(wd)
        h0 = max(72, wd.heatwave_start_hr)
        s_idx, e_idx = h0 - 72, min(8760, h0 + 72)
        a_home = data["area_m2"][idx]
        a_rm = np.clip(a_home * 0.24, 14.0, 42.0)
        perim_rm = 2.0 * np.sqrt(a_rm)
        t_out_seq = wd.t_db[s_idx:e_idx]
        e_out_seq = (wd.rh[s_idx:e_idx] / 100.0) * sat_vapor_pressure_hpa(t_out_seq)
        city_cache[city] = {
            "idx": idx,
            "a_rm": a_rm,
            "vol_rm": a_rm * 2.65,
            "a_wall_rm": perim_rm * 2.65 * 0.78,
            "a_win_rm": perim_rm * 2.65 * 0.22,
            "a_roof_rm": a_rm * data["is_top_floor"][idx],
            "h_ground": np.where(data["is_top_floor"][idx] < 0.5, 0.0, 0.18 * a_rm),
            "has_ac": (data["aircond"][idx] == 1) & (data["noac_issue"][idx] == 0),
            "t_ground": float(np.mean(wd.t_db)) + 2.0,
            "t_out_seq": t_out_seq,
            "e_out_seq": e_out_seq,
            "sol_sw": 0.5 * sol["S"][s_idx:e_idx] + 0.5 * sol["W"][s_idx:e_idx],
            "sol_roof": sol["Roof"][s_idx:e_idx],
        }

    rng = np.random.default_rng(202612)
    base_danger_l, r1_mal_l, r4_danger_l, lowinc_r1_mal_l = [], [], [], []
    low_inc_m = data["low_inc"].astype(bool)

    for draw in range(n_draws):
        d_pert = dict(data)
        d_pert["cm"] = np.clip(data["cm"] * rng.uniform(0.70, 1.30), 40.0, 360.0)
        d_pert["u_wall"] = np.clip(data["u_wall"] * rng.uniform(0.75, 1.25), 0.15, 2.5)
        d_pert["u_roof"] = np.clip(data["u_roof"] * rng.uniform(0.75, 1.25), 0.12, 2.2)
        d_pert["ach"] = np.clip(data["ach"] * rng.uniform(0.70, 1.30), 0.15, 2.5)
        d_pert["shgc"] = np.clip(data["shgc"] * rng.uniform(0.75, 1.25), 0.25, 0.90)
        d_pert["has_cross_vent"] = np.clip(data["has_cross_vent"] * rng.uniform(0.60, 1.40), 0.10, 1.40)
        t_shift = float(rng.uniform(-1.5, 1.5))

        sim_d = _fast_blackout_only_3ret(d_pert, city_cache, t_shift=t_shift)
        w = w_rep[:, draw % 60]
        w_sum = float(w.sum()) + 1e-12

        b_dan = sim_d["Baseline"]["is_danger"].astype(float)
        r1_mal = ((sim_d["R1_Carbon_AirSeal_Insul"]["peak_hi"] > sim_d["Baseline"]["peak_hi"] + 0.5)
                  | (sim_d["R1_Carbon_AirSeal_Insul"]["danger_hrs"] > sim_d["Baseline"]["danger_hrs"])).astype(float)
        r4_dan = sim_d["R4_CoOpt_Resilient_Decarb"]["is_danger"].astype(float)

        base_danger_l.append(100.0 * float((w * b_dan).sum()) / w_sum)
        r1_mal_l.append(100.0 * float((w * r1_mal).sum()) / w_sum)
        r4_danger_l.append(100.0 * float((w * r4_dan).sum()) / w_sum)
        lowinc_r1_mal_l.append(100.0 * float((w[low_inc_m] * r1_mal[low_inc_m]).sum()) / (float(w[low_inc_m].sum()) + 1e-12))
        if (draw + 1) % 100 == 0:
            print(f"    [MC draw {draw+1}/{n_draws}] R1 maladapt={np.mean(r1_mal_l):.1f}%, R4 danger={np.mean(r4_danger_l):.1f}%", flush=True)

    def _summ(arr):
        a = np.array(arr)
        return {
            "mean": round(float(np.mean(a)), 1),
            "sd": round(float(np.std(a)), 1),
            "ci95": [round(float(np.percentile(a, 2.5)), 1), round(float(np.percentile(a, 97.5)), 1)],
            "min": round(float(np.min(a)), 1),
            "max": round(float(np.max(a)), 1),
        }

    return {
        "n_draws": n_draws,
        "perturbations": "Cm +/-30%, U +/-25%, ACH +/-30%, SHGC +/-25%, cross-vent +/-40%, heatwave +/-1.5C, RECS 60-rep weights",
        "all_urban_base_danger_pct": _summ(base_danger_l),
        "all_urban_r1_maladaptation_pct": _summ(r1_mal_l),
        "all_urban_r4_residual_danger_pct": _summ(r4_danger_l),
        "low_income_r1_maladaptation_pct": _summ(lowinc_r1_mal_l),
    }


def check3_novlm_crc_and_policy(data: dict, sim: dict, w_rep: np.ndarray, n_mc: int = 500) -> dict:
    """
    1. Exact LOBO CRC for Room-3D + 48 h (No-VLM) alongside Full CL-VLM + 48 h.
    2. 500-draw $10B Municipal Policy Budget comparison explicitly including
       `Room3D_48h_NoVLM_CRC` ($137/home effective cost = $147 minus $10 VLM compute/ops).
    """
    vlm = json.loads(VLM_JSON.read_text(encoding="utf-8"))
    novlm = json.loads(NOVLM_JSON.read_text(encoding="utf-8"))
    novlm_map = {(r["project_id"], r["city"]): r["pred_peak_hi"] for r in novlm["novlm_room3d_48h_baseline"]["per_scenario"]}

    # Attach pred_novlm_48h_peak_hi to the 60 scenario records
    recs = []
    for r in vlm["scenarios"]:
        rc = dict(r)
        rc["pred_novlm_48h_peak_hi"] = novlm_map[(r["project_id"], r["city"])]
        recs.append(rc)

    # Run identical LOBO CRC evaluator on Room-3D + 48 h (No-VLM)
    alphas = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    buildings = sorted(set(r["project_id"] for r in recs))
    n_cal = len(buildings) - 1
    deltas = np.linspace(-2.0, 14.0, 161)

    novlm_crc = []
    for alpha in alphas:
        fn_l, fp_l, trig_l, d_l = [], [], [], []
        for b_test in buildings:
            cal_b = [b for b in buildings if b != b_test]
            best_d = float(deltas[-1])
            feasible = False
            for d in deltas:
                losses = []
                for cb in cal_b:
                    sub = [r for r in recs if r["project_id"] == cb]
                    pos = [r for r in sub if r["true_is_danger"]]
                    losses.append(0.0 if not pos else sum(1 for r in pos if (r["pred_novlm_48h_peak_hi"] + d) < 39.4) / len(pos))
                if (sum(losses) + 1.0) / (n_cal + 1.0) <= alpha:
                    best_d = float(d)
                    feasible = True
                    break
            d_l.append(best_d)
            tsub = [r for r in recs if r["project_id"] == b_test]
            pos_t = [r for r in tsub if r["true_is_danger"]]
            neg_t = [r for r in tsub if not r["true_is_danger"]]
            if not feasible:
                fn_l.append(0.0)
                if neg_t:
                    fp_l.append(1.0)
                trig_l.append(1.0)
            else:
                fn_l.append(0.0 if not pos_t else sum(1 for r in pos_t if (r["pred_novlm_48h_peak_hi"] + best_d) < 39.4) / len(pos_t))
                if neg_t:
                    fp_l.append(sum(1 for r in neg_t if (r["pred_novlm_48h_peak_hi"] + best_d) >= 39.4) / len(neg_t))
                n_trig = sum(1 for r in tsub if (39.4 - max(best_d, 1.5)) <= r["pred_novlm_48h_peak_hi"] <= (39.4 + 3.0))
                trig_l.append(n_trig / max(1, len(tsub)))
        novlm_crc.append({
            "alpha": alpha,
            "empirical_fn_risk_pct": round(100.0 * float(np.mean(fn_l)), 2),
            "false_positive_pct": round(100.0 * float(np.mean(fp_l)), 2) if fp_l else 0.0,
            "sensor_trigger_pct": round(100.0 * float(np.mean(trig_l)), 2),
            "mean_safety_margin_c": round(float(np.mean(d_l)), 2),
        })

    # 2. 500-draw $10B Municipal Policy Budget with Room3D_48h_NoVLM_CRC included!
    n = data["n"]
    base_co2 = sim["Baseline"]["annual_co2_kg"]
    base_danger = sim["Baseline"]["is_danger"]
    base_hi = sim["Baseline"]["peak_hi"]
    vuln_mult = np.where(data["extreme_vuln"] == 1, 2.5, np.where(data["vuln_flag"] == 1, 1.6, 1.0))

    cands = ["R1_Carbon_AirSeal_Insul", "R2_Carbon_HeatPump", "R3_Passive_CoolRoof_Shade", "R4_CoOpt_Resilient_Decarb"]
    co2_sav = np.vstack([np.maximum(0.0, base_co2 - sim[r]["annual_co2_kg"]) for r in cands])
    res_lifted = np.vstack([(base_danger & (~sim[r]["is_danger"])).astype(float) for r in cands])
    hi_red = np.vstack([np.maximum(0.0, base_hi - sim[r]["peak_hi"]) for r in cands])
    maladapt = np.vstack([((sim[r]["peak_hi"] > base_hi + 0.5) | (sim[r]["danger_hrs"] > sim["Baseline"]["danger_hrs"])).astype(float) for r in cands])
    capex = np.vstack([sim[r]["capex_usd"] for r in cands])

    budget = 10e9
    pool_homes = 10.0e6
    # Effective cost for Room3D_48h_NoVLM_CRC: $137/home (no VLM compute/orchestration, same 10% selective 48h logger trigger)
    # Estimation noise: 0.10 (slightly higher than Full CL-VLM's 0.09 due to 10.42 h vs 9.45 h survival MAE & 2.48% vs 2.39% CV-RMSE)
    regimes = [
        ("Carbon_Only_Oracle", 150.0, 0.05, False, True),
        ("Pure_VLM_Heuristic", 0.0, 0.55, True, False),
        ("Traditional_Full_Audit", 1100.0, 0.05, False, False),
        ("WholeBldg_Annual_BEM", 150.0, 0.36, False, False),
        ("Room3D_0Sensor_Physics", 120.0, 0.22, False, False),
        ("Room3D_48h_NoVLM_CRC", 137.0, 0.10, False, False),
        ("Ours_Room3D_VOI_CRC", 147.0, 0.09, False, False),
    ]

    mc_out = {}
    lifts_by_reg = {}
    for name, audit_base, sig_base, cbias, conly in regimes:
        co2_l, lift_l, mal_l = [], [], []
        for draw in range(n_mc):
            rng = np.random.default_rng(5000 + draw)
            w_draw = w_rep[:, draw % 60]
            w_pool = w_draw * (pool_homes / float(w_draw.sum()))

            ac_j = audit_base * rng.uniform(0.70, 1.35)
            sig_j = sig_base * rng.uniform(0.85, 1.45)
            cap_j = rng.uniform(0.75, 1.25)

            audit_spend = (0.42 * pool_homes * ac_j) if name == "Traditional_Full_Audit" else (pool_homes * ac_j)
            net_const = max(0.0, budget - audit_spend)
            eff_capex = capex * cap_j

            co2_est = co2_sav * np.clip(rng.normal(1.0, sig_j, co2_sav.shape), 0.2, 2.2)
            res_est = (res_lifted * 3500.0 + hi_red * 280.0) * vuln_mult[None, :] * np.clip(rng.normal(1.0, sig_j, res_lifted.shape), 0.1, 2.5)
            if cbias:
                res_est *= 0.15
                co2_est[0] *= 1.45
                co2_est[2] *= 0.45
            elif name == "WholeBldg_Annual_BEM":
                res_est *= 0.55
            elif conly:
                res_est[:] = 0.0

            if conly or cbias:
                score = co2_est / np.maximum(eff_capex, 500.0)
            else:
                mal_pen = 3.5 if name in ("Ours_Room3D_VOI_CRC", "Room3D_48h_NoVLM_CRC") else (2.5 if name == "Traditional_Full_Audit" else 0.8)
                pred_mal = np.clip(maladapt + rng.normal(0.0, sig_j * 0.6, maladapt.shape), 0.0, 1.0)
                score = (co2_est + 1.0 * res_est - 1.0 * mal_pen * 1800.0 * pred_mal) / np.maximum(eff_capex, 500.0)

            best_c = np.argmax(score, axis=0)
            home_score = score[best_c, np.arange(n)]
            home_capex = eff_capex[best_c, np.arange(n)]
            home_co2 = co2_sav[best_c, np.arange(n)]
            home_lifted = res_lifted[best_c, np.arange(n)]
            home_mal = maladapt[best_c, np.arange(n)]

            order = np.argsort(-home_score)
            k_fund = int(np.searchsorted(np.cumsum(home_capex[order] * w_pool[order]), net_const))
            fm = np.zeros(n, dtype=bool)
            fm[order[:k_fund]] = True
            wf = w_pool[fm]
            nf = float(wf.sum()) + 1e-9

            co2_l.append(float((wf * home_co2[fm]).sum()) / 1e9)
            lift_l.append(float((wf * home_lifted[fm]).sum()) / 1e3)
            mal_l.append(100.0 * float((wf * home_mal[fm]).sum()) / nf)

        lifts_by_reg[name] = np.array(lift_l)
        mc_out[name] = {
            "n_draws": n_mc,
            "audit_cost_usd": audit_base,
            "lifted_k_mean": round(float(np.mean(lift_l)), 1),
            "lifted_k_ci95": [round(float(np.percentile(lift_l, 2.5)), 1), round(float(np.percentile(lift_l, 97.5)), 1)],
            "co2_mean": round(float(np.mean(co2_l)), 2),
            "co2_ci95": [round(float(np.percentile(co2_l, 2.5)), 2), round(float(np.percentile(co2_l, 97.5)), 2)],
            "maladapt_pct_mean": round(float(np.mean(mal_l)), 2),
            "maladapt_pct_ci95": [round(float(np.percentile(mal_l, 2.5)), 2), round(float(np.percentile(mal_l, 97.5)), 2)],
        }

    diff_vlm_vs_novlm = lifts_by_reg["Ours_Room3D_VOI_CRC"] - lifts_by_reg["Room3D_48h_NoVLM_CRC"]
    diff_novlm_vs_trad = lifts_by_reg["Room3D_48h_NoVLM_CRC"] - lifts_by_reg["Traditional_Full_Audit"]

    return {
        "novlm_48h_lobo_crc": novlm_crc,
        "mc500_policy_with_novlm": mc_out,
        "paired_vlm_minus_novlm_k": {
            "mean": round(float(np.mean(diff_vlm_vs_novlm)), 1),
            "ci95": [round(float(np.percentile(diff_vlm_vs_novlm, 2.5)), 1), round(float(np.percentile(diff_vlm_vs_novlm, 97.5)), 1)],
            "prob_vlm_higher_pct": round(100.0 * float(np.mean(diff_vlm_vs_novlm > 0.0)), 1),
        },
        "paired_novlm_minus_trad_k": {
            "mean": round(float(np.mean(diff_novlm_vs_trad)), 1),
            "ci95": [round(float(np.percentile(diff_novlm_vs_trad, 2.5)), 1), round(float(np.percentile(diff_novlm_vs_trad, 97.5)), 1)],
            "prob_positive_pct": round(100.0 * float(np.mean(diff_novlm_vs_trad > 0.0)), 1),
        },
    }


def main() -> None:
    t0 = time.time()
    print("[1/3] Running independent 2-node surrogate vs EnergyPlus 26.2 cross-validation (60 scenarios)...", flush=True)
    c1 = check1_twonode_vs_energyplus()
    print("  ->", json.dumps(c1), flush=True)

    print("[2/3] Loading RECS 2020 arrays + 60 replicate weights and running 500-draw National Physical MC...", flush=True)
    data = load_recs_urban_arrays()
    w_rep, _ = load_replicate_weights_and_states()
    sim_base = simulate_stock_vectorized(data, climate_warming_c=0.0)
    c2 = check2_national_physical_mc(data, w_rep, n_draws=500)
    print("  ->", json.dumps(c2), flush=True)

    print("[3/3] Running Room-3D + 48h + CRC (No-VLM) LOBO CRC and 500-draw $10B policy budget comparison...", flush=True)
    c3 = check3_novlm_crc_and_policy(data, sim_base, w_rep, n_mc=500)
    print("  -> No-VLM CRC at alpha=10%:", json.dumps(c3["novlm_48h_lobo_crc"][1]), flush=True)
    print("  -> No-VLM Policy:", json.dumps(c3["mc500_policy_with_novlm"]["Room3D_48h_NoVLM_CRC"]), flush=True)
    print("  -> Paired Full VLM minus No-VLM (k homes):", json.dumps(c3["paired_vlm_minus_novlm_k"]), flush=True)

    out = {
        "twonode_vs_energyplus_60": c1,
        "national_physical_mc500": c2,
        "novlm_crc_and_policy": c3,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Done in {out['elapsed_sec']}s] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
