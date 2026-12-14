#!/usr/bin/env python3
"""
Real Local Multimodal VLM Closed-Loop Benchmark (Nature Cities):
  1. Executes real local Ollama VLM (`qwen2.5vl:7b`) across ALL 60 real-BIM scenarios
     (12 independent real IFC projects x 5 U.S. urban climates) with architectural
     geometry preview images and closed-loop neuro-symbolic residual feedback.
  2. Strict Equal-Regularization (lambda = 0.08) Ablation comparing 7 methods:
       M1. Pure VLM Intuition (No-Physics)
       M2. Open-Loop VLM-to-BEM (VLM prior -> physics, no bill/sensor loop)
       M3. Whole-Building Annual BEM (Topology-blind, default prior, lambda=0.08)
       M4. Room-3D + Default Prior (0-Sensor, lambda=0.08)
       M5. Room-3D + VLM Visual Prior (0-Sensor, lambda=0.08)
       M6. Closed-Loop VLM + Fault Weights (0-Sensor, lambda=0.08)
       M7. Full Closed-Loop: Room-3D + VLM Fault Weights + 48h Sensor VOI + LOBO CRC
  3. Cross-Scale & Cross-Family VLM Validation (12 buildings, 1 climate each):
     `qwen2.5vl:7b` vs `llama3.2-vision:11b` vs `qwen2.5vl:32b` (Pure vs Closed-Loop).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict, List
import numpy as np

from src.heatwave_physics import (
    CITY_GRID_EF,
    ResilienceThermalParams,
    RoomThermalSpec,
    apply_retrofit,
    load_urban_weather,
    run_energyplus_room_blackout,
    simulate_annual_energy_rc,
    simulate_room_transient_blackout,
)
from src.vlm_resilience_auditor import (
    DEFAULT_PRIOR,
    compute_bill_residual_diag,
    compute_transient_residual_diag,
    query_vlm_closed_loop_fault_weights,
    query_vlm_initial_prior_and_intuition,
    render_building_visual_b64,
    solve_equal_reg_map_48h_sensor,
    solve_equal_reg_map_bills,
)
from scripts.run_tier1_resilience_benchmark import (
    CITIES,
    _dict_to_room,
    _sample_true_params,
    _whole_building_single_zone,
)

ROOT = Path(__file__).resolve().parent.parent
TOPO_JSON = ROOT / "outputs" / "tier1_room_topology_corpus.json"
TIER1_BASE_JSON = ROOT / "outputs" / "tier1_resilience_benchmark.json"
OUT_JSON = ROOT / "outputs" / "tier1_vlm_closed_loop_results.json"

LAMBDA_REG = 0.08


def run_lobo_crc_comparison(records: List[Dict], alphas: List[float]) -> Dict:
    """Strictly Nested LOBO Asymmetric Conformal Risk Control across 12 independent buildings."""
    buildings = sorted(set(r["project_id"] for r in records))
    n_cal = len(buildings) - 1
    deltas = np.linspace(-2.0, 14.0, 161)

    def _eval(pred_key: str) -> List[Dict]:
        out = []
        for alpha in alphas:
            fn_l, fp_l, trig_l, d_l = [], [], [], []
            for b_test in buildings:
                cal_b = [b for b in buildings if b != b_test]
                best_d = float(deltas[-1])
                for d in deltas:
                    losses = []
                    for cb in cal_b:
                        sub = [r for r in records if r["project_id"] == cb]
                        pos = [r for r in sub if r["true_is_danger"]]
                        losses.append(0.0 if not pos else sum(1 for r in pos if (r[pred_key] + d) < 39.4) / len(pos))
                    if (sum(losses) + 1.0) / (n_cal + 1.0) <= alpha:
                        best_d = float(d)
                        break
                d_l.append(best_d)
                tsub = [r for r in records if r["project_id"] == b_test]
                pos_t = [r for r in tsub if r["true_is_danger"]]
                neg_t = [r for r in tsub if not r["true_is_danger"]]
                fn_l.append(0.0 if not pos_t else sum(1 for r in pos_t if (r[pred_key] + best_d) < 39.4) / len(pos_t))
                if neg_t:
                    fp_l.append(sum(1 for r in neg_t if (r[pred_key] + best_d) >= 39.4) / len(neg_t))
                n_trig = sum(1 for r in tsub if (39.4 - max(best_d, 1.5)) <= r[pred_key] <= (39.4 + 3.0))
                trig_l.append(n_trig / max(1, len(tsub)))
            out.append({
                "alpha": alpha,
                "empirical_fn_risk_pct": round(100.0 * float(np.mean(fn_l)), 2),
                "false_positive_pct": round(100.0 * float(np.mean(fp_l)), 2) if fp_l else 0.0,
                "sensor_trigger_pct": round(100.0 * float(np.mean(trig_l)), 2),
                "mean_safety_margin_c": round(float(np.mean(d_l)), 2),
            })
        return out

    return {
        "n_buildings": len(buildings),
        "finite_sample_floor_pct": round(100.0 / (n_cal + 1.0), 2),
        "whole_building_crc": _eval("pred_wb_peak_hi"),
        "openloop_vlm_crc": _eval("pred_openloop_vlm_peak_hi"),
        "closedloop_vlm_0s_crc": _eval("pred_cl_vlm_0s_peak_hi"),
        "full_closedloop_vlm_48h_crc": _eval("pred_cl_vlm_48h_peak_hi"),
    }


def main() -> None:
    t0 = time.perf_counter()
    topo = json.loads(TOPO_JSON.read_text(encoding="utf-8"))
    base_t1 = json.loads(TIER1_BASE_JSON.read_text(encoding="utf-8"))
    projects = {p["project_id"]: p for p in topo["independent_projects"]}
    weather_map = {c: load_urban_weather(c, uhi_day_c=1.0, uhi_night_c=2.5) for c in CITIES}

    records: List[Dict] = []

    print("=== PART 1: 60-Scenario Real Ollama qwen2.5vl:7b Closed-Loop Equal-Reg Ablation ===", flush=True)
    for idx, sc in enumerate(base_t1["scenarios"], 1):
        pid = sc["project_id"]
        city = sc["city"]
        proj = projects[pid]
        wd = weather_map[city]
        grid_ef = CITY_GRID_EF[city]

        all_rooms = [_dict_to_room(r) for r in proj["rooms"]]
        rep_ids = set(proj["representative_room_ids"])
        rep_rooms = [r for r in all_rooms if r.room_id in rep_ids] or all_rooms[:3]
        wb_zone = _whole_building_single_zone(proj)

        true_p = _sample_true_params(pid, proj["typology"], city)
        rng = np.random.default_rng(abs(hash((pid, city, "noise"))) % (2**31))

        # Reconstruct exact noisy monthly bills & 48h EnergyPlus sensor trace for worst room
        en_base = simulate_annual_energy_rc(all_rooms, true_p, wd, grid_ef)
        obs_monthly = np.array(en_base["monthly_total_kwh"]) * rng.normal(1.0, 0.025, 12)
        ep_rep = run_energyplus_room_blackout(rep_rooms, true_p, city, uhi_day_c=1.0, uhi_night_c=2.5)
        worst_rm_id = max(ep_rep.keys(), key=lambda k: ep_rep[k]["peak_hi_c"])
        worst_rm_obj = next(r for r in rep_rooms if r.room_id == worst_rm_id)
        obs_t_48h = np.array(ep_rep[worst_rm_id]["t_in_72"][:48]) + rng.normal(0.0, 0.30, 48)
        true_peak_hi = float(ep_rep[worst_rm_id]["peak_hi_c"])
        true_hrs_danger = float(ep_rep[worst_rm_id]["hours_to_danger"])
        true_is_danger = bool(ep_rep[worst_rm_id]["is_danger_risk"])

        # --- Stage A: Real Multimodal VLM Call (qwen2.5vl:7b) ---
        img_b64 = render_building_visual_b64(proj, city)
        mu_vlm, vlm_intuit, lat_a = query_vlm_initial_prior_and_intuition(proj, city, model="qwen2.5vl:7b", image_b64=img_b64)

        # M1: Pure VLM Intuition (No-Physics)
        vlm_rec = vlm_intuit["direct_recommended_retrofit"]
        vlm_picks_maladaptive_r1 = (vlm_rec == "R1_Carbon_AirSeal_Insul") and bool(sc["r1_maladaptation"])
        vlm_picks_r2_no_resil = (vlm_rec == "R2_Carbon_HeatPump") and true_is_danger
        vlm_danger_correct = (vlm_intuit["predicts_blackout_danger"] == true_is_danger)

        # M2: Open-Loop VLM-to-BEM (VLM prior directly into Room-3D physics, no bill/sensor loop)
        sim_ol_bills = np.array(simulate_annual_energy_rc(all_rooms, mu_vlm, wd, grid_ef)["monthly_total_kwh"])
        ol_diag = compute_bill_residual_diag(sim_ol_bills, obs_monthly)
        pred_ol = simulate_room_transient_blackout(worst_rm_obj, mu_vlm, wd)

        # M3: Whole-Building Annual BEM (Default Prior, lambda=0.08)
        p_wb, wb_cv = solve_equal_reg_map_bills([wb_zone], obs_monthly, wd, grid_ef, DEFAULT_PRIOR, None, LAMBDA_REG)
        pred_wb = simulate_room_transient_blackout(wb_zone, p_wb, wd)

        # M4: Room-3D + Default Prior (0-Sensor, lambda=0.08)
        p_def0, def0_cv = solve_equal_reg_map_bills(all_rooms, obs_monthly, wd, grid_ef, DEFAULT_PRIOR, None, LAMBDA_REG)
        pred_def0 = simulate_room_transient_blackout(worst_rm_obj, p_def0, wd)

        # M5: Room-3D + VLM Visual Prior (0-Sensor, lambda=0.08)
        p_vlm0, vlm0_cv = solve_equal_reg_map_bills(all_rooms, obs_monthly, wd, grid_ef, mu_vlm, None, LAMBDA_REG)
        pred_vlm0 = simulate_room_transient_blackout(worst_rm_obj, p_vlm0, wd)

        # --- Stage B: Closed-Loop VLM Feedback (Residual Diagnostics -> Fault Weights) ---
        # Closed-loop 0-sensor (monthly bill residual feedback)
        fw_bill, lat_b1 = query_vlm_closed_loop_fault_weights(proj, city, mu_vlm, ol_diag, transient_diag=None, model="qwen2.5vl:7b")
        p_cl0, cl0_cv = solve_equal_reg_map_bills(all_rooms, obs_monthly, wd, grid_ef, mu_vlm, fw_bill, LAMBDA_REG)
        pred_cl0 = simulate_room_transient_blackout(worst_rm_obj, p_cl0, wd)

        # Closed-loop 48h sensor VOI (both monthly + 48h transient residual feedback -> VLM fault weights -> MAP)
        sim_t48_pre = np.array(pred_cl0["t_in_72"][:48])
        tr_diag = compute_transient_residual_diag(sim_t48_pre, obs_t_48h)
        fw_full, lat_b2 = query_vlm_closed_loop_fault_weights(proj, city, mu_vlm, ol_diag, transient_diag=tr_diag, model="qwen2.5vl:7b")
        p_cl48, sensor_rmse = solve_equal_reg_map_48h_sensor(worst_rm_obj, p_cl0, obs_t_48h, wd, fw_full, LAMBDA_REG)
        pred_cl48 = simulate_room_transient_blackout(worst_rm_obj, p_cl48, wd)

        # Compare thermal mass Cm estimation error (Default 160 vs VLM Prior vs Closed-Loop 48h)
        cm_err_def = abs(DEFAULT_PRIOR.cm_kj_m2k - true_p.cm_kj_m2k)
        cm_err_vlm = abs(mu_vlm.cm_kj_m2k - true_p.cm_kj_m2k)
        cm_err_cl48 = abs(p_cl48.cm_kj_m2k - true_p.cm_kj_m2k)

        rec = {
            "project_id": pid,
            "typology": proj["typology"],
            "city": city,
            "true_cm": true_p.cm_kj_m2k,
            "vlm_prior_cm": mu_vlm.cm_kj_m2k,
            "cl48_post_cm": p_cl48.cm_kj_m2k,
            "cm_err_def": round(cm_err_def, 1),
            "cm_err_vlm": round(cm_err_vlm, 1),
            "cm_err_cl48": round(cm_err_cl48, 1),
            "true_peak_hi": true_peak_hi,
            "true_hrs_danger": true_hrs_danger,
            "true_is_danger": true_is_danger,
            "r1_maladaptation": bool(sc["r1_maladaptation"]),
            # M1 Pure VLM
            "vlm_direct_retrofit": vlm_rec,
            "vlm_picks_maladaptive_r1": vlm_picks_maladaptive_r1,
            "vlm_picks_r2_no_resil": vlm_picks_r2_no_resil,
            "vlm_predicts_r1_maladapt": vlm_intuit["predicts_r1_maladaptation"],
            "vlm_danger_correct": vlm_danger_correct,
            # M2 Open-Loop VLM
            "ol_cv_rmse_pct": ol_diag["cv_rmse_pct"],
            "pred_openloop_vlm_peak_hi": pred_ol["peak_hi_c"],
            "err_ol_hi_c": round(abs(pred_ol["peak_hi_c"] - true_peak_hi), 2),
            "err_ol_hrs": round(abs(pred_ol["hours_to_danger"] - true_hrs_danger), 1),
            # M3 Whole-Building
            "wb_cv_rmse_pct": wb_cv,
            "pred_wb_peak_hi": pred_wb["peak_hi_c"],
            "err_wb_hi_c": round(abs(pred_wb["peak_hi_c"] - true_peak_hi), 2),
            "err_wb_hrs": round(abs(pred_wb["hours_to_danger"] - true_hrs_danger), 1),
            # M4 Room-3D Default Prior
            "def0_cv_rmse_pct": def0_cv,
            "pred_def0_peak_hi": pred_def0["peak_hi_c"],
            "err_def0_hi_c": round(abs(pred_def0["peak_hi_c"] - true_peak_hi), 2),
            "err_def0_hrs": round(abs(pred_def0["hours_to_danger"] - true_hrs_danger), 1),
            # M5 Room-3D VLM Prior
            "vlm0_cv_rmse_pct": vlm0_cv,
            "pred_vlm0_peak_hi": pred_vlm0["peak_hi_c"],
            "err_vlm0_hi_c": round(abs(pred_vlm0["peak_hi_c"] - true_peak_hi), 2),
            "err_vlm0_hrs": round(abs(pred_vlm0["hours_to_danger"] - true_hrs_danger), 1),
            # M6 Closed-Loop VLM 0-Sensor
            "cl0_cv_rmse_pct": cl0_cv,
            "pred_cl_vlm_0s_peak_hi": pred_cl0["peak_hi_c"],
            "err_cl0_hi_c": round(abs(pred_cl0["peak_hi_c"] - true_peak_hi), 2),
            "err_cl0_hrs": round(abs(pred_cl0["hours_to_danger"] - true_hrs_danger), 1),
            # M7 Full Closed-Loop VLM + 48h VOI
            "sensor_rmse_c": sensor_rmse,
            "pred_cl_vlm_48h_peak_hi": pred_cl48["peak_hi_c"],
            "err_cl48_hi_c": round(abs(pred_cl48["peak_hi_c"] - true_peak_hi), 2),
            "err_cl48_hrs": round(abs(pred_cl48["hours_to_danger"] - true_hrs_danger), 1),
            "vlm_latency_sec": round(lat_a + lat_b1 + lat_b2, 2),
        }
        records.append(rec)
        if idx % 10 == 0 or idx == 1:
            print(
                f"  [{idx:2d}/60] {pid} ({city}): VLM_rec={vlm_rec} | "
                f"HI Err: OL={rec['err_ol_hi_c']:.1f}, WB={rec['err_wb_hi_c']:.1f}, "
                f"Def0={rec['err_def0_hi_c']:.1f}, VLM0={rec['err_vlm0_hi_c']:.1f}, "
                f"CL0={rec['err_cl0_hi_c']:.1f}, CL48={rec['err_cl48_hi_c']:.1f} °C ({rec['vlm_latency_sec']}s)",
                flush=True,
            )

    # --- PART 2: Cross-Scale & Cross-Family VLM Validation (12 Buildings x 3 Local VLMs) ---
    print("\n=== PART 2: Cross-Scale & Cross-Family VLM Scaling (7B vs 11B vs 32B, 12 Buildings) ===", flush=True)
    scaling_models = ["qwen2.5vl:7b", "llama3.2-vision:11b", "qwen2.5vl:32b"]
    # Pick 1 diverse city per building (cycling through Phoenix, Houston, Chicago, Washington)
    scale_cities = ["Chicago", "Houston", "Phoenix", "Washington"]
    scaling_results: Dict[str, Dict] = {}

    for mname in scaling_models:
        m_recs = []
        for b_idx, (pid, proj) in enumerate(projects.items()):
            city = scale_cities[b_idx % len(scale_cities)]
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
            worst_rm_obj = next(r for r in rep_rooms if r.room_id == worst_rm_id)
            obs_t_48h = np.array(ep_rep[worst_rm_id]["t_in_72"][:48]) + rng.normal(0.0, 0.30, 48)
            true_peak_hi = float(ep_rep[worst_rm_id]["peak_hi_c"])
            true_hrs = float(ep_rep[worst_rm_id]["hours_to_danger"])

            img_b64 = render_building_visual_b64(proj, city)
            mu_vlm, intuit, lat1 = query_vlm_initial_prior_and_intuition(proj, city, model=mname, image_b64=img_b64)
            sim_ol = np.array(simulate_annual_energy_rc(all_rooms, mu_vlm, wd, grid_ef)["monthly_total_kwh"])
            ol_diag = compute_bill_residual_diag(sim_ol, obs_monthly)
            pred_ol = simulate_room_transient_blackout(worst_rm_obj, mu_vlm, wd)

            fw_b, lat2 = query_vlm_closed_loop_fault_weights(proj, city, mu_vlm, ol_diag, None, model=mname)
            p_cl0, cl0_cv = solve_equal_reg_map_bills(all_rooms, obs_monthly, wd, grid_ef, mu_vlm, fw_b, LAMBDA_REG)
            pred_cl0 = simulate_room_transient_blackout(worst_rm_obj, p_cl0, wd)
            tr_diag = compute_transient_residual_diag(np.array(pred_cl0["t_in_72"][:48]), obs_t_48h)
            fw_f, lat3 = query_vlm_closed_loop_fault_weights(proj, city, mu_vlm, ol_diag, tr_diag, model=mname)
            p_cl48, _ = solve_equal_reg_map_48h_sensor(worst_rm_obj, p_cl0, obs_t_48h, wd, fw_f, LAMBDA_REG)
            pred_cl48 = simulate_room_transient_blackout(worst_rm_obj, p_cl48, wd)

            m_recs.append({
                "project_id": pid,
                "city": city,
                "pure_vlm_rec": intuit["direct_recommended_retrofit"],
                "pure_vlm_picks_r4": intuit["direct_recommended_retrofit"] == "R4_CoOpt_Resilient_Decarb",
                "pure_vlm_maladapt_r1": intuit["direct_recommended_retrofit"] == "R1_Carbon_AirSeal_Insul",
                "ol_cv_rmse_pct": ol_diag["cv_rmse_pct"],
                "ol_hi_mae_c": round(abs(pred_ol["peak_hi_c"] - true_peak_hi), 2),
                "cl48_cv_rmse_pct": cl0_cv,
                "cl48_hi_mae_c": round(abs(pred_cl48["peak_hi_c"] - true_peak_hi), 2),
                "cl48_hrs_mae": round(abs(pred_cl48["hours_to_danger"] - true_hrs), 1),
                "total_latency_sec": round(lat1 + lat2 + lat3, 2),
            })

        scaling_results[mname] = {
            "n_buildings": len(m_recs),
            "pure_vlm_r4_rate_pct": round(100.0 * np.mean([r["pure_vlm_picks_r4"] for r in m_recs]), 1),
            "pure_vlm_r1_maladapt_pct": round(100.0 * np.mean([r["pure_vlm_maladapt_r1"] for r in m_recs]), 1),
            "ol_cv_rmse_pct": round(float(np.mean([r["ol_cv_rmse_pct"] for r in m_recs])), 2),
            "ol_peak_hi_mae_c": round(float(np.mean([r["ol_hi_mae_c"] for r in m_recs])), 2),
            "cl48_cv_rmse_pct": round(float(np.mean([r["cl48_cv_rmse_pct"] for r in m_recs])), 2),
            "cl48_peak_hi_mae_c": round(float(np.mean([r["cl48_hi_mae_c"] for r in m_recs])), 2),
            "cl48_hrs_mae": round(float(np.mean([r["cl48_hrs_mae"] for r in m_recs])), 2),
            "mean_latency_sec": round(float(np.mean([r["total_latency_sec"] for r in m_recs])), 2),
            "per_building": m_recs,
        }
        print(f"  [Model {mname}] OL HI MAE={scaling_results[mname]['ol_peak_hi_mae_c']}°C -> CL48 HI MAE={scaling_results[mname]['cl48_peak_hi_mae_c']}°C, Latency={scaling_results[mname]['mean_latency_sec']}s", flush=True)

    # Aggregate 60-scenario ablation summary
    def _m(k):
        return round(float(np.mean([r[k] for r in records])), 2)

    rec_dist = {}
    for r in records:
        rec_dist[r["vlm_direct_retrofit"]] = rec_dist.get(r["vlm_direct_retrofit"], 0) + 1

    agg = {
        "n_scenarios": len(records),
        "lambda_reg": LAMBDA_REG,
        "pure_vlm_retrofit_dist": rec_dist,
        "pure_vlm_maladaptive_r1_pct": round(100.0 * np.mean([r["vlm_picks_maladaptive_r1"] for r in records]), 1),
        "pure_vlm_r2_no_resil_pct": round(100.0 * np.mean([r["vlm_picks_r2_no_resil"] for r in records]), 1),
        "pure_vlm_predicts_r1_maladapt_pct": round(100.0 * np.mean([r["vlm_predicts_r1_maladapt"] for r in records]), 1),
        "pure_vlm_danger_acc_pct": round(100.0 * np.mean([r["vlm_danger_correct"] for r in records]), 1),
        "cm_mae_default_kj": _m("cm_err_def"),
        "cm_mae_vlm_prior_kj": _m("cm_err_vlm"),
        "cm_mae_cl48_post_kj": _m("cm_err_cl48"),
        "ol_cv_rmse_pct": _m("ol_cv_rmse_pct"),
        "ol_ashrae14_pass_pct": round(100.0 * np.mean([r["ol_cv_rmse_pct"] <= 15.0 for r in records]), 1),
        "ol_peak_hi_mae_c": _m("err_ol_hi_c"),
        "ol_hrs_mae": _m("err_ol_hrs"),
        "wb_cv_rmse_pct": _m("wb_cv_rmse_pct"),
        "wb_peak_hi_mae_c": _m("err_wb_hi_c"),
        "wb_hrs_mae": _m("err_wb_hrs"),
        "def0_cv_rmse_pct": _m("def0_cv_rmse_pct"),
        "def0_peak_hi_mae_c": _m("err_def0_hi_c"),
        "def0_hrs_mae": _m("err_def0_hrs"),
        "vlm0_cv_rmse_pct": _m("vlm0_cv_rmse_pct"),
        "vlm0_peak_hi_mae_c": _m("err_vlm0_hi_c"),
        "vlm0_hrs_mae": _m("err_vlm0_hrs"),
        "cl0_cv_rmse_pct": _m("cl0_cv_rmse_pct"),
        "cl0_peak_hi_mae_c": _m("err_cl0_hi_c"),
        "cl0_hrs_mae": _m("err_cl0_hrs"),
        "cl48_peak_hi_mae_c": _m("err_cl48_hi_c"),
        "cl48_hrs_mae": _m("err_cl48_hrs"),
        "mean_vlm_latency_sec": _m("vlm_latency_sec"),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    crc = run_lobo_crc_comparison(records, alphas=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    out = {
        "aggregate_60": agg,
        "lobo_crc": crc,
        "model_scaling_12bldg": scaling_results,
        "scenarios": records,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== 60-SCENARIO VLM CLOSED-LOOP AGGREGATE ===")
    print(json.dumps(agg, indent=2))
    print("\n=== MODEL SCALING SUMMARY (7B vs 11B vs 32B) ===")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_building"} for k, v in scaling_results.items()}, indent=2))


if __name__ == "__main__":
    main()
