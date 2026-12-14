#!/usr/bin/env python3
"""
Tier 1 Benchmark for Nature Cities Study (12 Independent Real IFCs x 5 Urban Climates = 60 Scenarios):
  1. Gold-standard EnergyPlus 26.2 multi-zone room-level 72h compound heatwave + blackout simulation
     across 5 retrofit packages (Baseline, R1 Carbon AirSeal+Insul, R2 Carbon HeatPump,
     R3 Passive CoolRoof+Shade+NightFlush, R4 Co-Optimized Resilient Decarb).
  2. Quantifies:
     - Room-level spatial thermal disparity (Worst-Case Room vs Building Mean)
     - Decarbonization-Resilience Maladaptation under R1 Carbon-Only retrofits
     - Transient Equifinality: passing ASHRAE-14 monthly bills (<6% CV-RMSE) while
       failing to predict 72h blackout survival time and Peak HI
     - Value of Information (VOI) of 48-hour low-cost indoor temperature logging
       for identifying hidden thermal mass (Cm) and solar/ventilation coupling
     - Strictly Nested Leave-One-Building-Out (LOBO) Asymmetric Conformal Risk Control (CRC)
       bounding Lethal False-Negative Risk <= alpha across unseen buildings
  3. Real Dirty-BIM Rescue Case Study: Schependomlaan_Dirty vs Schependomlaan_Design.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple
import numpy as np
from scipy.optimize import least_squares

from src.heatwave_physics import (
    CITY_GRID_EF,
    ResilienceThermalParams,
    RoomThermalSpec,
    apply_retrofit,
    compute_survivability_metrics,
    heat_index_c,
    load_urban_weather,
    run_energyplus_room_blackout,
    simulate_annual_energy_rc,
    simulate_room_transient_blackout,
)

ROOT = Path(__file__).resolve().parent.parent
TOPO_JSON = ROOT / "outputs" / "tier1_room_topology_corpus.json"
OUT_JSON = ROOT / "outputs" / "tier1_resilience_benchmark.json"

CITIES = ["Phoenix", "Houston", "Chicago", "Washington", "Los_Angeles"]
RETROFITS = [
    "Baseline",
    "R1_Carbon_AirSeal_Insul",
    "R2_Carbon_HeatPump",
    "R3_Passive_CoolRoof_Shade",
    "R4_CoOpt_Resilient_Decarb",
]


def _dict_to_room(d: Dict) -> RoomThermalSpec:
    return RoomThermalSpec(
        room_id=d["room_id"],
        storey_idx=int(d["storey_idx"]),
        is_top_floor=bool(d["is_top_floor"]),
        is_ground_floor=bool(d["is_ground_floor"]),
        floor_area_m2=float(d["floor_area_m2"]),
        height_m=float(d["height_m"]),
        ext_wall_by_dir={k: float(v) for k, v in d["ext_wall_by_dir"].items()},
        win_by_dir={k: float(v) for k, v in d["win_by_dir"].items()},
        has_cross_ventilation=bool(d["has_cross_ventilation"]),
    )


def _whole_building_single_zone(proj: Dict) -> RoomThermalSpec:
    """Aggregate entire building into a single topology-blind zone (conventional BEM baseline)."""
    tot_a = max(20.0, float(proj["total_floor_area_m2"]))
    n_st = max(1, int(proj["n_storeys"]))
    # Average roof exposure per floor = 1 / n_storeys (dilution effect of whole-building averaging!)
    return RoomThermalSpec(
        room_id="WholeBuilding_Avg",
        storey_idx=0,
        is_top_floor=(n_st == 1),
        is_ground_floor=True,
        floor_area_m2=tot_a,
        height_m=float(proj["mean_storey_height_m"]),
        ext_wall_by_dir={k: float(v) for k, v in proj["total_ext_wall_by_dir"].items()},
        win_by_dir={k: float(v) for k, v in proj["total_win_by_dir"].items()},
        has_cross_ventilation=True,
    )


def _sample_true_params(project_id: str, typology: str, city: str) -> ResilienceThermalParams:
    """Deterministic typology-grounded true physical parameters (including hidden thermal mass Cm)."""
    seed = abs(hash((project_id, city, "nc_v1"))) % (2**31)
    rng = np.random.default_rng(seed)

    # Typology-realistic thermal mass & envelope archetypes
    if typology in ("Residential", "Apartment"):
        cm = float(rng.uniform(70.0, 175.0))       # wood-frame to light masonry
        u_wall = float(rng.uniform(0.75, 1.65))
        u_roof = float(rng.uniform(0.45, 1.25))
        shgc = float(rng.uniform(0.58, 0.78))
        ach = float(rng.uniform(0.65, 1.35))
        lpd = float(rng.uniform(7.0, 12.5))
    elif typology in ("Office", "Office/Mixed", "CurtainWall/School"):
        cm = float(rng.uniform(110.0, 240.0))
        u_wall = float(rng.uniform(0.55, 1.25))
        u_roof = float(rng.uniform(0.35, 0.90))
        shgc = float(rng.uniform(0.48, 0.75))
        ach = float(rng.uniform(0.45, 1.05))
        lpd = float(rng.uniform(9.0, 16.0))
    else:  # Institutional, Healthcare, Industrial/Lab
        cm = float(rng.uniform(140.0, 310.0))      # heavier concrete/masonry
        u_wall = float(rng.uniform(0.60, 1.35))
        u_roof = float(rng.uniform(0.40, 0.95))
        shgc = float(rng.uniform(0.50, 0.72))
        ach = float(rng.uniform(0.55, 1.15))
        lpd = float(rng.uniform(8.5, 15.0))

    return ResilienceThermalParams(
        u_wall=round(u_wall, 3),
        u_roof=round(u_roof, 3),
        u_window=round(float(rng.uniform(2.2, 4.2)), 2),
        shgc=round(shgc, 3),
        infiltration_ach=round(ach, 3),
        lpd_w_m2=round(lpd, 2),
        heating_cop=round(float(rng.uniform(0.78, 0.96)), 2),
        cooling_cop=round(float(rng.uniform(2.4, 3.4)), 2),
        cm_kj_m2k=round(cm, 1),
        roof_albedo=round(float(rng.uniform(0.12, 0.28)), 2),
        nv_ach_max=round(float(rng.uniform(0.25, 0.95)), 2),
    ).clip_physical()


def calibrate_annual_bills_only(
    rooms: List[RoomThermalSpec],
    obs_monthly: np.ndarray,
    wd,
    grid_ef: float,
    prior_cm: float = 160.0,
) -> Tuple[ResilienceThermalParams, float]:
    """
    Standard annual-bill calibration (12 monthly kWh bills -> passes ASHRAE-14).
    Note: Monthly bills provide almost zero Fisher information on thermal mass Cm,
    roof_albedo, or operable night-flush nv_ach_max (Transient Equifinality!).
    """
    # Optimize [u_wall, u_roof, shgc, ach, lpd, cop_h, cop_c] with fixed default Cm/albedo/nv
    x0 = np.array([0.85, 0.60, 0.58, 0.70, 9.5, 0.88, 2.9])
    lb = np.array([0.18, 0.15, 0.20, 0.15, 3.0, 0.70, 2.0])
    ub = np.array([2.20, 1.80, 0.82, 1.80, 20.0, 1.15, 4.5])
    mean_obs = float(np.mean(obs_monthly)) + 1e-6

    def _to_p(x):
        return ResilienceThermalParams(
            u_wall=float(x[0]), u_roof=float(x[1]), u_window=2.8,
            shgc=float(x[2]), infiltration_ach=float(x[3]), lpd_w_m2=float(x[4]),
            heating_cop=float(x[5]), cooling_cop=float(x[6]),
            cm_kj_m2k=prior_cm, roof_albedo=0.25, nv_ach_max=0.60,
        )

    def resid(x):
        sim = np.array(simulate_annual_energy_rc(rooms, _to_p(x), wd, grid_ef)["monthly_total_kwh"])
        r_data = (sim - obs_monthly) / mean_obs
        r_reg = 0.08 * (x - x0) / np.maximum(ub - lb, 0.2)
        return np.concatenate([r_data, r_reg])

    res = least_squares(resid, x0, bounds=(lb, ub), diff_step=0.02, max_nfev=60, xtol=1e-4, ftol=1e-4)
    p_fit = _to_p(res.x)
    sim_m = np.array(simulate_annual_energy_rc(rooms, p_fit, wd, grid_ef)["monthly_total_kwh"])
    cv_rmse = 100.0 * float(np.sqrt(np.sum((obs_monthly - sim_m) ** 2) / 11.0)) / mean_obs
    return p_fit, round(cv_rmse, 2)


def calibrate_with_48h_sensor(
    worst_room: RoomThermalSpec,
    base_fit: ResilienceThermalParams,
    obs_t_48h: np.ndarray,
    wd,
) -> Tuple[ResilienceThermalParams, float]:
    """
    Assimilate a 48-hour low-cost indoor temperature logger (pre-heatwave warm spell,
    night setback / free-floating drift) to resolve Transient Equifinality on
    [cm_kj_m2k, shgc, roof_albedo, nv_ach_max, u_roof, infiltration_ach].
    Also computes a physics-residual bias offset for the remaining 24h forecast.
    """
    x0 = np.array([
        base_fit.cm_kj_m2k, base_fit.shgc, base_fit.roof_albedo,
        base_fit.nv_ach_max, base_fit.u_roof, base_fit.infiltration_ach,
    ])
    lb = np.array([50.0, 0.15, 0.10, 0.05, 0.12, 0.12])
    ub = np.array([380.0, 0.85, 0.78, 2.80, 2.00, 2.20])
    scale = np.array([330.0, 0.70, 0.68, 2.75, 1.88, 2.08])

    def _to_p(x):
        q = ResilienceThermalParams(**asdict(base_fit))
        q.cm_kj_m2k = float(x[0])
        q.shgc = float(x[1])
        q.roof_albedo = float(x[2])
        q.nv_ach_max = float(x[3])
        q.u_roof = float(x[4])
        q.infiltration_ach = float(x[5])
        return q.clip_physical()

    def resid(x):
        sim_t = np.array(simulate_room_transient_blackout(
            worst_room, _to_p(x), wd, blackout_hours=48, warmup_hours=48, ac_before_blackout=True
        )["t_in_72"])[:48]
        r_data = (sim_t - obs_t_48h) / 1.0  # 1 degC normalization
        r_reg = 0.05 * (x - x0) / scale
        return np.concatenate([r_data, r_reg])

    res = least_squares(resid, x0, bounds=(lb, ub), diff_step=0.02, max_nfev=45, xtol=1e-4, ftol=1e-4)
    p_post = _to_p(res.x)
    sim_t = np.array(simulate_room_transient_blackout(
        worst_room, p_post, wd, blackout_hours=48, warmup_hours=48, ac_before_blackout=True
    )["t_in_72"])[:48]
    sensor_rmse_c = float(np.sqrt(np.mean((sim_t - obs_t_48h) ** 2)))
    return p_post, round(sensor_rmse_c, 2)


def run_nested_lobo_asymmetric_crc(records: List[Dict], alphas: List[float]) -> Dict:
    """
    Strictly Nested Leave-One-Building-Out (LOBO) Asymmetric Conformal Risk Control (CRC)
    for Lethal Heatwave Risk (Peak HI >= 40.6 degC or Danger Hours >= 4h).
    Calibrates an additive conservative safety margin delta_hat(alpha) on predicted Peak HI
    (and selective 48h-sensor trigger) strictly from the n = M - 1 = 11 held-in buildings.
    Loss L_b(delta) = fraction of true danger-risk scenarios in building b that are missed
    (False Negative Rate on lethal heat risk).
    """
    buildings = sorted(set(r["project_id"] for r in records))
    m_bld = len(buildings)
    n_cal = m_bld - 1  # 11 calibration buildings -> finite-sample floor 1/(n+1) = 8.33%

    # Candidate safety margins delta (degC) added to predicted Peak HI before flagging danger (>= 39.4C)
    deltas = np.linspace(-2.0, 14.0, 161)

    def _eval_method(pred_key: str, trigger_uncertainty_key: str = None) -> List[Dict]:
        rows_out = []
        for alpha in alphas:
            fn_risks = []
            fp_rates = []
            trig_rates = []
            chosen_deltas = []
            for b_test in buildings:
                cal_bldgs = [b for b in buildings if b != b_test]
                # Compute per-building FN loss for each delta on held-in buildings
                best_delta = float(deltas[-1])
                for d in deltas:
                    b_losses = []
                    for cb in cal_bldgs:
                        sub = [r for r in records if r["project_id"] == cb]
                        pos = [r for r in sub if r["true_is_danger"]]
                        if not pos:
                            b_losses.append(0.0)
                        else:
                            missed = sum(1 for r in pos if (r[pred_key] + d) < 39.4)
                            b_losses.append(missed / len(pos))
                    # Finite-sample CRC upper bound: (sum L_i + 1) / (n + 1) <= alpha
                    rc_bound = (sum(b_losses) + 1.0) / (n_cal + 1.0)
                    if rc_bound <= alpha:
                        best_delta = float(d)
                        break

                chosen_deltas.append(best_delta)
                test_sub = [r for r in records if r["project_id"] == b_test]
                pos_t = [r for r in test_sub if r["true_is_danger"]]
                neg_t = [r for r in test_sub if not r["true_is_danger"]]
                if pos_t:
                    fn_risks.append(sum(1 for r in pos_t if (r[pred_key] + best_delta) < 39.4) / len(pos_t))
                else:
                    fn_risks.append(0.0)
                if neg_t:
                    fp_rates.append(sum(1 for r in neg_t if (r[pred_key] + best_delta) >= 39.4) / len(neg_t))
                # Trigger 48h sensor only when scenario falls in the uncertain band [39.4 - delta, 39.4 + 2.5]
                # (i.e. neither clearly safe nor overwhelmingly lethal without measurement)
                n_trig = sum(
                    1 for r in test_sub
                    if (39.4 - max(best_delta, 1.5)) <= r[pred_key] <= (39.4 + 3.0)
                )
                trig_rates.append(n_trig / max(1, len(test_sub)))

            rows_out.append({
                "alpha": alpha,
                "empirical_fn_risk_pct": round(100.0 * float(np.mean(fn_risks)), 2),
                "false_positive_pct": round(100.0 * float(np.mean(fp_rates)), 2) if fp_rates else 0.0,
                "sensor_trigger_pct": round(100.0 * float(np.mean(trig_rates)), 2),
                "mean_safety_margin_c": round(float(np.mean(chosen_deltas)), 2),
            })
        return rows_out

    return {
        "n_buildings": m_bld,
        "finite_sample_floor_pct": round(100.0 / (n_cal + 1.0), 2),
        "whole_building_crc": _eval_method("pred_wb_peak_hi"),
        "room_0sensor_crc": _eval_method("pred_room_0s_peak_hi"),
        "room_48h_voi_crc": _eval_method("pred_room_48h_peak_hi"),
    }


def main() -> None:
    t_start = time.perf_counter()
    topo = json.loads(TOPO_JSON.read_text(encoding="utf-8"))
    projects = topo["independent_projects"]
    dirty_list = topo["dirty_counterparts"]

    scenario_records: List[Dict] = []
    maladaptation_events = 0
    total_scenarios = 0

    # Pre-load UHI-amplified urban weather for all 5 cities (+1.0C day / +2.5C night UHI)
    weather_map = {c: load_urban_weather(c, uhi_day_c=1.0, uhi_night_c=2.5) for c in CITIES}

    for proj in projects:
        pid = proj["project_id"]
        typ = proj["typology"]
        all_rooms = [_dict_to_room(r) for r in proj["rooms"]]
        rep_ids = set(proj["representative_room_ids"])
        rep_rooms = [r for r in all_rooms if r.room_id in rep_ids]
        if not rep_rooms:
            rep_rooms = all_rooms[:3]
        wb_zone = _whole_building_single_zone(proj)

        for city in CITIES:
            total_scenarios += 1
            wd = weather_map[city]
            grid_ef = CITY_GRID_EF[city]
            true_p = _sample_true_params(pid, typ, city)
            rng = np.random.default_rng(abs(hash((pid, city, "noise"))) % (2**31))

            # 1. Gold-standard EnergyPlus 26.2 72h heatwave-blackout across all 5 retrofits
            ep_by_ret: Dict[str, Dict] = {}
            en_by_ret: Dict[str, Dict] = {}
            for rid in RETROFITS:
                pr = apply_retrofit(true_p, rid)
                ep_rooms = run_energyplus_room_blackout(rep_rooms, pr, city, uhi_day_c=1.0, uhi_night_c=2.5)
                # Worst room = highest Peak HI (and also record mean across rep rooms)
                worst_rm_id = max(ep_rooms.keys(), key=lambda k: ep_rooms[k]["peak_hi_c"])
                best_rm_id = min(ep_rooms.keys(), key=lambda k: ep_rooms[k]["peak_hi_c"])
                ep_by_ret[rid] = {
                    "worst_room_id": worst_rm_id,
                    "best_room_id": best_rm_id,
                    "worst_peak_hi_c": ep_rooms[worst_rm_id]["peak_hi_c"],
                    "worst_peak_t_c": ep_rooms[worst_rm_id]["peak_t_in_c"],
                    "worst_danger_hrs": ep_rooms[worst_rm_id]["danger_hours_hi39"],
                    "worst_dh30": ep_rooms[worst_rm_id]["degree_hours_over_30c"],
                    "worst_hours_to_danger": ep_rooms[worst_rm_id]["hours_to_danger"],
                    "worst_is_danger": ep_rooms[worst_rm_id]["is_danger_risk"],
                    "best_peak_hi_c": ep_rooms[best_rm_id]["peak_hi_c"],
                    "mean_peak_hi_c": round(float(np.mean([v["peak_hi_c"] for v in ep_rooms.values()])), 2),
                    "spatial_hi_gap_c": round(ep_rooms[worst_rm_id]["peak_hi_c"] - ep_rooms[best_rm_id]["peak_hi_c"], 2),
                }
                en_by_ret[rid] = simulate_annual_energy_rc(all_rooms, pr, wd, grid_ef)

            # Check Decarbonization-Resilience Maladaptation under R1 Carbon-Only retrofit
            base_hi = ep_by_ret["Baseline"]["worst_peak_hi_c"]
            r1_hi = ep_by_ret["R1_Carbon_AirSeal_Insul"]["worst_peak_hi_c"]
            r1_delta_hi = round(r1_hi - base_hi, 2)
            r1_maladapt = (r1_hi > base_hi + 0.5) or (
                ep_by_ret["R1_Carbon_AirSeal_Insul"]["worst_danger_hrs"] > ep_by_ret["Baseline"]["worst_danger_hrs"]
            )
            if r1_maladapt:
                maladaptation_events += 1

            # 2. Observed 12-month utility bills (2.5% meter noise) & 48h indoor logger (0.3C noise)
            obs_monthly = np.array(en_by_ret["Baseline"]["monthly_total_kwh"]) * rng.normal(1.0, 0.025, 12)
            worst_rm_obj = next(r for r in rep_rooms if r.room_id == ep_by_ret["Baseline"]["worst_room_id"])
            # 48h observed indoor temperature from EnergyPlus Baseline first 48h + 0.3C sensor noise
            ep_base_full = run_energyplus_room_blackout([worst_rm_obj], true_p, city, uhi_day_c=1.0, uhi_night_c=2.5)
            obs_t_48h = np.array(ep_base_full[worst_rm_obj.room_id]["t_in_72"][:48]) + rng.normal(0.0, 0.30, 48)

            # 3. Competing Auditors:
            # (a) M2: Whole-Building Annual-Bill Calibration (Topology-Blind, 0-Sensor)
            p_wb, wb_cvrmse = calibrate_annual_bills_only([wb_zone], obs_monthly, wd, grid_ef, prior_cm=180.0)
            pred_wb_base = simulate_room_transient_blackout(wb_zone, p_wb, wd)
            pred_wb_r1 = simulate_room_transient_blackout(wb_zone, apply_retrofit(p_wb, "R1_Carbon_AirSeal_Insul"), wd)

            # (b) M3: Room-Level 3D Topology + Annual-Bill Calibration (0-Sensor)
            p_rm0, rm0_cvrmse = calibrate_annual_bills_only(all_rooms, obs_monthly, wd, grid_ef, prior_cm=180.0)
            pred_rm0_base = simulate_room_transient_blackout(worst_rm_obj, p_rm0, wd)
            pred_rm0_r1 = simulate_room_transient_blackout(worst_rm_obj, apply_retrofit(p_rm0, "R1_Carbon_AirSeal_Insul"), wd)

            # (c) M4: Room-Level 3D Topology + 48h Indoor Sensor VOI
            p_rm48, sensor_rmse = calibrate_with_48h_sensor(worst_rm_obj, p_rm0, obs_t_48h, wd)
            pred_rm48_base = simulate_room_transient_blackout(worst_rm_obj, p_rm48, wd)
            pred_rm48_r1 = simulate_room_transient_blackout(worst_rm_obj, apply_retrofit(p_rm48, "R1_Carbon_AirSeal_Insul"), wd)
            pred_rm48_r4 = simulate_room_transient_blackout(worst_rm_obj, apply_retrofit(p_rm48, "R4_CoOpt_Resilient_Decarb"), wd)

            # Evaluate Retrofit Selection: Best Resilience+Carbon co-optimized retrofit
            # True utility: normalize CO2 reduction + danger-hour reduction (penalize maladaptation!)
            true_base_co2 = en_by_ret["Baseline"]["annual_co2_kg"]
            true_base_dh = ep_by_ret["Baseline"]["worst_dh30"]
            r4_co2_red_pct = 100.0 * (true_base_co2 - en_by_ret["R4_CoOpt_Resilient_Decarb"]["annual_co2_kg"]) / max(true_base_co2, 1.0)
            r1_co2_red_pct = 100.0 * (true_base_co2 - en_by_ret["R1_Carbon_AirSeal_Insul"]["annual_co2_kg"]) / max(true_base_co2, 1.0)
            r4_dh_red_pct = 100.0 * (true_base_dh - ep_by_ret["R4_CoOpt_Resilient_Decarb"]["worst_dh30"]) / max(true_base_dh, 1.0)
            r3_dh_red_pct = 100.0 * (true_base_dh - ep_by_ret["R3_Passive_CoolRoof_Shade"]["worst_dh30"]) / max(true_base_dh, 1.0)

            rec = {
                "project_id": pid,
                "typology": typ,
                "city": city,
                "true_cm_kj_m2k": true_p.cm_kj_m2k,
                "true_base_worst_peak_hi": base_hi,
                "true_base_best_peak_hi": ep_by_ret["Baseline"]["best_peak_hi_c"],
                "true_spatial_hi_gap_c": ep_by_ret["Baseline"]["spatial_hi_gap_c"],
                "true_base_danger_hrs": ep_by_ret["Baseline"]["worst_danger_hrs"],
                "true_base_hours_to_danger": ep_by_ret["Baseline"]["worst_hours_to_danger"],
                "true_is_danger": ep_by_ret["Baseline"]["worst_is_danger"],
                "r1_peak_hi": r1_hi,
                "r1_delta_hi_c": r1_delta_hi,
                "r1_danger_hrs": ep_by_ret["R1_Carbon_AirSeal_Insul"]["worst_danger_hrs"],
                "r1_maladaptation": r1_maladapt,
                "r1_co2_red_pct": round(r1_co2_red_pct, 1),
                "r3_peak_hi": ep_by_ret["R3_Passive_CoolRoof_Shade"]["worst_peak_hi_c"],
                "r3_dh30_red_pct": round(r3_dh_red_pct, 1),
                "r4_peak_hi": ep_by_ret["R4_CoOpt_Resilient_Decarb"]["worst_peak_hi_c"],
                "r4_danger_hrs": ep_by_ret["R4_CoOpt_Resilient_Decarb"]["worst_danger_hrs"],
                "r4_co2_red_pct": round(r4_co2_red_pct, 1),
                "r4_dh30_red_pct": round(r4_dh_red_pct, 1),
                # Auditor metrics
                "wb_cv_rmse_pct": wb_cvrmse,
                "rm0_cv_rmse_pct": rm0_cvrmse,
                "sensor_48h_rmse_c": sensor_rmse,
                "pred_wb_peak_hi": pred_wb_base["peak_hi_c"],
                "pred_room_0s_peak_hi": pred_rm0_base["peak_hi_c"],
                "pred_room_48h_peak_hi": pred_rm48_base["peak_hi_c"],
                "err_wb_hi_c": round(abs(pred_wb_base["peak_hi_c"] - base_hi), 2),
                "err_rm0_hi_c": round(abs(pred_rm0_base["peak_hi_c"] - base_hi), 2),
                "err_rm48_hi_c": round(abs(pred_rm48_base["peak_hi_c"] - base_hi), 2),
                "err_wb_hrs_to_danger": round(abs(pred_wb_base["hours_to_danger"] - ep_by_ret["Baseline"]["worst_hours_to_danger"]), 1),
                "err_rm0_hrs_to_danger": round(abs(pred_rm0_base["hours_to_danger"] - ep_by_ret["Baseline"]["worst_hours_to_danger"]), 1),
                "err_rm48_hrs_to_danger": round(abs(pred_rm48_base["hours_to_danger"] - ep_by_ret["Baseline"]["worst_hours_to_danger"]), 1),
                "wb_detects_r1_maladapt": bool(pred_wb_r1["peak_hi_c"] > pred_wb_base["peak_hi_c"] + 0.5),
                "rm0_detects_r1_maladapt": bool(pred_rm0_r1["peak_hi_c"] > pred_rm0_base["peak_hi_c"] + 0.5),
                "rm48_detects_r1_maladapt": bool(pred_rm48_r1["peak_hi_c"] > pred_rm48_base["peak_hi_c"] + 0.5),
                "pred_cm_48h": round(p_rm48.cm_kj_m2k, 1),
            }
            scenario_records.append(rec)

        print(f"[Done] {pid} across 5 urban climates ({total_scenarios}/60)", flush=True)

    # 4. Dirty-BIM Case Study: Schependomlaan_Dirty vs Schependomlaan_Design (Chicago & Phoenix)
    dirty_case = {}
    if dirty_list:
        dirty_proj = dirty_list[0]
        clean_proj = next(p for p in projects if p["project_id"] == "Schependomlaan_Design")
        d_rooms = [_dict_to_room(r) for r in dirty_proj["rooms"] if r["room_id"] in set(dirty_proj["representative_room_ids"])]
        c_rooms = [_dict_to_room(r) for r in clean_proj["rooms"] if r["room_id"] in set(clean_proj["representative_room_ids"])]
        p_case = ResilienceThermalParams(
            u_wall=1.15, u_roof=0.85, u_window=3.1, shgc=0.70,
            infiltration_ach=0.95, lpd_w_m2=9.5, cm_kj_m2k=125.0, roof_albedo=0.16, nv_ach_max=0.55
        )
        for city in ["Chicago", "Houston", "Phoenix"]:
            dirty_case[city] = {}
            for rid in ["Baseline", "R1_Carbon_AirSeal_Insul", "R3_Passive_CoolRoof_Shade", "R4_CoOpt_Resilient_Decarb"]:
                pr = apply_retrofit(p_case, rid)
                ep_d = run_energyplus_room_blackout(d_rooms, pr, city, uhi_day_c=1.0, uhi_night_c=2.5)
                ep_c = run_energyplus_room_blackout(c_rooms, pr, city, uhi_day_c=1.0, uhi_night_c=2.5)
                wd_rm = max(ep_d.values(), key=lambda v: v["peak_hi_c"])
                wc_rm = max(ep_c.values(), key=lambda v: v["peak_hi_c"])
                bd_rm = min(ep_d.values(), key=lambda v: v["peak_hi_c"])
                dirty_case[city][rid] = {
                    "dirty_worst_peak_hi": wd_rm["peak_hi_c"],
                    "clean_worst_peak_hi": wc_rm["peak_hi_c"],
                    "dirty_best_peak_hi": bd_rm["peak_hi_c"],
                    "dirty_worst_danger_hrs": wd_rm["danger_hours_hi39"],
                    "clean_worst_danger_hrs": wc_rm["danger_hours_hi39"],
                    "dirty_worst_hi_72": wd_rm["hi_72"],
                    "dirty_best_hi_72": bd_rm["hi_72"],
                    "dirty_worst_t_72": wd_rm["t_in_72"],
                }

    # 5. Nested LOBO Asymmetric Conformal Risk Control
    crc_summary = run_nested_lobo_asymmetric_crc(scenario_records, alphas=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30])

    # Aggregate statistics
    def _mean(key):
        return round(float(np.mean([r[key] for r in scenario_records])), 2)

    agg = {
        "n_scenarios": len(scenario_records),
        "n_buildings": len(projects),
        "n_cities": len(CITIES),
        "mean_spatial_hi_gap_c": _mean("true_spatial_hi_gap_c"),
        "max_spatial_hi_gap_c": round(max(r["true_spatial_hi_gap_c"] for r in scenario_records), 2),
        "r1_maladaptation_rate_pct": round(100.0 * maladaptation_events / len(scenario_records), 1),
        "r1_mean_delta_hi_c": _mean("r1_delta_hi_c"),
        "r1_mean_co2_red_pct": _mean("r1_co2_red_pct"),
        "r4_mean_co2_red_pct": _mean("r4_co2_red_pct"),
        "r4_mean_dh30_red_pct": _mean("r4_dh30_red_pct"),
        "wb_mean_cv_rmse_pct": _mean("wb_cv_rmse_pct"),
        "rm0_mean_cv_rmse_pct": _mean("rm0_cv_rmse_pct"),
        "wb_ashrae14_pass_pct": round(100.0 * np.mean([r["wb_cv_rmse_pct"] <= 15.0 for r in scenario_records]), 1),
        "wb_peak_hi_mae_c": _mean("err_wb_hi_c"),
        "rm0_peak_hi_mae_c": _mean("err_rm0_hi_c"),
        "rm48_peak_hi_mae_c": _mean("err_rm48_hi_c"),
        "wb_hrs_to_danger_mae": _mean("err_wb_hrs_to_danger"),
        "rm0_hrs_to_danger_mae": _mean("err_rm0_hrs_to_danger"),
        "rm48_hrs_to_danger_mae": _mean("err_rm48_hrs_to_danger"),
        "wb_maladapt_recall_pct": round(100.0 * np.mean([r["wb_detects_r1_maladapt"] for r in scenario_records if r["r1_maladaptation"]]), 1) if maladaptation_events else 0.0,
        "rm0_maladapt_recall_pct": round(100.0 * np.mean([r["rm0_detects_r1_maladapt"] for r in scenario_records if r["r1_maladaptation"]]), 1) if maladaptation_events else 0.0,
        "rm48_maladapt_recall_pct": round(100.0 * np.mean([r["rm48_detects_r1_maladapt"] for r in scenario_records if r["r1_maladaptation"]]), 1) if maladaptation_events else 0.0,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }

    out = {
        "aggregate": agg,
        "lobo_asymmetric_crc": crc_summary,
        "dirty_bim_schependomlaan": dirty_case,
        "scenarios": scenario_records,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== TIER 1 AGGREGATE SUMMARY ===")
    print(json.dumps(agg, indent=2))
    print("\n=== LOBO ASYMMETRIC CRC ===")
    print(json.dumps(crc_summary, indent=2))


if __name__ == "__main__":
    main()
