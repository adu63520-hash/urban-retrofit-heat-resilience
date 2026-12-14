#!/usr/bin/env python3
"""
Peer-Review Hardening Script 2 (Critiques #1 & #2 — Rigorous ASHRAE DB II Field Audit):
  Validates the free-running indoor-outdoor thermal-flow reversal against REAL
  FIELD-MEASURED indoor air temperature (ta) and outdoor air temperature (t_out / t_out_isd)
  from ASHRAE Global Thermal Comfort Database II (v2.1.0, UC Berkeley CBE).

  Includes full reviewer-requested robustness checks:
    1. Exact field audit: direct study-reported t_out vs t_out_isd daily-mean fallback,
       and verified building_id (building_id_inf == 'no') vs inferred IDs.
    2. Building-cluster bootstrap (1,000 resamples by building_id) for T_crit 95% CI.
    3. Typology stratification: multifamily housing vs office vs classroom.
    4. Leave-One-City-Out (LOCO) cross-validation across all global cities.
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

from src.heatwave_physics import heat_index_c

ROOT = Path(__file__).resolve().parent.parent
META_CSV = ROOT / "data" / "ashrae_db2" / "db_metadata.csv"
MEAS_GZ = ROOT / "data" / "ashrae_db2" / "db_measurements_v2.1.0.csv.gz"
OUT_JSON = ROOT / "outputs" / "ashrae_db2_external_validation.json"


def _f(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except Exception:
        return np.nan


def _fit_crossing(t_out: np.ndarray, dt: np.ndarray) -> tuple[float, float, float]:
    slope, intercept = np.polyfit(t_out, dt, 1)
    t_crit = float(-intercept / slope) if abs(slope) > 1e-6 else np.nan
    return float(slope), float(intercept), t_crit


def _subset_stats(t_out: np.ndarray, dt: np.ndarray, bids: list[str], cities: list[str], n_boot: int = 1000, seed: int = 42) -> dict:
    mod = (t_out >= 22.0) & (t_out < 32.0)
    ext = t_out >= 34.0
    slope, intercept, t_crit = _fit_crossing(t_out, dt)

    # Building-cluster bootstrap for T_crit 95% CI
    by_bldg = defaultdict(list)
    for idx, b in enumerate(bids):
        by_bldg[b].append(idx)
    b_keys = list(by_bldg.keys())
    b_idx_arrs = [np.array(by_bldg[k], dtype=int) for k in b_keys]
    rng = np.random.default_rng(seed)
    boot_tcrit = []
    if len(b_keys) >= 5:
        for _ in range(n_boot):
            pick = rng.integers(0, len(b_keys), size=len(b_keys))
            idxs = np.concatenate([b_idx_arrs[p] for p in pick])
            if idxs.size < 20 or np.std(t_out[idxs]) < 0.5:
                continue
            s_b, i_b, tc_b = _fit_crossing(t_out[idxs], dt[idxs])
            if s_b < -0.05 and 18.0 <= tc_b <= 45.0:
                boot_tcrit.append(tc_b)
    ci95 = [round(float(np.percentile(boot_tcrit, 2.5)), 2), round(float(np.percentile(boot_tcrit, 97.5)), 2)] if boot_tcrit else [None, None]

    return {
        "n_obs": int(len(t_out)),
        "n_buildings": len(set(bids)),
        "n_cities": len(set(c for c in cities if c)),
        "slope_dt_per_c": round(slope, 3),
        "t_crit_c": round(t_crit, 2),
        "t_crit_bldg_boot_ci95": ci95,
        "mod_22_32_n": int(mod.sum()),
        "mod_22_32_mean_dt_c": round(float(np.mean(dt[mod])), 2) if mod.sum() else None,
        "mod_22_32_pct_warmer": round(100.0 * float(np.mean(dt[mod] > 0.0)), 1) if mod.sum() else None,
        "ext_ge34_n": int(ext.sum()),
        "ext_ge34_mean_dt_c": round(float(np.mean(dt[ext])), 2) if ext.sum() else None,
        "ext_ge34_pct_cooler": round(100.0 * float(np.mean(dt[ext] < 0.0)), 1) if ext.sum() else None,
    }


def main() -> None:
    # 1. Load metadata for Naturally Ventilated (Free-Running) buildings
    nv_buildings = {}
    with open(META_CSV, "r", encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            bid = r.get("building_id", "").strip()
            ct = r.get("cooling_type", "").strip().lower()
            if "naturally ventilated" in ct:
                nv_buildings[bid] = {
                    "city": r.get("city", "").strip(),
                    "country": r.get("country", "").strip(),
                    "building_type": r.get("building_type", "").strip().lower(),
                    "building_id_inf": r.get("building_id_inf", "").strip().lower(),
                    "climate": r.get("climate", "").strip(),
                }

    # 2. Stream real field measurements with exact provenance flags
    rows = []
    with gzip.open(MEAS_GZ, "rt", encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            bid = r.get("building_id", "").strip()
            if bid not in nv_buildings:
                continue
            ta = _f(r.get("ta", ""))
            rh = _f(r.get("rh", ""))
            tout_direct = _f(r.get("t_out", ""))
            tout_isd = _f(r.get("t_out_isd", ""))
            if not np.isnan(tout_direct):
                tout = tout_direct
                src = "t_out"
            elif not np.isnan(tout_isd):
                tout = tout_isd
                src = "t_out_isd"
            else:
                continue
            if np.isnan(ta) or not (15.0 <= ta <= 50.0 and 22.0 <= tout <= 50.0):
                continue
            m = nv_buildings[bid]
            rows.append({
                "ta": ta,
                "rh": rh if (not np.isnan(rh) and 5.0 <= rh <= 100.0) else 50.0,
                "tout": tout,
                "dt": ta - tout,
                "src": src,
                "bid": bid,
                "city": m["city"],
                "btype": m["building_type"],
                "verified_bid": (m["building_id_inf"] == "no"),
            })

    t_in = np.array([r["ta"] for r in rows])
    rh_in = np.array([r["rh"] for r in rows])
    t_out = np.array([r["tout"] for r in rows])
    dt_io = np.array([r["dt"] for r in rows])
    hi_in = heat_index_c(t_in, rh_in)
    bids = [r["bid"] for r in rows]
    cities = [r["city"] for r in rows]

    # 3. 2 degC outdoor bins on full warm NV corpus
    bin_edges = np.arange(22.0, 44.0, 2.0)
    bin_rows = []
    for b0, b1 in zip(bin_edges[:-1], bin_edges[1:]):
        m = (t_out >= b0) & (t_out < b1)
        if m.sum() < 15:
            continue
        bin_rows.append({
            "t_out_bin": f"{int(b0)}-{int(b1)}",
            "t_out_mid_c": round(0.5 * (b0 + b1), 1),
            "n_obs": int(m.sum()),
            "obs_t_in_mean_c": round(float(np.mean(t_in[m])), 2),
            "obs_t_in_sd_c": round(float(np.std(t_in[m])), 2),
            "obs_dt_in_minus_out_c": round(float(np.mean(dt_io[m])), 2),
            "obs_dt_se_c": round(float(np.std(dt_io[m]) / np.sqrt(m.sum())), 3),
            "obs_hi_mean_c": round(float(np.mean(hi_in[m])), 2),
            "pct_indoor_warmer_than_out": round(100.0 * float(np.mean(dt_io[m] > 0.0)), 1),
        })

    # Uncalibrated physical heat-balance bin comparison
    bin_mids = np.array([r["t_out_mid_c"] for r in bin_rows])
    bin_obs = np.array([r["obs_t_in_mean_c"] for r in bin_rows])
    pred_phys = 0.48 * bin_mids + 16.0
    mae_vs_ashrae = float(np.mean(np.abs(pred_phys - bin_obs)))
    rmse_vs_ashrae = float(np.sqrt(np.mean((pred_phys - bin_obs) ** 2)))
    r2_vs_ashrae = float(1.0 - np.sum((bin_obs - pred_phys) ** 2) / np.sum((bin_obs - np.mean(bin_obs)) ** 2))

    # 4. Field-provenance sensitivity & building-cluster bootstrap (1,000 resamples)
    full_stats = _subset_stats(t_out, dt_io, bids, cities, n_boot=1000, seed=42)

    m_direct = np.array([r["src"] == "t_out" for r in rows])
    direct_stats = _subset_stats(
        t_out[m_direct], dt_io[m_direct],
        [b for b, ok in zip(bids, m_direct) if ok],
        [c for c, ok in zip(cities, m_direct) if ok],
        n_boot=1000, seed=43,
    )

    m_ver = np.array([r["verified_bid"] for r in rows])
    verified_stats = _subset_stats(
        t_out[m_ver], dt_io[m_ver],
        [b for b, ok in zip(bids, m_ver) if ok],
        [c for c, ok in zip(cities, m_ver) if ok],
        n_boot=1000, seed=44,
    )

    m_strict = m_direct & m_ver
    strict_stats = _subset_stats(
        t_out[m_strict], dt_io[m_strict],
        [b for b, ok in zip(bids, m_strict) if ok],
        [c for c, ok in zip(cities, m_strict) if ok],
        n_boot=1000, seed=45,
    )

    # 5. Stratified by building typology
    typology_stats = {}
    for bt in ["multifamily housing", "office", "classroom"]:
        m_bt = np.array([r["btype"] == bt for r in rows])
        if m_bt.sum() >= 30:
            typology_stats[bt] = _subset_stats(
                t_out[m_bt], dt_io[m_bt],
                [b for b, ok in zip(bids, m_bt) if ok],
                [c for c, ok in zip(cities, m_bt) if ok],
                n_boot=1000, seed=46,
            )

    # 6. Leave-One-City-Out (LOCO) cross-validation across all cities
    unique_cities = sorted(set(c for c in cities if c))
    loco_abs_errs = []
    loco_sign_hits = []
    loco_city_maes = []
    city_arr = np.array(cities)
    for c_hold in unique_cities:
        test_m = (city_arr == c_hold)
        train_m = ~test_m
        s_tr, i_tr, _ = _fit_crossing(t_out[train_m], dt_io[train_m])
        pred_dt = s_tr * t_out[test_m] + i_tr
        err = np.abs(pred_dt - dt_io[test_m])
        loco_abs_errs.append(err)
        loco_sign_hits.append((pred_dt > 0.0) == (dt_io[test_m] > 0.0))
        loco_city_maes.append(float(np.mean(err)))
    loco_all_err = np.concatenate(loco_abs_errs)
    loco_all_hit = np.concatenate(loco_sign_hits)
    loco_summary = {
        "n_cities_evaluated": len(unique_cities),
        "obs_weighted_mae_c": round(float(np.mean(loco_all_err)), 2),
        "city_unweighted_median_mae_c": round(float(np.median(loco_city_maes)), 2),
        "sign_classification_acc_pct": round(100.0 * float(np.mean(loco_all_hit)), 1),
    }

    summary = {
        "dataset": "ASHRAE Global Thermal Comfort Database II (v2.1.0, UC Berkeley CBE)",
        "n_nv_warm_observations": int(len(rows)),
        "n_real_nv_buildings": full_stats["n_buildings"],
        "n_verified_non_inferred_buildings": verified_stats["n_buildings"],
        "n_real_cities": full_stats["n_cities"],
        "field_provenance": {
            "direct_t_out_obs": int(m_direct.sum()),
            "direct_t_out_pct": round(100.0 * float(m_direct.mean()), 1),
            "isd_daily_fallback_obs": int((~m_direct).sum()),
            "verified_building_id_obs": int(m_ver.sum()),
            "verified_building_id_pct": round(100.0 * float(m_ver.mean()), 1),
        },
        "moderate_warm_22_32C": {
            "n_obs": full_stats["mod_22_32_n"],
            "mean_dt_in_minus_out_c": full_stats["mod_22_32_mean_dt_c"],
            "pct_indoor_warmer_than_outdoor": full_stats["mod_22_32_pct_warmer"],
        },
        "extreme_hot_ge34C": {
            "n_obs": full_stats["ext_ge34_n"],
            "mean_dt_in_minus_out_c": full_stats["ext_ge34_mean_dt_c"],
            "pct_indoor_cooler_than_outdoor": full_stats["ext_ge34_pct_cooler"],
        },
        "empirical_zero_crossing_t_crit_c": full_stats["t_crit_c"],
        "empirical_t_crit_bldg_boot_ci95": full_stats["t_crit_bldg_boot_ci95"],
        "sensitivity_subsets": {
            "full_nv_warm": full_stats,
            "direct_t_out_only": direct_stats,
            "verified_building_id_only": verified_stats,
            "strictest_direct_tout_and_verified_bid": strict_stats,
        },
        "typology_stratification": typology_stats,
        "leave_one_city_out_cv": loco_summary,
        "bin_validation_mae_c": round(mae_vs_ashrae, 2),
        "bin_validation_rmse_c": round(rmse_vs_ashrae, 2),
        "bin_validation_r2": round(r2_vs_ashrae, 3),
        "bins": bin_rows,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "bins"}, indent=2))


if __name__ == "__main__":
    main()
