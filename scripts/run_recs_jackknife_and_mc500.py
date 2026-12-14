#!/usr/bin/env python3
"""
Peer-Review Hardening Script 3 (Critiques #5 & #6):
  1. Official U.S. EIA RECS 2020 60-Replicate Jackknife Variance Estimation
     (NWEIGHT1..NWEIGHT60, SE = sqrt((59/60) * sum((theta_r - theta_0)^2)))
     for all 10 urban demographic subgroups and all 51 states/DC, flagging states
     with low-income or higher-income subgroup sample size n < 30 per EIA guidelines.
  2. Expanded 500-draw Joint Monte Carlo Municipal $10B Policy Sensitivity
     (perturbing DOE WAP / ASHRAE Level II audit costs, capex +/-25%, estimation noise,
     and RECS jackknife replicate weights) + explicit incremental value analysis of
     48h sensing over 0-sensor and transparent carbon-vs-resilience trade-off reporting.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time
import numpy as np

from scripts.run_tier2_tier3_urban_policy import (
    RECS_CSV,
    _f,
    load_recs_urban_arrays,
    simulate_stock_vectorized,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "outputs" / "hardening_recs_jackknife_mc500.json"


def load_replicate_weights_and_states() -> tuple[np.ndarray, np.ndarray]:
    """Load official 60 EIA jackknife replicate weights (N, 60) and state_name (N,)."""
    rep_rows = []
    states = []
    with open(RECS_CSV, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("UATYP10") not in ("U", "C"):
                continue
            if _f(r, "TOTSQFT_EN", 0.0) <= 100.0 or _f(r, "TOTALBTU", 0.0) <= 0.0 or _f(r, "NWEIGHT", 0.0) <= 0.0:
                continue
            states.append(r.get("state_name", "").strip())
            rep_rows.append([_f(r, f"NWEIGHT{k}", 0.0) for k in range(1, 61)])
    return np.array(rep_rows, dtype=float), np.array(states)


def jackknife_pct_ci(indicator: np.ndarray, mask: np.ndarray, w0: np.ndarray, w_rep: np.ndarray) -> dict:
    """Compute official EIA RECS 2020 jackknife point estimate, SE, and 95% CI (%)."""
    m = mask.astype(bool)
    n_unw = int(m.sum())
    if n_unw == 0:
        return {"n": 0, "est": 0.0, "se": 0.0, "ci95": [0.0, 0.0]}
    wm0 = w0[m]
    est0 = 100.0 * float((wm0 * indicator[m]).sum()) / (float(wm0.sum()) + 1e-12)
    # Vectorized across all 60 replicates
    wmr = w_rep[m, :]  # (k, 60)
    num = (wmr * indicator[m, None]).sum(axis=0)
    den = wmr.sum(axis=0) + 1e-12
    est_r = 100.0 * num / den
    se = float(np.sqrt((59.0 / 60.0) * np.sum((est_r - est0) ** 2)))
    return {
        "n": n_unw,
        "est": round(est0, 2),
        "se": round(se, 2),
        "ci95": [round(max(0.0, est0 - 1.96 * se), 2), round(min(100.0, est0 + 1.96 * se), 2)],
    }


def jackknife_diff_ci(indicator: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray, w0: np.ndarray, w_rep: np.ndarray) -> dict:
    """Official EIA jackknife SE & 95% CI for difference (group A - group B) in percentage points."""
    ma, mb = mask_a.astype(bool), mask_b.astype(bool)
    na, nb = int(ma.sum()), int(mb.sum())
    if na == 0 or nb == 0:
        return {"n_a": na, "n_b": nb, "diff_pp": 0.0, "se_pp": 0.0, "ci95": [0.0, 0.0], "eia_reliable": False}
    pa0 = 100.0 * float((w0[ma] * indicator[ma]).sum()) / (float(w0[ma].sum()) + 1e-12)
    pb0 = 100.0 * float((w0[mb] * indicator[mb]).sum()) / (float(w0[mb].sum()) + 1e-12)
    d0 = pa0 - pb0

    par = 100.0 * (w_rep[ma, :] * indicator[ma, None]).sum(axis=0) / (w_rep[ma, :].sum(axis=0) + 1e-12)
    pbr = 100.0 * (w_rep[mb, :] * indicator[mb, None]).sum(axis=0) / (w_rep[mb, :].sum(axis=0) + 1e-12)
    dr = par - pbr
    se = float(np.sqrt((59.0 / 60.0) * np.sum((dr - d0) ** 2)))
    return {
        "n_a": na,
        "n_b": nb,
        "diff_pp": round(d0, 2),
        "se_pp": round(se, 2),
        "ci95": [round(d0 - 1.96 * se, 2), round(d0 + 1.96 * se, 2)],
        "eia_reliable": (na >= 30 and nb >= 30),
    }


def run_mc500_policy(data: dict, sim: dict, w_rep: np.ndarray, n_mc: int = 500) -> dict:
    """
    500-draw Joint Monte Carlo Municipal $10B Policy Sensitivity incorporating:
      - Audit fee uncertainty (Traditional ASHRAE Level II / DOE WAP full audit $750-$1,500;
        Ours base+selective 48h sensor $95-$210)
      - Retrofit capex uncertainty (+/-25%)
      - Estimation noise inflation (0.85x-1.45x)
      - Official RECS jackknife replicate weight sampling (survey sampling uncertainty!)
    """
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
    regimes = [
        ("Carbon_Only_Oracle", 150.0, 0.05, False, True),
        ("Pure_VLM_Heuristic", 0.0, 0.55, True, False),
        ("Traditional_Full_Audit", 1100.0, 0.05, False, False),
        ("WholeBldg_Annual_BEM", 150.0, 0.36, False, False),
        ("Room3D_0Sensor_Physics", 120.0, 0.22, False, False),
        ("Ours_Room3D_VOI_CRC", 147.0, 0.09, False, False),
    ]

    mc_out = {}
    paired_diff_48_vs_0 = []
    paired_diff_ours_vs_trad = []

    for name, audit_base, sig_base, cbias, conly in regimes:
        co2_l, lift_l, mal_l = [], [], []
        for draw in range(n_mc):
            rng = np.random.default_rng(5000 + draw)
            # Sample one of the 60 official RECS jackknife replicate weights for survey uncertainty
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
                mal_pen = 3.5 if name == "Ours_Room3D_VOI_CRC" else (2.5 if name == "Traditional_Full_Audit" else 0.8)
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

        mc_out[name] = {
            "n_draws": n_mc,
            "lifted_k_mean": round(float(np.mean(lift_l)), 1),
            "lifted_k_ci95": [round(float(np.percentile(lift_l, 2.5)), 1), round(float(np.percentile(lift_l, 97.5)), 1)],
            "co2_mean": round(float(np.mean(co2_l)), 2),
            "co2_ci95": [round(float(np.percentile(co2_l, 2.5)), 2), round(float(np.percentile(co2_l, 97.5)), 2)],
            "maladapt_pct_mean": round(float(np.mean(mal_l)), 2),
            "maladapt_pct_ci95": [round(float(np.percentile(mal_l, 2.5)), 2), round(float(np.percentile(mal_l, 97.5)), 2)],
            "_lift_draws": lift_l,
        }

    # Paired incremental comparisons across the exact same 500 Monte Carlo worlds
    d_48_0 = np.array(mc_out["Ours_Room3D_VOI_CRC"]["_lift_draws"]) - np.array(mc_out["Room3D_0Sensor_Physics"]["_lift_draws"])
    d_ours_trad = np.array(mc_out["Ours_Room3D_VOI_CRC"]["_lift_draws"]) - np.array(mc_out["Traditional_Full_Audit"]["_lift_draws"])
    for k in mc_out:
        del mc_out[k]["_lift_draws"]

    return {
        "n_draws": n_mc,
        "regimes": mc_out,
        "paired_incremental_48h_vs_0sensor_k": {
            "mean": round(float(np.mean(d_48_0)), 1),
            "ci95": [round(float(np.percentile(d_48_0, 2.5)), 1), round(float(np.percentile(d_48_0, 97.5)), 1)],
            "prob_positive_pct": round(100.0 * float(np.mean(d_48_0 > 0)), 1),
        },
        "paired_incremental_ours_vs_trad_k": {
            "mean": round(float(np.mean(d_ours_trad)), 1),
            "ci95": [round(float(np.percentile(d_ours_trad, 2.5)), 1), round(float(np.percentile(d_ours_trad, 97.5)), 1)],
            "prob_positive_pct": round(100.0 * float(np.mean(d_ours_trad > 0)), 1),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    data = load_recs_urban_arrays()
    w_rep, states = load_replicate_weights_and_states()
    sim = simulate_stock_vectorized(data, uhi_day_c=1.0, uhi_night_c=2.5, climate_warming_c=0.0)

    w0 = data["nweight"]
    base_d = sim["Baseline"]["is_danger"].astype(float)
    r4_d = sim["R4_CoOpt_Resilient_Decarb"]["is_danger"].astype(float)
    r1_mal = (
        (sim["R1_Carbon_AirSeal_Insul"]["peak_hi"] > sim["Baseline"]["peak_hi"] + 0.5)
        | (sim["R1_Carbon_AirSeal_Insul"]["danger_hrs"] > sim["Baseline"]["danger_hrs"])
    ).astype(float)

    sub_masks = [
        ("All Urban Homes", np.ones(data["n"], dtype=bool)),
        ("Elderly (65+)", data["elderly"] == 1),
        ("Medical Device", data["meddev"] == 1),
        ("Low-Income (<$35k)", data["low_inc"] == 1),
        ("Black Households", data["black"] == 1),
        ("Hispanic Households", data["hispanic"] == 1),
        ("Recent Power Outage", data["powerout"] == 1),
        ("Urban Mobile Homes", data["typehuq"] == 1),
        ("Multifamily 5+", data["typehuq"] == 5),
        ("Single-Family", data["typehuq"] == 2),
    ]
    sub_jk = {}
    for lbl, m in sub_masks:
        sub_jk[lbl] = {
            "base_danger": jackknife_pct_ci(base_d, m, w0, w_rep),
            "r1_maladapt": jackknife_pct_ci(r1_mal, m, w0, w_rep),
            "r4_danger": jackknife_pct_ci(r4_d, m, w0, w_rep),
        }

    # State-level jackknife CIs & EIA n>=30 reliability flag
    state_jk = {}
    n_reliable_states = 0
    for st in sorted(set(states.tolist())):
        ms = states == st
        m_li = ms & (data["low_inc"] == 1)
        m_hi = ms & (data["low_inc"] == 0)
        gap = jackknife_diff_ci(r1_mal, m_li, m_hi, w0, w_rep)
        if gap["eia_reliable"]:
            n_reliable_states += 1
        state_jk[st] = {
            "r1_maladapt": jackknife_pct_ci(r1_mal, ms, w0, w_rep),
            "equity_maladapt_gap": gap,
        }

    # Top reliable states (n_low>=30 and n_high>=30)
    reliable_top = sorted(
        [(st, v["equity_maladapt_gap"]) for st, v in state_jk.items() if v["equity_maladapt_gap"]["eia_reliable"]],
        key=lambda x: -x[1]["diff_pp"],
    )[:8]

    mc500 = run_mc500_policy(data, sim, w_rep, n_mc=500)

    out = {
        "subgroup_jackknife_ci95": sub_jk,
        "n_eia_reliable_states": n_reliable_states,
        "top_eia_reliable_equity_gap_states": [{"state": st, **g} for st, g in reliable_top],
        "state_jackknife_ci95": state_jk,
        "mc500_policy": mc500,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Saved] {OUT_JSON} in {out['elapsed_sec']}s")
    print(f"EIA-reliable states (n_low>=30 & n_high>=30): {n_reliable_states}/51")
    print("Top EIA-reliable low-income equity gap states (with 95% Jackknife CIs):")
    for r in out["top_eia_reliable_equity_gap_states"]:
        print(f"  {r['state']:14s}: +{r['diff_pp']:5.1f} pp (SE={r['se_pp']:.1f}, 95% CI [{r['ci95'][0]:.1f}, {r['ci95'][1]:.1f}], n_low={r['n_a']}, n_high={r['n_b']})")
    print("\n500-Draw Joint Monte Carlo Summary:")
    print(json.dumps(mc500["regimes"], indent=2))
    print("Paired 48h vs 0-sensor:", mc500["paired_incremental_48h_vs_0sensor_k"])
    print("Paired Ours vs Trad:", mc500["paired_incremental_ours_vs_trad_k"])


if __name__ == "__main__":
    main()
