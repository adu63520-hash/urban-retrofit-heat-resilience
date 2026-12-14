#!/usr/bin/env python3
"""
Phase 0 Empirical Probe for Nature Cities Study:
  1. Audit U.S. EIA RECS 2020 urban housing vulnerability (UATYP10, POWEROUT,
     MEDICALDEV, HHAGE, HOUSEHOLDER_RACE, NOACBROKE/NOACEL, thermal mass/WALLTYPE).
  2. Identify peak 72-hour extreme heatwave windows across 5 major U.S. urban EPWs
     (Phoenix, Houston, Chicago, Washington, Los Angeles).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RECS_CSV = ROOT / "data" / "recs2020" / "recs2020_public_v7.csv"
EPW_DIR = ROOT / "data" / "epw"
OUT_JSON = ROOT / "outputs" / "phase0_probe_summary.json"


def heat_index_c(t_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """NOAA Rothfusz regression Heat Index in degC."""
    t_f = t_c * 9.0 / 5.0 + 32.0
    rh = np.clip(rh, 1.0, 100.0)
    hi_simple = 0.5 * (t_f + 61.0 + (t_f - 68.0) * 1.2 + rh * 0.094)
    hi_f = (
        -42.379
        + 2.04901523 * t_f
        + 10.14333127 * rh
        - 0.22475541 * t_f * rh
        - 0.00683783 * t_f * t_f
        - 0.05481717 * rh * rh
        + 0.00122874 * t_f * t_f * rh
        + 0.00085282 * t_f * rh * rh
        - 0.00000199 * t_f * t_f * rh * rh
    )
    # Adjustments per NWS
    adj1 = np.where((rh < 13.0) & (t_f >= 80.0) & (t_f <= 112.0),
                    -((13.0 - rh) / 4.0) * np.sqrt(np.maximum(0.0, (17.0 - np.abs(t_f - 95.0)) / 17.0)), 0.0)
    adj2 = np.where((rh > 85.0) & (t_f >= 80.0) & (t_f <= 87.0),
                    ((rh - 85.0) / 10.0) * ((87.0 - t_f) / 5.0), 0.0)
    hi_f = np.where(hi_simple < 80.0, hi_simple, hi_f + adj1 + adj2)
    return (hi_f - 32.0) * 5.0 / 9.0


def audit_recs_urban() -> dict:
    rows = []
    with open(RECS_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    def fval(r, k, default=0.0):
        try:
            return float(r[k])
        except Exception:
            return default

    total_w = sum(fval(r, "NWEIGHT") for r in rows)
    urban_rows = [r for r in rows if r.get("UATYP10") in ("U", "C")]
    ua_rows = [r for r in rows if r.get("UATYP10") == "U"]

    def summarize(subset, name):
        w = np.array([fval(r, "NWEIGHT") for r in subset])
        W = float(w.sum())
        elderly = np.array([1.0 if fval(r, "HHAGE") >= 65 else 0.0 for r in subset])
        meddev = np.array([1.0 if fval(r, "MEDICALDEV") == 1 else 0.0 for r in subset])
        powerout = np.array([1.0 if fval(r, "POWEROUT") == 1 else 0.0 for r in subset])
        nobackup = np.array([1.0 if fval(r, "BACKUP") != 1 else 0.0 for r in subset])
        no_ac = np.array([1.0 if fval(r, "AIRCOND") != 1 else 0.0 for r in subset])
        ac_issue = np.array([1.0 if (fval(r, "NOACBROKE") == 1 or fval(r, "NOACEL") == 1) else 0.0 for r in subset])
        low_inc = np.array([1.0 if fval(r, "MONEYPY") <= 9 else 0.0 for r in subset])  # <$35k
        apt_5plus = np.array([1.0 if fval(r, "TYPEHUQ") == 5 else 0.0 for r in subset])
        mobile = np.array([1.0 if fval(r, "TYPEHUQ") == 1 else 0.0 for r in subset])
        # High-vulnerability composite: elderly OR medical device OR low-income
        vuln = np.maximum.reduce([elderly, meddev, low_inc])
        # Compound outage-vulnerable: power outage & no backup & vulnerable
        comp_outage_vuln = powerout * nobackup * vuln

        # Race breakdown (HOUSEHOLDER_RACE: 1=White, 2=Black, 3=AIAN, 4=Asian, 5=NHPI, 6=Multi)
        black = np.array([1.0 if fval(r, "HOUSEHOLDER_RACE") == 2 else 0.0 for r in subset])
        hispanic = np.array([1.0 if fval(r, "SDESCENT") == 1 else 0.0 for r in subset])

        return {
            "group": name,
            "n_records": len(subset),
            "weighted_millions": round(W / 1e6, 2),
            "share_of_us_pct": round(100.0 * W / total_w, 2),
            "elderly_65plus_pct": round(100.0 * float((w * elderly).sum()) / W, 2),
            "medical_device_pct": round(100.0 * float((w * meddev).sum()) / W, 2),
            "medical_device_millions": round(float((w * meddev).sum()) / 1e6, 2),
            "power_outage_past_yr_pct": round(100.0 * float((w * powerout).sum()) / W, 2),
            "power_outage_millions": round(float((w * powerout).sum()) / 1e6, 2),
            "no_backup_power_pct": round(100.0 * float((w * nobackup).sum()) / W, 2),
            "no_ac_pct": round(100.0 * float((w * no_ac).sum()) / W, 2),
            "ac_broke_or_unaffordable_pct": round(100.0 * float((w * ac_issue).sum()) / W, 2),
            "low_income_lt35k_pct": round(100.0 * float((w * low_inc).sum()) / W, 2),
            "multifamily_5plus_pct": round(100.0 * float((w * apt_5plus).sum()) / W, 2),
            "mobile_home_pct": round(100.0 * float((w * mobile).sum()) / W, 2),
            "vulnerable_composite_pct": round(100.0 * float((w * vuln).sum()) / W, 2),
            "compound_outage_no_backup_vuln_millions": round(float((w * comp_outage_vuln).sum()) / 1e6, 2),
            "black_pct": round(100.0 * float((w * black).sum()) / W, 2),
            "hispanic_pct": round(100.0 * float((w * hispanic).sum()) / W, 2),
        }

    # Climate breakdown for Urban (U+C)
    clim_counts = {}
    for r in urban_rows:
        c = r.get("BA_climate", "Unknown")
        clim_counts[c] = clim_counts.get(c, 0.0) + fval(r, "NWEIGHT") / 1e6

    return {
        "all_us": summarize(rows, "All U.S."),
        "urban_all_UC": summarize(urban_rows, "Urban (U+C)"),
        "urbanized_areas_U": summarize(ua_rows, "Urbanized Areas (U)"),
        "urban_by_ba_climate_millions": {k: round(v, 2) for k, v in sorted(clim_counts.items(), key=lambda x: -x[1])},
    }


def audit_epw_heatwaves() -> dict:
    cities = ["Phoenix", "Houston", "Chicago", "Washington", "Los_Angeles"]
    out = {}
    for city in cities:
        epw = EPW_DIR / f"{city}.epw"
        t_db, rh, ghi, month, day, hour = [], [], [], [], [], []
        with open(epw, "r", encoding="utf-8", errors="ignore") as f:
            for idx, line in enumerate(f):
                if idx < 8:
                    continue
                parts = line.strip().split(",")
                if len(parts) < 20:
                    continue
                month.append(int(parts[1]))
                day.append(int(parts[2]))
                hour.append(int(parts[3]))
                t_db.append(float(parts[6]))
                rh.append(float(parts[8]))
                ghi.append(float(parts[13]))
        t_db = np.array(t_db)
        rh = np.array(rh)
        ghi = np.array(ghi)
        hi = heat_index_c(t_db, rh)
        # Find 72-hour rolling window with max mean Heat Index
        kernel = np.ones(72) / 72.0
        roll_hi = np.convolve(hi, kernel, mode="valid")
        start = int(np.argmax(roll_hi))
        end = start + 72
        out[city] = {
            "start_hour_idx": start,
            "start_date": f"{month[start]:02d}-{day[start]:02d} H{hour[start]:02d}",
            "end_date": f"{month[end-1]:02d}-{day[end-1]:02d} H{hour[end-1]:02d}",
            "peak_t_db_c": round(float(t_db[start:end].max()), 2),
            "min_t_db_c": round(float(t_db[start:end].min()), 2),
            "mean_t_db_c": round(float(t_db[start:end].mean()), 2),
            "diurnal_swing_c": round(float(t_db[start:end].max() - t_db[start:end].min()), 2),
            "mean_rh_pct": round(float(rh[start:end].mean()), 1),
            "peak_hi_c": round(float(hi[start:end].max()), 2),
            "mean_hi_c": round(float(hi[start:end].mean()), 2),
            "peak_ghi_wm2": round(float(ghi[start:end].max()), 1),
        }
    return out


def main() -> None:
    res = {
        "recs_urban_audit": audit_recs_urban(),
        "epw_72h_heatwaves": audit_epw_heatwaves(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
