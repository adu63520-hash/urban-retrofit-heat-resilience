"""
Multimodal Closed-Loop VLM-Physics Auditor for Urban Heatwave-Blackout Resilience:
  1. Visual Rendering: Renders a compact architectural geometry & facade-exposure
     preview PNG from the 3D-recovered building topology for multimodal VLM input.
  2. Stage A (Pure VLM Intuition & Visual-Semantic Prior): Queries local Ollama VLM
     (qwen2.5vl:7b, llama3.2-vision:11b, qwen2.5vl:32b) to:
       (a) Directly recommend a retrofit & predict blackout safety (No-Physics baseline),
       (b) Output structured JSON physical priors mu_VLM (including hidden thermal mass
           Cm, roof albedo, SHGC, U-values, infiltration, night-flush potential).
  3. Stage B (Closed-Loop Residual Critique -> Neuro-Symbolic Fault Weights):
     Feeds physics residual diagnostics (monthly winter/summer bill mismatch +
     optional 48h daytime-peak / nighttime-decay slope mismatch) back to the VLM,
     which outputs parameter-level fault-flexibility weights w_i in [0.35, 2.60].
  4. Stage C (Equal-Regularization MAP Physics Update, lambda = 0.08):
     Solves the VLM-weighted regularized physics inverse problem on both 12-month
     utility bills and (when triggered by VOI/CRC) 48-hour indoor temperature logs.
"""

from __future__ import annotations

import base64
from dataclasses import asdict
import io
import json
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import requests
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .heatwave_physics import (
    ResilienceThermalParams,
    RoomThermalSpec,
    apply_retrofit,
    simulate_annual_energy_rc,
    simulate_room_transient_blackout,
)

OLLAMA_URL = "http://localhost:11434/api/chat"

# Fixed ASHRAE/Engineering default prior (for strict equal-regularization comparison against VLM prior)
DEFAULT_PRIOR = ResilienceThermalParams(
    u_wall=0.85,
    u_roof=0.60,
    u_window=2.80,
    shgc=0.58,
    infiltration_ach=0.72,
    lpd_w_m2=9.5,
    heating_cop=0.88,
    cooling_cop=2.90,
    cm_kj_m2k=160.0,
    roof_albedo=0.25,
    nv_ach_max=0.60,
)

PARAM_KEYS = [
    "u_wall", "u_roof", "shgc", "infiltration_ach",
    "lpd_w_m2", "heating_cop", "cooling_cop",
    "cm_kj_m2k", "roof_albedo", "nv_ach_max",
]

PARAM_BOUNDS = {
    "u_wall": (0.18, 2.20),
    "u_roof": (0.15, 1.80),
    "shgc": (0.18, 0.82),
    "infiltration_ach": (0.12, 2.00),
    "lpd_w_m2": (3.0, 20.0),
    "heating_cop": (0.70, 1.25),
    "cooling_cop": (2.0, 4.5),
    "cm_kj_m2k": (55.0, 350.0),
    "roof_albedo": (0.10, 0.78),
    "nv_ach_max": (0.10, 2.50),
}


def render_building_visual_b64(proj: Dict, city: str) -> str:
    """Render a compact visual summary PNG of 3D-recovered building geometry & cardinal exposure."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.6), dpi=100)
    # Left: Cardinal wall vs window areas
    dirs = ["N", "E", "S", "W"]
    walls = [float(proj["total_ext_wall_by_dir"].get(d, 0.0)) for d in dirs]
    wins = [float(proj["total_win_by_dir"].get(d, 0.0)) for d in dirs]
    x = np.arange(4)
    ax1.bar(x - 0.18, walls, 0.35, color="#3C5488", label="Ext Wall (m2)")
    ax1.bar(x + 0.18, wins, 0.35, color="#4DBBD5", label="Window (m2)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(dirs)
    ax1.set_title(f"{proj['project_id']} ({proj['typology']})", fontsize=8.5)
    ax1.legend(fontsize=7)

    # Right: Building topology metrics
    ax2.axis("off")
    txt = (
        f"City: {city}\n"
        f"Typology: {proj['typology']}\n"
        f"Recovered Storeys: {proj['n_storeys']}\n"
        f"Recovered Rooms: {proj['n_rooms']}\n"
        f"Top-Floor Rooms: {proj['n_top_floor_rooms']}\n"
        f"Cross-Vent Rooms: {proj['n_cross_vent_rooms']}/{proj['n_rooms']}\n"
        f"Total Floor Area: {proj['total_floor_area_m2']:.0f} m2\n"
        f"Mean Height: {proj['mean_storey_height_m']:.2f} m"
    )
    ax2.text(0.05, 0.92, txt, va="top", ha="left", fontsize=8.5, family="monospace")
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json(text: str) -> Dict:
    """Robustly parse first JSON object from VLM response."""
    text = text.strip()
    # Strip markdown fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        # Try cleaning trailing commas
        cleaned = re.sub(r",\s*([}\]])", r"\1", m.group(0))
        try:
            return json.loads(cleaned)
        except Exception:
            return {}


def call_ollama_vlm(
    prompt: str,
    image_b64: Optional[str] = None,
    model: str = "qwen2.5vl:7b",
    temperature: float = 0.1,
    timeout: int = 90,
) -> Tuple[Dict, float, str]:
    """Call local Ollama multimodal chat API and return (parsed_json, latency_sec, raw_text)."""
    t0 = time.perf_counter()
    msg: Dict = {"role": "user", "content": prompt}
    if image_b64:
        msg["images"] = [image_b64]
    payload = {
        "model": model,
        "messages": [msg],
        "stream": False,
        "options": {"temperature": temperature, "num_predict": 380},
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
        resp.raise_for_status()
        raw = resp.json().get("message", {}).get("content", "")
        parsed = _extract_json(raw)
        return parsed, round(time.perf_counter() - t0, 2), raw
    except Exception as exc:
        return {}, round(time.perf_counter() - t0, 2), f"ERROR: {exc}"


def query_vlm_initial_prior_and_intuition(
    proj: Dict,
    city: str,
    model: str = "qwen2.5vl:7b",
    image_b64: Optional[str] = None,
) -> Tuple[ResilienceThermalParams, Dict, float]:
    """
    Stage A: Query local VLM with architectural geometry image + urban context.
    Returns:
      - mu_vlm: ResilienceThermalParams visual-semantic prior
      - intuition: VLM's pure (no-physics) retrofit choice & blackout safety prediction
      - latency_sec
    """
    if image_b64 is None:
        image_b64 = render_building_visual_b64(proj, city)

    prompt = f"""You are an urban building physics and climate-resilience auditor.
Inspect the attached building geometry summary for project '{proj['project_id']}' ({proj['typology']}) in {city} (urban heat island environment).
Recovered 3D geometry: {proj['n_storeys']} storeys, {proj['n_rooms']} rooms ({proj['n_top_floor_rooms']} top-floor, {proj['n_cross_vent_rooms']} cross-ventilated), floor area {proj['total_floor_area_m2']:.0f} m2, cardinal glazing {proj['total_win_by_dir']}.

Task: Estimate realistic existing-building thermal & transient heat-resilience parameters AND give your direct retrofit recommendation (without running simulation) among:
- "R1_Carbon_AirSeal_Insul" (air sealing + wall/roof insulation)
- "R2_Carbon_HeatPump" (high-efficiency heat pump electrification)
- "R3_Passive_CoolRoof_Shade" (cool roof + exterior solar shading + night-flush ventilation)
- "R4_CoOpt_Resilient_Decarb" (combined envelope + shading + cool roof + night-flush + heat pump)

Return ONLY a valid JSON object with these exact numeric fields:
{{
  "u_wall": <float 0.3-2.0 W/m2K>,
  "u_roof": <float 0.2-1.5 W/m2K>,
  "shgc": <float 0.35-0.80>,
  "infiltration_ach": <float 0.3-1.6 h-1>,
  "lpd_w_m2": <float 5.0-16.0 W/m2>,
  "heating_cop": <float 0.75-1.05>,
  "cooling_cop": <float 2.2-3.6>,
  "cm_kj_m2k": <float 65-320 kJ/m2K; low for residential wood/curtainwall, high for concrete/healthcare/institutional>,
  "roof_albedo": <float 0.12-0.45>,
  "nv_ach_max": <float 0.2-1.2 h-1>,
  "direct_recommended_retrofit": "<one of the 4 IDs above>",
  "predicts_r1_maladaptation": <true or false>,
  "predicts_blackout_danger": <true or false>
}}"""

    parsed, lat, raw = call_ollama_vlm(prompt, image_b64=image_b64, model=model)

    def _gf(k: str, default: float) -> float:
        try:
            v = float(parsed.get(k, default))
            lo, hi = PARAM_BOUNDS[k]
            return float(np.clip(v, lo, hi))
        except Exception:
            return default

    mu_vlm = ResilienceThermalParams(
        u_wall=_gf("u_wall", DEFAULT_PRIOR.u_wall),
        u_roof=_gf("u_roof", DEFAULT_PRIOR.u_roof),
        u_window=2.80,
        shgc=_gf("shgc", DEFAULT_PRIOR.shgc),
        infiltration_ach=_gf("infiltration_ach", DEFAULT_PRIOR.infiltration_ach),
        lpd_w_m2=_gf("lpd_w_m2", DEFAULT_PRIOR.lpd_w_m2),
        heating_cop=_gf("heating_cop", DEFAULT_PRIOR.heating_cop),
        cooling_cop=_gf("cooling_cop", DEFAULT_PRIOR.cooling_cop),
        cm_kj_m2k=_gf("cm_kj_m2k", DEFAULT_PRIOR.cm_kj_m2k),
        roof_albedo=_gf("roof_albedo", DEFAULT_PRIOR.roof_albedo),
        nv_ach_max=_gf("nv_ach_max", DEFAULT_PRIOR.nv_ach_max),
    ).clip_physical()

    rec_ret = str(parsed.get("direct_recommended_retrofit", "R1_Carbon_AirSeal_Insul"))
    valid_rets = {"R1_Carbon_AirSeal_Insul", "R2_Carbon_HeatPump", "R3_Passive_CoolRoof_Shade", "R4_CoOpt_Resilient_Decarb"}
    if rec_ret not in valid_rets:
        rec_ret = "R1_Carbon_AirSeal_Insul"

    intuition = {
        "direct_recommended_retrofit": rec_ret,
        "predicts_r1_maladaptation": bool(parsed.get("predicts_r1_maladaptation", False)),
        "predicts_blackout_danger": bool(parsed.get("predicts_blackout_danger", True)),
        "parsed_ok": len(parsed) >= 5,
    }
    return mu_vlm, intuition, lat


def query_vlm_closed_loop_fault_weights(
    proj: Dict,
    city: str,
    mu_vlm: ResilienceThermalParams,
    monthly_residuals_pct: Dict[str, float],
    transient_diag: Optional[Dict[str, float]] = None,
    model: str = "qwen2.5vl:7b",
) -> Tuple[Dict[str, float], float]:
    """
    Stage B (Closed-Loop Neuro-Symbolic Feedback):
    Feed physical energy & transient temperature residual diagnostics back to the VLM.
    VLM outputs parameter-level fault-flexibility weights w_i in [0.4, 2.5]:
      - w_i > 1.0 relaxes regularization so the physics MAP solver frees that parameter;
      - w_i < 1.0 tightens trust in the prior.
    """
    tr_str = ""
    if transient_diag is not None:
        tr_str = (
            f"\n48-hour indoor temperature sensor diagnostics (sim - obs):\n"
            f"- Daytime peak temperature bias: {transient_diag['day_peak_bias_c']:+.2f} degC\n"
            f"- Nighttime cooling-lag bias: {transient_diag['night_min_bias_c']:+.2f} degC\n"
            f"- Diurnal amplitude ratio (sim/obs): {transient_diag['amp_ratio']:.2f}\n"
            f"Physics hint: amplitude ratio >1.1 or <0.9 implicates thermal mass (cm_kj_m2k); "
            f"daytime peak bias implicates shgc/roof_albedo/u_roof; nighttime lag implicates nv_ach_max/infiltration_ach."
        )

    prompt = f"""You are a neuro-symbolic building physics diagnostic controller in a closed-loop calibration for '{proj['project_id']}' ({proj['typology']}) in {city}.
Current open-loop simulation residuals (sim - obs):
- Winter heating bill bias: {monthly_residuals_pct['winter_bias_pct']:+.1f}%
- Summer cooling bill bias: {monthly_residuals_pct['summer_bias_pct']:+.1f}%
- Shoulder baseload bias: {monthly_residuals_pct['shoulder_bias_pct']:+.1f}%
- Monthly CV-RMSE: {monthly_residuals_pct['cv_rmse_pct']:.1f}%{tr_str}

Output fault-flexibility weights w_i in [0.4, 2.5] for each parameter (higher weight = allow MAP physics solver to adjust that parameter more freely to eliminate the residual; lower weight = keep close to prior).
Return ONLY a valid JSON object:
{{
  "u_wall": <float 0.4-2.5>,
  "u_roof": <float 0.4-2.5>,
  "shgc": <float 0.4-2.5>,
  "infiltration_ach": <float 0.4-2.5>,
  "lpd_w_m2": <float 0.4-2.5>,
  "heating_cop": <float 0.4-2.5>,
  "cooling_cop": <float 0.4-2.5>,
  "cm_kj_m2k": <float 0.4-2.5>,
  "roof_albedo": <float 0.4-2.5>,
  "nv_ach_max": <float 0.4-2.5>
}}"""

    parsed, lat, _ = call_ollama_vlm(prompt, image_b64=None, model=model, temperature=0.1)
    weights = {}
    for k in PARAM_KEYS:
        try:
            weights[k] = float(np.clip(float(parsed.get(k, 1.0)), 0.4, 2.5))
        except Exception:
            weights[k] = 1.0
    return weights, lat


def solve_equal_reg_map_bills(
    rooms: List[RoomThermalSpec],
    obs_monthly: np.ndarray,
    wd,
    grid_ef: float,
    prior: ResilienceThermalParams,
    fault_weights: Optional[Dict[str, float]] = None,
    lambda_reg: float = 0.08,
) -> Tuple[ResilienceThermalParams, float]:
    """
    Strictly equal-regularization (lambda_reg = 0.08) MAP solver on 12-month utility bills.
    Preserves prior's transient parameters (cm_kj_m2k, roof_albedo, nv_ach_max) untouched
    since monthly bills carry negligible Fisher information on them.
    """
    bill_keys = ["u_wall", "u_roof", "shgc", "infiltration_ach", "lpd_w_m2", "heating_cop", "cooling_cop"]
    x0 = np.array([getattr(prior, k) for k in bill_keys], dtype=float)
    lb = np.array([PARAM_BOUNDS[k][0] for k in bill_keys], dtype=float)
    ub = np.array([PARAM_BOUNDS[k][1] for k in bill_keys], dtype=float)
    span = np.maximum(ub - lb, 0.2)
    w_vec = np.array([fault_weights.get(k, 1.0) if fault_weights else 1.0 for k in bill_keys], dtype=float)
    mean_obs = float(np.mean(obs_monthly)) + 1e-6

    def _to_p(x):
        q = ResilienceThermalParams(**asdict(prior))
        for i, k in enumerate(bill_keys):
            setattr(q, k, float(x[i]))
        return q.clip_physical()

    def resid(x):
        sim = np.array(simulate_annual_energy_rc(rooms, _to_p(x), wd, grid_ef)["monthly_total_kwh"])
        r_data = (sim - obs_monthly) / mean_obs
        r_reg = np.sqrt(lambda_reg) * (x - x0) / (span * w_vec)
        return np.concatenate([r_data, r_reg])

    res = least_squares(resid, x0, bounds=(lb, ub), diff_step=0.02, max_nfev=60, xtol=1e-4, ftol=1e-4)
    p_fit = _to_p(res.x)
    sim_m = np.array(simulate_annual_energy_rc(rooms, p_fit, wd, grid_ef)["monthly_total_kwh"])
    cv_rmse = 100.0 * float(np.sqrt(np.sum((obs_monthly - sim_m) ** 2) / 11.0)) / mean_obs
    return p_fit, round(cv_rmse, 2)


def solve_equal_reg_map_48h_sensor(
    worst_room: RoomThermalSpec,
    base_fit: ResilienceThermalParams,
    obs_t_48h: np.ndarray,
    wd,
    fault_weights: Optional[Dict[str, float]] = None,
    lambda_reg: float = 0.08,
) -> Tuple[ResilienceThermalParams, float]:
    """
    Strictly equal-regularization (lambda_reg = 0.08) closed-loop 48h sensor MAP assimilation
    for transient resilience parameters [cm_kj_m2k, shgc, roof_albedo, nv_ach_max, u_roof, infiltration_ach].
    """
    tr_keys = ["cm_kj_m2k", "shgc", "roof_albedo", "nv_ach_max", "u_roof", "infiltration_ach"]
    x0 = np.array([getattr(base_fit, k) for k in tr_keys], dtype=float)
    lb = np.array([PARAM_BOUNDS[k][0] for k in tr_keys], dtype=float)
    ub = np.array([PARAM_BOUNDS[k][1] for k in tr_keys], dtype=float)
    span = np.maximum(ub - lb, 0.2)
    w_vec = np.array([fault_weights.get(k, 1.0) if fault_weights else 1.0 for k in tr_keys], dtype=float)

    def _to_p(x):
        q = ResilienceThermalParams(**asdict(base_fit))
        for i, k in enumerate(tr_keys):
            setattr(q, k, float(x[i]))
        return q.clip_physical()

    def resid(x):
        sim_t = np.array(simulate_room_transient_blackout(
            worst_room, _to_p(x), wd, blackout_hours=48, warmup_hours=48, ac_before_blackout=True
        )["t_in_72"])[:48]
        r_data = (sim_t - obs_t_48h) / 1.0
        r_reg = np.sqrt(lambda_reg) * (x - x0) / (span * w_vec)
        return np.concatenate([r_data, r_reg])

    res = least_squares(resid, x0, bounds=(lb, ub), diff_step=0.02, max_nfev=45, xtol=1e-4, ftol=1e-4)
    p_post = _to_p(res.x)
    sim_t = np.array(simulate_room_transient_blackout(
        worst_room, p_post, wd, blackout_hours=48, warmup_hours=48, ac_before_blackout=True
    )["t_in_72"])[:48]
    sensor_rmse = float(np.sqrt(np.mean((sim_t - obs_t_48h) ** 2)))
    return p_post, round(sensor_rmse, 2)


def compute_bill_residual_diag(sim_monthly: np.ndarray, obs_monthly: np.ndarray) -> Dict[str, float]:
    mean_o = float(np.mean(obs_monthly)) + 1e-6
    cv_rmse = 100.0 * float(np.sqrt(np.sum((obs_monthly - sim_monthly) ** 2) / 11.0)) / mean_o
    winter = [0, 1, 11]
    summer = [5, 6, 7]
    shoulder = [3, 4, 8, 9]
    w_b = 100.0 * float(np.sum(sim_monthly[winter] - obs_monthly[winter])) / (float(np.sum(obs_monthly[winter])) + 1e-6)
    s_b = 100.0 * float(np.sum(sim_monthly[summer] - obs_monthly[summer])) / (float(np.sum(obs_monthly[summer])) + 1e-6)
    sh_b = 100.0 * float(np.sum(sim_monthly[shoulder] - obs_monthly[shoulder])) / (float(np.sum(obs_monthly[shoulder])) + 1e-6)
    return {
        "cv_rmse_pct": round(cv_rmse, 2),
        "winter_bias_pct": round(w_b, 1),
        "summer_bias_pct": round(s_b, 1),
        "shoulder_bias_pct": round(sh_b, 1),
    }


def compute_transient_residual_diag(sim_t_48h: np.ndarray, obs_t_48h: np.ndarray) -> Dict[str, float]:
    sim_p = float(np.max(sim_t_48h))
    obs_p = float(np.max(obs_t_48h))
    sim_m = float(np.min(sim_t_48h[12:]))
    obs_m = float(np.min(obs_t_48h[12:]))
    sim_amp = max(0.5, sim_p - sim_m)
    obs_amp = max(0.5, obs_p - obs_m)
    return {
        "day_peak_bias_c": round(sim_p - obs_p, 2),
        "night_min_bias_c": round(sim_m - obs_m, 2),
        "amp_ratio": round(sim_amp / obs_amp, 2),
    }
