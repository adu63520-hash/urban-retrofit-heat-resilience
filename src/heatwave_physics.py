"""
Transient Room-Level Heatwave + Blackout Physics Engine for Nature Cities Study:
  1. Official EPW reader with diurnal Urban Heat Island (UHI) amplification
     (preserving specific humidity via Magnus-Tetens saturation vapor pressure).
  2. NOAA Rothfusz Heat Index (HI) & Stull Wet-Bulb Temperature (Tw) calculators.
  3. Gold-Standard EnergyPlus 26.2.0 multi-zone room-level simulator:
     - Annual 8,760-hour operational energy & carbon simulation.
     - 72-hour compound heatwave + grid-blackout passive survivability simulation
       (with explicit thermal mass Cm, roof albedo, exterior shading/SHGC, and
       cross-ventilation night-flush).
  4. Fast Vectorized Transient 5R1C + Moisture/HI Surrogate for millisecond
     Jacobian/Laplace VOI, 48h sensor assimilation, and 14,415-home RECS urban runs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import math
import subprocess
import tempfile
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
EPW_DIR = ROOT / "data" / "epw"
ENERGYPLUS_BIN = Path.home() / ".local" / "bin" / "energyplus"

CITY_EPW_MAP: Dict[str, Path] = {
    "Phoenix": EPW_DIR / "Phoenix.epw",
    "Houston": EPW_DIR / "Houston.epw",
    "Chicago": EPW_DIR / "Chicago.epw",
    "Washington": EPW_DIR / "Washington.epw",
    "Los_Angeles": EPW_DIR / "Los_Angeles.epw",
}

# EPA eGRID 2022 / regional grid electricity emission factors (kg CO2 / kWh)
CITY_GRID_EF: Dict[str, float] = {
    "Phoenix": 0.41,      # WECC Southwest
    "Houston": 0.39,      # ERCOT
    "Chicago": 0.44,      # RFC West
    "Washington": 0.36,   # SERC / RFC East
    "Los_Angeles": 0.23,  # WECC California
}


# ---------------------------------------------------------------------------
# Psychrometrics & Heat-Health Metrics
# ---------------------------------------------------------------------------

def sat_vapor_pressure_hpa(t_c: np.ndarray) -> np.ndarray:
    """Magnus-Tetens saturation vapor pressure (hPa) for T in degC."""
    return 6.112 * np.exp((17.67 * t_c) / (t_c + 243.5))


def adjust_rh_for_warming(t_orig_c: np.ndarray, rh_orig: np.ndarray, delta_t_c: np.ndarray) -> np.ndarray:
    """Preserve specific humidity when adding UHI or climate warming delta_t_c."""
    e_actual = (np.clip(rh_orig, 1.0, 100.0) / 100.0) * sat_vapor_pressure_hpa(t_orig_c)
    e_new_sat = sat_vapor_pressure_hpa(t_orig_c + delta_t_c)
    return np.clip(100.0 * e_actual / np.maximum(e_new_sat, 1e-6), 5.0, 100.0)


def heat_index_c(t_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """NOAA Rothfusz regression Heat Index in degC."""
    t_c = np.asarray(t_c, dtype=float)
    rh = np.clip(np.asarray(rh, dtype=float), 1.0, 100.0)
    t_f = t_c * 9.0 / 5.0 + 32.0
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
    adj1 = np.where(
        (rh < 13.0) & (t_f >= 80.0) & (t_f <= 112.0),
        -((13.0 - rh) / 4.0) * np.sqrt(np.maximum(0.0, (17.0 - np.abs(t_f - 95.0)) / 17.0)),
        0.0,
    )
    adj2 = np.where(
        (rh > 85.0) & (t_f >= 80.0) & (t_f <= 87.0),
        ((rh - 85.0) / 10.0) * ((87.0 - t_f) / 5.0),
        0.0,
    )
    hi_f = np.where(hi_simple < 80.0, hi_simple, hi_f + adj1 + adj2)
    return (hi_f - 32.0) * 5.0 / 9.0


def wet_bulb_stull_c(t_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """Stull (2011) empirical wet-bulb temperature (degC)."""
    t = np.asarray(t_c, dtype=float)
    r = np.clip(np.asarray(rh, dtype=float), 5.0, 99.0)
    return (
        t * np.arctan(0.151977 * np.sqrt(r + 8.313659))
        + np.arctan(t + r)
        - np.arctan(r - 1.676331)
        + 0.00391838 * (r ** 1.5) * np.arctan(0.023101 * r)
        - 4.686035
    )


def compute_survivability_metrics(t_in_72: np.ndarray, rh_in_72: np.ndarray) -> Dict[str, float]:
    """Compute standardized 72h blackout heat-health survivability metrics."""
    hi = heat_index_c(t_in_72, rh_in_72)
    tw = wet_bulb_stull_c(t_in_72, rh_in_72)
    danger_mask = hi >= 39.4       # NWS Danger (103 degF)
    lethal_mask = hi >= 40.6       # NWS Extreme Danger / Lethal (105 degF)
    caution_mask = hi >= 32.2      # NWS Extreme Caution (90 degF)
    danger_hrs = float(np.sum(danger_mask))
    lethal_hrs = float(np.sum(lethal_mask))
    caution_hrs = float(np.sum(caution_mask))
    dh_30 = float(np.sum(np.maximum(0.0, t_in_72 - 30.0)))
    hi_dh_32 = float(np.sum(np.maximum(0.0, hi - 32.2)))
    idx_danger = np.where(danger_mask)[0]
    hours_to_danger = float(idx_danger[0]) if len(idx_danger) > 0 else 72.0
    return {
        "peak_t_in_c": round(float(np.max(t_in_72)), 2),
        "mean_t_in_c": round(float(np.mean(t_in_72)), 2),
        "peak_hi_c": round(float(np.max(hi)), 2),
        "mean_hi_c": round(float(np.mean(hi)), 2),
        "peak_tw_c": round(float(np.max(tw)), 2),
        "caution_hours_hi32": round(caution_hrs, 1),
        "danger_hours_hi39": round(danger_hrs, 1),
        "lethal_hours_hi406": round(lethal_hrs, 1),
        "degree_hours_over_30c": round(dh_30, 1),
        "hi_degree_hours_over_32": round(hi_dh_32, 1),
        "hours_to_danger": round(hours_to_danger, 1),
        "is_danger_risk": bool(danger_hrs >= 4.0 or float(np.max(hi)) >= 40.6),
    }


# ---------------------------------------------------------------------------
# EPW Weather Reader & UHI Amplifier
# ---------------------------------------------------------------------------

@dataclass
class WeatherData:
    city: str
    t_db: np.ndarray        # (8760,) degC
    rh: np.ndarray          # (8760,) %
    ghi: np.ndarray         # (8760,) W/m2
    dni: np.ndarray         # (8760,) W/m2
    dhi: np.ndarray         # (8760,) W/m2
    wind_speed: np.ndarray  # (8760,) m/s
    month: np.ndarray       # (8760,) 1..12
    day: np.ndarray         # (8760,) 1..31
    hour: np.ndarray        # (8760,) 1..24
    heatwave_start_hr: int  # start index of peak 72h heatwave


_WEATHER_CACHE: Dict[Tuple[str, float, float, float], WeatherData] = {}


def load_urban_weather(
    city: str,
    uhi_day_c: float = 1.0,
    uhi_night_c: float = 2.5,
    climate_warming_c: float = 0.0,
) -> WeatherData:
    """Load 8760h EPW and apply diurnal Urban Heat Island (UHI) + optional climate warming."""
    key = (city, uhi_day_c, uhi_night_c, climate_warming_c)
    if key in _WEATHER_CACHE:
        return _WEATHER_CACHE[key]

    epw_path = CITY_EPW_MAP[city]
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

    t_db_a = np.array(t_db[:8760], dtype=float)
    rh_a = np.array(rh[:8760], dtype=float)
    ghi_a = np.array(ghi[:8760], dtype=float)
    dni_a = np.array(dni[:8760], dtype=float)
    dhi_a = np.array(dhi[:8760], dtype=float)
    ws_a = np.array(ws[:8760], dtype=float)
    mo_a = np.array(mo[:8760], dtype=int)
    dy_a = np.array(dy[:8760], dtype=int)
    hr_a = np.array(hr[:8760], dtype=int)

    # Smooth diurnal UHI profile: peaks around 02:00-04:00, minimum around 14:00
    night_weight = 0.5 * (1.0 + np.cos(2.0 * np.pi * (hr_a - 3.0) / 24.0))
    delta_t = uhi_day_c + (uhi_night_c - uhi_day_c) * night_weight + climate_warming_c
    rh_adj = adjust_rh_for_warming(t_db_a, rh_a, delta_t)
    t_adj = t_db_a + delta_t

    hi = heat_index_c(t_adj, rh_adj)
    roll = np.convolve(hi, np.ones(72) / 72.0, mode="valid")
    hw_start = int(np.argmax(roll))
    # Align heatwave start to 00:00 of that day for clean EnergyPlus RunPeriod
    hw_start = max(24 * 7, (hw_start // 24) * 24)
    if hw_start + 72 > 8760:
        hw_start = 8760 - 72

    wd = WeatherData(
        city=city,
        t_db=t_adj,
        rh=rh_adj,
        ghi=ghi_a,
        dni=dni_a,
        dhi=dhi_a,
        wind_speed=ws_a,
        month=mo_a,
        day=dy_a,
        hour=hr_a,
        heatwave_start_hr=hw_start,
    )
    _WEATHER_CACHE[key] = wd
    return wd


def write_modified_epw(
    city: str,
    out_epw: Path,
    uhi_day_c: float = 1.0,
    uhi_night_c: float = 2.5,
    climate_warming_c: float = 0.0,
) -> WeatherData:
    """Write a UHI-amplified EPW file for EnergyPlus 26.2 gold-standard simulation."""
    wd = load_urban_weather(city, uhi_day_c, uhi_night_c, climate_warming_c)
    src_epw = CITY_EPW_MAP[city]
    out_lines: List[str] = []
    with open(src_epw, "r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if idx < 8:
                out_lines.append(line)
                continue
            h = idx - 8
            if h >= 8760:
                break
            p = line.rstrip("\r\n").split(",")
            if len(p) >= 22:
                t_new = wd.t_db[h]
                rh_new = wd.rh[h]
                # Dew point from T and RH (Magnus)
                gamma = math.log(max(rh_new, 1.0) / 100.0) + (17.67 * t_new) / (t_new + 243.5)
                t_dp = (243.5 * gamma) / (17.67 - gamma)
                p[6] = f"{t_new:.1f}"
                p[7] = f"{t_dp:.1f}"
                p[8] = f"{int(round(rh_new))}"
            out_lines.append(",".join(p) + "\n")
    out_epw.write_text("".join(out_lines), encoding="utf-8")
    return wd


# ---------------------------------------------------------------------------
# Building / Room Thermal Parameters & Retrofit Definitions
# ---------------------------------------------------------------------------

@dataclass
class ResilienceThermalParams:
    """Extended physical parameters governing both annual carbon and 72h blackout survivability."""
    u_wall: float = 0.85           # W/(m2*K)
    u_roof: float = 0.65           # W/(m2*K)
    u_window: float = 2.80         # W/(m2*K)
    shgc: float = 0.68             # Solar Heat Gain Coefficient
    infiltration_ach: float = 0.85 # Uncontrolled air leakage (h^-1)
    lpd_w_m2: float = 9.0          # Internal lighting + plug + occupant heat gain (W/m2)
    heating_cop: float = 0.85      # Heating system efficiency / COP
    cooling_cop: float = 2.80      # Cooling system COP
    cm_kj_m2k: float = 140.0       # Internal thermal mass capacitance (kJ/(m2*K)); 60=light, 150=med, 320=heavy
    roof_albedo: float = 0.18      # Roof solar reflectance (0.12 dark -> 0.72 cool roof)
    nv_ach_max: float = 0.4        # Operable night-flush ventilation capacity (h^-1)
    heating_setpoint_c: float = 20.5
    cooling_setpoint_c: float = 24.5

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    def clip_physical(self) -> "ResilienceThermalParams":
        return ResilienceThermalParams(
            u_wall=float(np.clip(self.u_wall, 0.12, 2.8)),
            u_roof=float(np.clip(self.u_roof, 0.10, 2.5)),
            u_window=float(np.clip(self.u_window, 0.70, 5.8)),
            shgc=float(np.clip(self.shgc, 0.12, 0.85)),
            infiltration_ach=float(np.clip(self.infiltration_ach, 0.10, 2.5)),
            lpd_w_m2=float(np.clip(self.lpd_w_m2, 2.0, 24.0)),
            heating_cop=float(np.clip(self.heating_cop, 0.65, 4.2)),
            cooling_cop=float(np.clip(self.cooling_cop, 1.8, 5.8)),
            cm_kj_m2k=float(np.clip(self.cm_kj_m2k, 50.0, 400.0)),
            roof_albedo=float(np.clip(self.roof_albedo, 0.10, 0.80)),
            nv_ach_max=float(np.clip(self.nv_ach_max, 0.0, 5.0)),
            heating_setpoint_c=self.heating_setpoint_c,
            cooling_setpoint_c=self.cooling_setpoint_c,
        )


def apply_retrofit(p: ResilienceThermalParams, retrofit_id: str) -> ResilienceThermalParams:
    """Apply canonical carbon-only, passive-resilience, or co-optimized retrofit packages."""
    q = ResilienceThermalParams(**asdict(p))
    if retrofit_id == "Baseline":
        return q
    elif retrofit_id == "R1_Carbon_AirSeal_Insul":
        # Pure carbon-oriented airtightening + wall/roof insulation (NO shading, NO cool roof, NO night-flush)
        # Classic maladaptation trigger in warm/hot climates: traps internal & solar gains during blackout!
        q.u_wall = min(q.u_wall, 0.22)
        q.u_roof = min(q.u_roof, 0.18)
        q.infiltration_ach = min(q.infiltration_ach, 0.20)
        q.nv_ach_max = min(q.nv_ach_max, 0.20)  # sealed envelope without operable night-flush
    elif retrofit_id == "R2_Carbon_HeatPump":
        # Pure electrification: great annual CO2 reduction, ZERO passive survivability during blackout!
        q.heating_cop = max(q.heating_cop, 3.20)
        q.cooling_cop = max(q.cooling_cop, 4.60)
    elif retrofit_id == "R3_Passive_CoolRoof_Shade":
        # Passive heat-resilience package: cool roof + exterior solar shading/low-SHGC + operable night-flush
        q.roof_albedo = max(q.roof_albedo, 0.72)
        q.shgc = min(q.shgc, 0.22)
        q.u_window = min(q.u_window, 1.40)
        q.nv_ach_max = max(q.nv_ach_max, 3.0)
    elif retrofit_id == "R4_CoOpt_Resilient_Decarb":
        # Co-optimized deep decarbonization + heat resilience
        q.u_wall = min(q.u_wall, 0.24)
        q.u_roof = min(q.u_roof, 0.18)
        q.roof_albedo = max(q.roof_albedo, 0.72)
        q.shgc = min(q.shgc, 0.22)
        q.u_window = min(q.u_window, 1.30)
        q.infiltration_ach = min(q.infiltration_ach, 0.28)
        q.nv_ach_max = max(q.nv_ach_max, 3.2)
        q.heating_cop = max(q.heating_cop, 3.20)
        q.cooling_cop = max(q.cooling_cop, 4.60)
    else:
        raise ValueError(f"Unknown retrofit_id: {retrofit_id}")
    return q.clip_physical()


@dataclass
class RoomThermalSpec:
    """Geometry & topological exposure of a single 3D-recovered room (or zone)."""
    room_id: str
    storey_idx: int
    is_top_floor: bool
    is_ground_floor: bool
    floor_area_m2: float
    height_m: float
    ext_wall_by_dir: Dict[str, float]   # N, E, S, W net wall area (m2)
    win_by_dir: Dict[str, float]        # N, E, S, W window area (m2)
    has_cross_ventilation: bool         # True if >=2 exterior orientations OR door-linked to opposite facade


# ---------------------------------------------------------------------------
# Fast Transient 5R1C + Moisture Surrogate (Room-Level & Building-Level)
# ---------------------------------------------------------------------------

def _directional_solar_wm2(wd: WeatherData) -> Dict[str, np.ndarray]:
    """Estimate hourly incident solar irradiance (W/m2) on N/E/S/W vertical facades & horizontal roof.
    Calibrated to EnergyPlus 26.2 summer vertical-surface incidence attenuation."""
    hr = wd.hour.astype(float)
    ghi = np.maximum(0.0, wd.ghi)
    dni = np.maximum(0.0, wd.dni)
    dhi = np.maximum(0.0, wd.dhi)
    # Summer high-altitude incidence cosine reduces direct beam on vertical facades
    w_e = np.exp(-0.5 * ((hr - 9.0) / 2.4) ** 2) * (ghi > 5.0)
    w_s = np.exp(-0.5 * ((hr - 13.0) / 2.8) ** 2) * (ghi > 5.0)
    w_w = np.exp(-0.5 * ((hr - 17.0) / 2.4) ** 2) * (ghi > 5.0)
    return {
        "N": 0.35 * dhi + 0.06 * ghi,
        "E": 0.38 * dhi + 0.34 * dni * w_e + 0.08 * ghi,
        "S": 0.38 * dhi + 0.28 * dni * w_s + 0.09 * ghi,
        "W": 0.38 * dhi + 0.38 * dni * w_w + 0.08 * ghi,
        "Roof": ghi,
    }


def simulate_room_transient_blackout(
    room: RoomThermalSpec,
    params: ResilienceThermalParams,
    wd: WeatherData,
    blackout_hours: int = 72,
    warmup_hours: int = 72,
    ac_before_blackout: bool = True,
) -> Dict:
    """
    Hourly transient 2-node thermal capacitance (Air + Thermal Mass) + moisture balance
    for a single room during a compound heatwave + grid blackout.
    """
    p = params.clip_physical()
    sol = _directional_solar_wm2(wd)

    h0 = max(warmup_hours, wd.heatwave_start_hr)
    s_idx = h0 - warmup_hours
    e_idx = min(8760, h0 + blackout_hours)
    n_steps = e_idx - s_idx

    a_fl = max(6.0, room.floor_area_m2)
    vol = a_fl * max(2.4, room.height_m)
    a_roof = a_fl if room.is_top_floor else 0.0
    a_wall_tot = sum(room.ext_wall_by_dir.values())
    a_win_tot = sum(room.win_by_dir.values())

    # Thermal conductances (W/K)
    h_wall = p.u_wall * a_wall_tot
    h_roof = p.u_roof * a_roof
    h_win = p.u_window * a_win_tot
    h_ground = 0.42 * a_fl if room.is_ground_floor else 0.0
    t_ground = float(np.mean(wd.t_db)) + 2.0  # deep slab ground coupling temperature
    # Internal thermal mass capacitance (J/K) and air-mass coupling conductance
    # Effective surface area of interior mass (floor + ceiling + internal partitions ~ 3.2 * a_fl)
    c_mass = p.cm_kj_m2k * 1000.0 * a_fl * 2.2
    h_am = 14.0 * a_fl  # internal convective+radiative coupling between air and thermal mass (W/K)
    c_air = 1200.0 * vol * 3.5  # effective air + furniture fast capacitance (J/K)

    # Effective night-flush capability depends on 3D room topology (cross-ventilation)
    topo_vent_mult = 1.0 if room.has_cross_ventilation else 0.35
    nv_cap = p.nv_ach_max * topo_vent_mult

    # Sub-hourly integration (dt = 900s, 4 steps/hr) for unconditional numerical stability
    dt = 900.0
    t_air = p.cooling_setpoint_c if ac_before_blackout else wd.t_db[s_idx]
    t_mass = t_air
    # Track indoor vapor pressure (hPa) for realistic indoor RH -> Heat Index
    e_in = (wd.rh[s_idx] / 100.0) * sat_vapor_pressure_hpa(wd.t_db[s_idx])
    if ac_before_blackout:
        e_in = min(e_in, 0.52 * sat_vapor_pressure_hpa(p.cooling_setpoint_c))

    t_in_hist = np.zeros(n_steps)
    rh_in_hist = np.zeros(n_steps)

    # Roof & wall sol-air coefficients
    alpha_roof = 1.0 - p.roof_albedo
    alpha_wall = 0.62
    r_ext_surf = 0.04  # m2K/W exterior surface film resistance

    for step in range(n_steps):
        hi_idx = s_idx + step
        is_blackout = step >= warmup_hours
        t_out = wd.t_db[hi_idx]
        rh_out = wd.rh[hi_idx]
        e_out = (rh_out / 100.0) * sat_vapor_pressure_hpa(t_out)

        # Sol-air equivalent temperatures for walls & roof
        q_sol_win = sum(room.win_by_dir.get(d, 0.0) * sol[d][hi_idx] for d in ("N", "E", "S", "W")) * p.shgc
        q_wall_sol = sum(
            room.ext_wall_by_dir.get(d, 0.0) * p.u_wall * (r_ext_surf * alpha_wall * sol[d][hi_idx])
            for d in ("N", "E", "S", "W")
        )
        q_roof_sol = a_roof * p.u_roof * (r_ext_surf * alpha_roof * sol["Roof"][hi_idx])

        # Internal gains: during blackout, plug/lighting drop to 25% + metabolic occupant heat (~3.2 W/m2)
        q_int = (0.25 * p.lpd_w_m2 + 3.2) * a_fl if is_blackout else (p.lpd_w_m2 + 3.2) * a_fl
        # Split solar + internal gains between air (35%) and thermal mass (65%)
        q_air_gain = 0.35 * (q_sol_win + q_int) + q_wall_sol + q_roof_sol
        q_mass_gain = 0.65 * (q_sol_win + q_int)

        for _ in range(4):
            # Operable night-flush ventilation during blackout when outdoor air is cooler
            ach_eff = p.infiltration_ach
            if is_blackout and nv_cap > 0.0 and (t_out < t_air - 1.0) and (t_air > 25.0):
                ach_eff += nv_cap
            h_vent = 0.34 * vol * ach_eff  # W/K

            h_tr = h_wall + h_roof + h_win + h_vent
            # Unconditionally stable implicit 2x2 linear solve for (t_air, t_mass)
            a11 = c_air / dt + h_tr + h_ground + h_am
            a12 = -h_am
            a21 = -h_am
            a22 = c_mass / dt + h_am
            b1 = (c_air / dt) * t_air + h_tr * t_out + h_ground * t_ground + q_air_gain
            b2 = (c_mass / dt) * t_mass + q_mass_gain
            det = a11 * a22 - a12 * a21
            t_air = (b1 * a22 - a12 * b2) / det
            t_mass = (a11 * b2 - b1 * a21) / det

            if (not is_blackout) and ac_before_blackout and (t_air > p.cooling_setpoint_c):
                t_air = p.cooling_setpoint_c
                e_in = min(e_in, 0.52 * sat_vapor_pressure_hpa(t_air))
            else:
                # Indoor moisture relaxes toward outdoor vapor pressure + small occupant latent gain
                tau_moist = max(0.08, ach_eff) / 3600.0
                e_in += (e_out - e_in) * (1.0 - math.exp(-tau_moist * dt)) + 0.000045 * dt

        rh_in = float(np.clip(100.0 * e_in / max(sat_vapor_pressure_hpa(t_air), 1e-6), 8.0, 98.0))
        t_in_hist[step] = t_air
        rh_in_hist[step] = rh_in

    t_72 = t_in_hist[warmup_hours:]
    rh_72 = rh_in_hist[warmup_hours:]
    metrics = compute_survivability_metrics(t_72, rh_72)
    metrics["room_id"] = room.room_id
    metrics["is_top_floor"] = room.is_top_floor
    metrics["has_cross_ventilation"] = room.has_cross_ventilation
    metrics["t_in_72"] = t_72.tolist()
    metrics["hi_72"] = heat_index_c(t_72, rh_72).tolist()
    return metrics


# ---------------------------------------------------------------------------
# Gold-Standard EnergyPlus 26.2 Multi-Zone Room-Level Blackout Probe
# ---------------------------------------------------------------------------

def run_energyplus_room_blackout(
    rooms: List[RoomThermalSpec],
    params: ResilienceThermalParams,
    city: str,
    uhi_day_c: float = 1.0,
    uhi_night_c: float = 2.5,
    climate_warming_c: float = 0.0,
) -> Dict[str, Dict]:
    """
    Execute Gold-Standard EnergyPlus 26.2.0 multi-zone room-level simulation for
    the exact 72-hour compound heatwave + grid blackout window (with 7-day AC warm-up).
    Returns per-room hourly temperature, RH, and survivability metrics.
    """
    p = params.clip_physical()
    r_wall = max(0.05, 1.0 / max(p.u_wall, 0.08) - 0.17)
    r_roof = max(0.05, 1.0 / max(p.u_roof, 0.08) - 0.14)
    # Thermal mass thickness of concrete interior layer scaled by cm_kj_m2k
    # Concrete rho=2200 kg/m3, cp=880 J/kgK -> 1936 kJ/(m3*K); 0.08m ~ 155 kJ/(m2*K)
    mass_thick = float(np.clip(p.cm_kj_m2k / 1936.0, 0.025, 0.22))
    solar_abs_roof = float(np.clip(1.0 - p.roof_albedo, 0.15, 0.92))

    with tempfile.TemporaryDirectory(prefix="ep_hw_") as tmp:
        tmp_dir = Path(tmp)
        epw_path = tmp_dir / f"{city}_UHI.epw"
        wd = write_modified_epw(city, epw_path, uhi_day_c, uhi_night_c, climate_warming_c)

        hw_start = wd.heatwave_start_hr
        sim_start = max(0, hw_start - 7 * 24)
        sim_end = min(8759, hw_start + 71)
        sm, sd = int(wd.month[sim_start]), int(wd.day[sim_start])
        em, ed = int(wd.month[sim_end]), int(wd.day[sim_end])
        bm, bd = int(wd.month[hw_start]), int(wd.day[hw_start])

        # Build multi-zone IDF
        zones_idf = []
        for idx, rm in enumerate(rooms):
            zname = f"Z_{idx}_{rm.room_id}"
            s_len = math.sqrt(max(6.0, rm.floor_area_m2))
            h = max(2.4, rm.height_m)
            x0 = idx * (s_len + 15.0)  # separate rooms spatially so they don't shade each other artificially
            vol = rm.floor_area_m2 * h

            # Floor & Roof
            roof_bc = "Outdoors" if rm.is_top_floor else "Adiabatic"
            roof_sun = "SunExposed" if rm.is_top_floor else "NoSun"
            roof_wind = "WindExposed" if rm.is_top_floor else "NoWind"
            roof_const = "RoofConst" if rm.is_top_floor else "IntMassSlab"

            floor_bc = "Ground" if rm.is_ground_floor else "Adiabatic"
            floor_const = "GroundFloorConst" if rm.is_ground_floor else "IntMassSlab"

            surf_blocks = [
                f"""
BuildingSurface:Detailed,
  {zname}_Floor, Floor, {floor_const}, {zname}, , {floor_bc}, , NoSun, NoWind, 0.0, 4,
  {x0:.2f}, {s_len:.2f}, 0.0,
  {x0:.2f}, 0.0, 0.0,
  {x0+s_len:.2f}, 0.0, 0.0,
  {x0+s_len:.2f}, {s_len:.2f}, 0.0;
BuildingSurface:Detailed,
  {zname}_Roof, Roof, {roof_const}, {zname}, , {roof_bc}, , {roof_sun}, {roof_wind}, 0.0, 4,
  {x0:.2f}, 0.0, {h:.2f},
  {x0:.2f}, {s_len:.2f}, {h:.2f},
  {x0+s_len:.2f}, {s_len:.2f}, {h:.2f},
  {x0+s_len:.2f}, 0.0, {h:.2f};"""
            ]

            # 4 Cardinal walls (exterior if area > 0.5 m2 else adiabatic interior partition)
            dir_verts = {
                "South": [(x0, 0.0, h), (x0, 0.0, 0.0), (x0 + s_len, 0.0, 0.0), (x0 + s_len, 0.0, h)],
                "North": [(x0 + s_len, s_len, h), (x0 + s_len, s_len, 0.0), (x0, s_len, 0.0), (x0, s_len, h)],
                "East":  [(x0 + s_len, 0.0, h), (x0 + s_len, 0.0, 0.0), (x0 + s_len, s_len, 0.0), (x0 + s_len, s_len, h)],
                "West":  [(x0, s_len, h), (x0, s_len, 0.0), (x0, 0.0, 0.0), (x0, 0.0, h)],
            }
            dir_key = {"South": "S", "North": "N", "East": "E", "West": "W"}
            for cname, verts in dir_verts.items():
                dk = dir_key[cname]
                ext_a = rm.ext_wall_by_dir.get(dk, 0.0)
                win_a = rm.win_by_dir.get(dk, 0.0)
                vstr = ",\n  ".join(f"{vx:.3f}, {vy:.3f}, {vz:.3f}" for vx, vy, vz in verts)
                if ext_a + win_a > 0.5:
                    surf_blocks.append(f"""
BuildingSurface:Detailed,
  {zname}_{cname}, Wall, ExtWallConst, {zname}, , Outdoors, , SunExposed, WindExposed, 0.5, 4,
  {vstr};""")
                    if win_a > 0.25:
                        # Fit window inside wall rectangle
                        wwr = min(0.85, win_a / max(s_len * h, 1.0))
                        frac = math.sqrt(wwr)
                        dx = 0.5 * (1.0 - frac)
                        dz = 0.5 * (1.0 - frac)
                        # Interpolate quad corners
                        def lerp2(u, v):
                            p00, p01, p11, p10 = verts[1], verts[0], verts[3], verts[2]
                            return (
                                (1 - u) * (1 - v) * p00[0] + u * (1 - v) * p10[0] + u * v * p11[0] + (1 - u) * v * p01[0],
                                (1 - u) * (1 - v) * p00[1] + u * (1 - v) * p10[1] + u * v * p11[1] + (1 - u) * v * p01[1],
                                (1 - u) * (1 - v) * p00[2] + u * (1 - v) * p10[2] + u * v * p11[2] + (1 - u) * v * p01[2],
                            )
                        wv = [lerp2(dx, 1 - dz), lerp2(dx, dz), lerp2(1 - dx, dz), lerp2(1 - dx, 1 - dz)]
                        wvstr = ",\n  ".join(f"{vx:.3f}, {vy:.3f}, {vz:.3f}" for vx, vy, vz in wv)
                        surf_blocks.append(f"""
FenestrationSurface:Detailed,
  {zname}_{cname}_Win, Window, WinConst, {zname}_{cname}, , , , , 4,
  {wvstr};""")
                else:
                    surf_blocks.append(f"""
BuildingSurface:Detailed,
  {zname}_{cname}, Wall, IntMassSlab, {zname}, , Adiabatic, , NoSun, NoWind, 0.0, 4,
  {vstr};""")

            topo_mult = 1.0 if rm.has_cross_ventilation else 0.35
            nv_ach = p.nv_ach_max * topo_mult

            zones_idf.append(f"""
Zone,
  {zname}, 0, 0, 0, 0, 1, 1, {h:.2f}, {vol:.2f};
{''.join(surf_blocks)}
ZoneInfiltration:DesignFlowRate,
  {zname}_Infil, {zname}, AlwaysOn, AirChanges/Hour, , , , {p.infiltration_ach:.3f}, 1, 0, 0, 0;
ZoneVentilation:DesignFlowRate,
  {zname}_NightFlush, {zname}, BlackoutVentSched, AirChanges/Hour, , , , {nv_ach:.3f}, Natural, 0, 1, 1, 0, 0, 0,
  25.0, , 100.0, , 1.0, , 40.0;
ElectricEquipment,
  {zname}_IntGain, {zname}, IntGainSched, Watts/Area, , {p.lpd_w_m2:.2f}, , 0.0, 0.4, 0.0;
People,
  {zname}_Occ, {zname}, AlwaysOn, Area/Person, , , 25.0, 0.3, autocalculate, ActSched;
ZoneControl:Thermostat,
  {zname}_Tstat, {zname}, TstatTypeSched, ThermostatSetpoint:DualSetpoint, {zname}_DualSP;
ThermostatSetpoint:DualSetpoint,
  {zname}_DualSP, HeatSP, CoolSP;
ZoneHVAC:IdealLoadsAirSystem,
  {zname}_Ideal, HVACAvailSched, {zname}_Supply, , , 50, 13, 0.0156, 0.0077, NoLimit, , , NoLimit;
ZoneHVAC:EquipmentConnections,
  {zname}, {zname}_EqList, {zname}_Supply, , {zname}_AirNode, {zname}_RetNode;
ZoneHVAC:EquipmentList,
  {zname}_EqList, SequentialLoad, ZoneHVAC:IdealLoadsAirSystem, {zname}_Ideal, 1, 1, , ;
""")

        # Schedule: HVAC available until day before blackout, OFF during blackout!
        # Find date of day before blackout
        pre_hr = max(0, hw_start - 1)
        pm, pd = int(wd.month[pre_hr]), int(wd.day[pre_hr])

        idf = f"""Version, 26.2;
Timestep, 4;
Building, UrbanHeatwaveResilience, 0.0, City, 0.04, 0.4, FullExterior, 25, 6;
SimulationControl, No, No, No, No, Yes;
RunPeriod,
  HeatwaveBlackout, {sm}, {sd}, , {em}, {ed}, , Sunday, No, No, No, Yes, Yes;
GlobalGeometryRules, UpperLeftCorner, CounterClockWise, World;

ScheduleTypeLimits, Fraction, 0.0, 1.0, Continuous;
ScheduleTypeLimits, Temperature, -50.0, 100.0, Continuous;
ScheduleTypeLimits, ControlType, 0, 4, Discrete;
ScheduleTypeLimits, Activity, 0.0, 500.0, Continuous;

Schedule:Constant, AlwaysOn, Fraction, 1.0;
Schedule:Constant, TstatTypeSched, ControlType, 4;
Schedule:Constant, HeatSP, Temperature, {p.heating_setpoint_c:.1f};
Schedule:Constant, CoolSP, Temperature, {p.cooling_setpoint_c:.1f};
Schedule:Constant, ActSched, Activity, 110.0;

Schedule:Compact,
  HVACAvailSched, Fraction,
  Through: {pm}/{pd}, For: AllDays, Until: 24:00, 1.0,
  Through: 12/31, For: AllDays, Until: 24:00, 0.0;

Schedule:Compact,
  BlackoutVentSched, Fraction,
  Through: {pm}/{pd}, For: AllDays, Until: 24:00, 0.0,
  Through: 12/31, For: AllDays, Until: 24:00, 1.0;

Schedule:Compact,
  IntGainSched, Fraction,
  Through: {pm}/{pd}, For: AllDays, Until: 24:00, 1.0,
  Through: 12/31, For: AllDays, Until: 24:00, 0.25;

Material:NoMass, WallInsul, MediumRough, {r_wall:.4f}, 0.9, 0.62, 0.62;
Material:NoMass, RoofInsul, MediumRough, {r_roof:.4f}, 0.9, {solar_abs_roof:.3f}, {solar_abs_roof:.3f};
Material:NoMass, GroundInsul, MediumRough, 2.0, 0.9, 0.7, 0.7;
Material,
  ThermalMassLayer, MediumRough, {mass_thick:.4f}, 1.4, 2200.0, 880.0, 0.9, 0.6, 0.6;
WindowMaterial:SimpleGlazingSystem,
  SimpleWin, {p.u_window:.3f}, {p.shgc:.3f}, 0.60;

Construction, ExtWallConst, WallInsul, ThermalMassLayer;
Construction, RoofConst, RoofInsul, ThermalMassLayer;
Construction, GroundFloorConst, GroundInsul, ThermalMassLayer;
Construction, IntMassSlab, ThermalMassLayer;
Construction, WinConst, SimpleWin;

{''.join(zones_idf)}

Output:Variable, *, Zone Mean Air Temperature, Hourly;
Output:Variable, *, Zone Air Relative Humidity, Hourly;
OutputControl:Files, Yes, No, No, No, No, No, No, No, No, No, No, No, No, No, No, No, No, No, No, No;
"""
        idf_path = tmp_dir / "model.idf"
        idf_path.write_text(idf, encoding="utf-8")
        proc = subprocess.run(
            [str(ENERGYPLUS_BIN), "-w", str(epw_path), "-d", str(tmp_dir), "-r", str(idf_path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        csv_path = tmp_dir / "eplusout.csv"
        if proc.returncode != 0 or not csv_path.exists():
            err_txt = (tmp_dir / "eplusout.err").read_text(errors="ignore")[-1200:] if (tmp_dir / "eplusout.err").exists() else proc.stderr
            raise RuntimeError(f"EnergyPlus failed: {err_txt}")

        # Parse eplusout.csv last 72 rows (the 72h blackout window)
        import csv as _csv
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = list(_csv.reader(f))
        header = [h.strip() for h in reader[0]]
        data_rows = reader[1:]
        blk_rows = data_rows[-72:]

        results: Dict[str, Dict] = {}
        for idx, rm in enumerate(rooms):
            zkey = f"Z_{idx}_{rm.room_id}".upper()
            t_col = next(i for i, h in enumerate(header) if zkey in h.upper() and "ZONE MEAN AIR TEMPERATURE" in h.upper())
            rh_col = next(i for i, h in enumerate(header) if zkey in h.upper() and "ZONE AIR RELATIVE HUMIDITY" in h.upper())
            t_72 = np.array([float(r[t_col]) for r in blk_rows])
            rh_72 = np.array([float(r[rh_col]) for r in blk_rows])
            m = compute_survivability_metrics(t_72, rh_72)
            m["room_id"] = rm.room_id
            m["is_top_floor"] = rm.is_top_floor
            m["has_cross_ventilation"] = rm.has_cross_ventilation
            m["t_in_72"] = np.round(t_72, 2).tolist()
            m["hi_72"] = np.round(heat_index_c(t_72, rh_72), 2).tolist()
            results[rm.room_id] = m
        return results


# ---------------------------------------------------------------------------
# Fast Annual 8760h Energy & Carbon Surrogate (Monthly Bills + Annual CO2)
# ---------------------------------------------------------------------------

MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def simulate_annual_energy_rc(
    rooms: List[RoomThermalSpec],
    params: ResilienceThermalParams,
    wd: WeatherData,
    grid_ef_kg_kwh: float = 0.40,
    heating_fuel: str = "gas",  # "gas" (0.181 kg/kWh_th) or "electric" (heat pump)
) -> Dict:
    """
    Fast vectorized 8,760-hour hourly quasi-steady + thermal-mass energy balance
    returning 12-month utility kWh bills, annual EUI, and annual operational CO2 (kg).
    """
    p = params.clip_physical()
    sol = _directional_solar_wm2(wd)

    a_fl = max(10.0, sum(r.floor_area_m2 for r in rooms))
    vol = max(25.0, sum(r.floor_area_m2 * r.height_m for r in rooms))
    a_roof = sum(r.floor_area_m2 for r in rooms if r.is_top_floor)
    a_ground = sum(r.floor_area_m2 for r in rooms if r.is_ground_floor)
    a_wall = sum(sum(r.ext_wall_by_dir.values()) for r in rooms)
    a_win_dir = {d: sum(r.win_by_dir.get(d, 0.0) for r in rooms) for d in ("N", "E", "S", "W")}
    a_win = sum(a_win_dir.values())

    h_tr = p.u_wall * a_wall + p.u_roof * a_roof + p.u_window * a_win + 0.35 * a_ground
    h_vent = 0.34 * vol * p.infiltration_ach
    h_tot = h_tr + h_vent

    q_sol = np.zeros(8760, dtype=float)
    for d in ("N", "E", "S", "W"):
        q_sol += a_win_dir[d] * sol[d] * p.shgc
    # Opaque roof solar absorption contribution
    q_sol += a_roof * p.u_roof * 0.04 * (1.0 - p.roof_albedo) * sol["Roof"]

    q_int = (p.lpd_w_m2 + 2.5) * a_fl
    # Smooth outdoor temperature with thermal mass time constant tau_h
    tau_h = float(np.clip((p.cm_kj_m2k * 1000.0 * a_fl) / (max(h_tot, 10.0) * 3600.0), 1.0, 18.0))
    win_k = max(1, int(round(tau_h)))
    kernel = np.exp(-np.arange(win_k) / max(tau_h / 2.0, 0.8))
    kernel /= kernel.sum()
    t_eff = np.convolve(np.pad(wd.t_db, (win_k - 1, 0), mode="edge"), kernel, mode="valid")

    # Hourly heating & cooling thermal loads (kW)
    q_heat_kw = np.maximum(0.0, h_tot * (p.heating_setpoint_c - t_eff) - 0.85 * q_sol - 0.90 * q_int) / 1000.0
    q_cool_kw = np.maximum(0.0, h_tot * (t_eff - p.cooling_setpoint_c) + 0.90 * q_sol + 0.95 * q_int) / 1000.0

    # Night-flush natural cooling credit in shoulder/summer when operable
    if p.nv_ach_max > 0.5:
        nv_cool_kw = np.where(
            (wd.t_db < p.cooling_setpoint_c - 1.5) & (q_cool_kw > 0.0),
            0.34 * vol * (0.5 * p.nv_ach_max) * np.maximum(0.0, p.cooling_setpoint_c - wd.t_db) / 1000.0,
            0.0,
        )
        q_cool_kw = np.maximum(0.0, q_cool_kw - nv_cool_kw)

    e_heat = q_heat_kw / p.heating_cop
    e_cool = q_cool_kw / p.cooling_cop
    e_base = np.full(8760, p.lpd_w_m2 * a_fl / 1000.0)
    e_tot = e_heat + e_cool + e_base

    monthly_tot = []
    idx = 0
    for md in MONTH_DAYS:
        hrs = md * 24
        monthly_tot.append(float(np.sum(e_tot[idx:idx + hrs])))
        idx += hrs

    ann_heat = float(np.sum(e_heat))
    ann_cool = float(np.sum(e_cool))
    ann_base = float(np.sum(e_base))
    ann_tot = ann_heat + ann_cool + ann_base

    # CO2 accounting: electric heat pump if heating_cop >= 2.0 or heating_fuel == "electric"
    is_hp = (p.heating_cop >= 2.0) or (heating_fuel == "electric")
    heat_ef = grid_ef_kg_kwh if is_hp else 0.181  # natural gas 0.181 kg CO2 / kWh_th
    co2_kg = ann_heat * heat_ef + (ann_cool + ann_base) * grid_ef_kg_kwh

    return {
        "monthly_total_kwh": monthly_tot,
        "annual_heating_kwh": round(ann_heat, 1),
        "annual_cooling_kwh": round(ann_cool, 1),
        "annual_base_kwh": round(ann_base, 1),
        "annual_total_kwh": round(ann_tot, 1),
        "eui_kwh_m2_yr": round(ann_tot / a_fl, 2),
        "annual_co2_kg": round(co2_kg, 1),
        "co2_intensity_kg_m2": round(co2_kg / a_fl, 2),
    }

