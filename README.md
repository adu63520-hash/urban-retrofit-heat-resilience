# Carbon-focused building retrofits can exacerbate urban heat risks during compound heatwaves and blackouts

Official code, simulation outputs, and publication figures for:

> **Carbon-focused building retrofits can exacerbate urban heat risks during compound heatwaves and blackouts**  
> Deli Liu, Xiaoping Zhou\*, and Yu Li  
> Beijing University of Civil Engineering and Architecture, Beijing 100044, China

---

## Overview

This repository provides a complete, reproducible pipeline spanning four linked analytical scales:

1. **External real-world field validation & physical tipping criterion**: Analysis of **15,384 real field observations** across **230 naturally ventilated free-running buildings in 50 global cities** from the ASHRAE Global Thermal Comfort Database II (v2.1.0), including field-provenance audits (`t_out` vs `t_out_isd`, `building_id_inf`), 1,000-resample building-cluster bootstrapping, typology stratification, and 50-city leave-one-city-out cross-validation.
2. **Room-level 3D BIM blackout physics & auditing benchmark**: Zero-metadata 3D room topology recovery (`IfcOpenShell` + `Shapely`) across **12 independent real IFC projects (822 recovered rooms)** plus naturally corrupted `Schependomlaan_Dirty`, multi-zone **EnergyPlus 26.2** ground-truth 72-hour blackout simulations across 5 U.S. climates (60 scenarios), equal-regularization ($\lambda = 0.08$) ablation including the non-VLM 48-hour sensor control (`Room-3D + 48 h, No-VLM`), cross-family local VLM scaling (`qwen2.5vl:7b`, `llama3.2-vision:11b`, `qwen2.5vl:32b`), and strictly nested leave-one-building-out (LOBO) conformal risk control.
3. **National U.S. urban housing stock & \$10B municipal policy optimization**: Vectorized implicit two-node transient physics across all **14,415 eligible U.S. urban households** in EIA RECS 2020 (100.44M weighted urban homes), official **60-replicate EIA jackknife** variance estimation, **500-draw national physical-parameter Monte Carlo**, state-level GIS choropleths, and **500-draw \$10B municipal budget Pareto & forest-plot analysis** (including `Room-3D + 48 h + CRC, No-VLM`).
4. **Global 25-megacity adaptation regimes**: Standardized residential prototypes across **25 global megacities on six continents** under current UHI amplification and a +2.0 °C warming stress test, identifying three physical–policy regimes and the Global North–South adaptation divide.

---

## Repository Structure

```text
.
├── src/
│   ├── heatwave_physics.py            # UHI diurnal amplifier, EnergyPlus 26.2 runner, implicit 2-node RC & annual CO2
│   ├── room_topology_extractor.py     # Zero-metadata 3D IFC room polygon & cross-ventilation topology recovery
│   └── vlm_resilience_auditor.py      # Closed-loop local Ollama VLM prior, fault-weight feedback, and MAP solver
├── scripts/
│   ├── run_ashrae_external_validation.py      # ASHRAE DB II field audit, building-cluster bootstrap, typology & LOCO CV
│   ├── run_tier1_resilience_benchmark.py      # 12 real IFCs x 5 U.S. cities EnergyPlus 26.2 blackout benchmark
│   ├── run_tier1_vlm_closed_loop.py           # 60-scenario VLM ablation, 7B/11B/32B scaling, and nested LOBO CRC
│   ├── run_novlm_baseline_and_tipping.py      # Non-VLM 48h control baseline & physical tipping criterion (AUROC)
│   ├── run_tier2_tier3_urban_policy.py        # 14,415 U.S. urban RECS 2020 stock & $10B municipal Pareto frontier
│   ├── run_recs_jackknife_and_mc500.py        # Official EIA 60-replicate jackknife CIs & 500-draw policy MC
│   ├── run_final_presubmission_checks.py      # 2-node vs EnergyPlus CV, 500-draw national physical MC, No-VLM policy
│   ├── run_macro_global_25cities.py           # 25 global megacities across 6 continents (Current UHI & +2.0 °C)
│   └── generate_nature_cities_figures.py      # Generates all 7 Times New Roman publication figures (PDF & 300 DPI PNG)
├── outputs/                           # Archived JSON outputs for every experiment and robustness check
├── figures/                           # Publication-ready Figure1–Figure7 (PDF & 300 DPI PNG)
├── data/                              # ASHRAE DB II v2.1.0, U.S. & world GeoJSON boundaries, U.S. EPW files
└── manuscript_springer_nature/        # Official Springer Nature LaTeX source (sn-article.tex) and compiled PDF
```

---

## Reproducing Results & Figures

```bash
# 1. ASHRAE DB II real-measurement external validation & field audit
PYTHONPATH=. python scripts/run_ashrae_external_validation.py

# 2. Independent 2-node vs EnergyPlus CV, 500-draw national physical MC, and No-VLM CRC/policy check
PYTHONPATH=. python scripts/run_final_presubmission_checks.py

# 3. Regenerate all 7 Times New Roman publication figures (figures/Figure1..Figure7.pdf/.png)
python scripts/generate_nature_cities_figures.py
```

### External Open Datasets
- **ASHRAE Global Thermal Comfort Database II (v2.1.0)**: Included under `data/ashrae_db2/` (UC Berkeley CBE; Földváry Ličina et al., *Building and Environment*, 2018).
- **U.S. EIA RECS 2020 Public Microdata (`recs2020_public_v7.csv`)**: Publicly available from the U.S. Energy Information Administration (place in `data/recs2020/`).
- **Open-source IFC building corpus (12 IFCs + `Schependomlaan.ifc`)**: Publicly available from buildingSMART / KIT / TU Eindhoven open BIM repositories (place in `data/ifc/`).
- **EPW Weather Files (5 U.S. + 25 Global Megacities)**: Publicly available from Climate.OneBuilding.org / EnergyPlus Weather Data (place global 25 EPWs in `data/epw_global/`).
