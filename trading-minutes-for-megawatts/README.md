# How Much Synchronization Can Smart Charging Erase? Physical Limits of Trading Minutes for Megawatts at Electric Truck Depots

Official open-science replication package, numerical optimization engines, cached physical demand tensors, verified verification suite (`T1`–`T8`), and publication-ready experimental outputs for the study *"How Much Synchronization Can Smart Charging Erase? Physical Limits of Trading Minutes for Megawatts at Electric Truck Depots"*.

---

## Overview

Concentrated depot charging of battery-electric heavy-duty trucks (HDTs) can double local medium-voltage (MV) transformer requirements when trucks return in synchronized freight waves. Built on five continuously audited fleets (`F1`–`F5`, `45` balanced core trucks, `96–119` operational days) from the open German `10 Hz` **DT-CARGO v2** telemetry benchmark (while transparently auditing and excluding sparse fleet `F6`), this repository implements:

1. **10 Hz Telemetry Continuity Audit & Exact Fractional Dwell Mapping (`s01`)**: Operational-day anchor detection (`Europe/Berlin`), `51`-point quadratic Savitzky–Golay longitudinal vehicle dynamics integration, and exact fractional slot overlap `α_{i,t}` keeping minute-scale dwell overheads (`δ_prep = 0–40 min`) continuously resolved on a `15 min` grid (`max conservation error < 10⁻⁶ kWh`).
2. **Periodic Steady-State Hybrid Projection & Dual-Layer Counterfactuals (`s02`)**: Closed-form `O(2T)` single-truck periodic feasibility test (**Lemma 1**) with minimal en-route top-up projection, paired with `R = 30` uniform without-replacement block permutations (**Desync-Strat** within `Season × Weekday/Weekend`, and **Desync-Indep** full-panel) that preserve single-truck marginals (`W₁ ≡ 0`) and slot-wise mean loads (`< 3.6 × 10⁻¹⁴ kWh`, **Proposition 1**).
3. **Three-Tier Periodic Scheduling Kernel & Accelerated Exact MILP (`s03`, `s04`)**: Unmanaged FIFO (`UC`), zero-foresight dual-urgency online (`OC-EDF`), industrial Equal-Share dynamic load balancing (`Equal-Share DLB`), and exact coordinated smart charging (`SC` via HiGHS MILP, `96.22%` MILP bypass across `616,954` exact solves, `14.37 ms` mean runtime), yielding weighted-quantile Pareto frontiers `(G_ε, N)` (**Proposition 2**).
4. **Tightened Periodic CWEPT Analytical Lower Bound & Grid Translation (`s05`, `s07`)**: Anchor-invariant power-wall and port-wall bounds (**Proposition 3**, `96.9%–100.0%` top-decile tightness, `0` violations across all real scenarios), sub-fleet coincidence-factor decay, IEC MV transformer tier sizing, `±30–60 min` active dispatch staggering, equivalent stationary BESS sizing, and local-clock multi-depot MV feeder aggregation.

---

## Repository Structure

```text
trading-minutes-for-megawatts/
├── configs/
│   └── baseline.yaml              # Calibrated physical, battery, tariff & solver config
├── data_raw/
│   └── README.md                  # Instructions for raw 10 Hz DT-CARGO v2 dataset (Zenodo DOI)
├── data_processed/                # Pre-audited tensors & cached scenario thresholds (19.3 MB)
│   ├── arrival_events.parquet
│   ├── common_panel_days.parquet
│   ├── op_day_blocks.parquet
│   ├── s01_audit_meta.json
│   ├── s02_plot_cache.npz
│   ├── s02_sync_diagnostics.json
│   ├── s02_tensors_and_perms.npz
│   ├── s05_rep_day_traces.npz
│   └── scen_thresholds.parquet
├── outputs/
│   ├── figures/                   # Final 300 DPI PNG + vector PDF figures (Fig1–Fig8, FigA1)
│   └── tables/                    # Final V13 markdown tables, enhanced report & 22 CSV summaries
├── src/
│   ├── __init__.py
│   ├── paths.py                   # Portable root/env-var path resolver
│   ├── s01_audit_and_physics.py   # Telemetry audit, operational-day anchoring & 10 Hz physics
│   ├── s02_counterfactual_sync.py # Lemma 1, hybrid projection & Proposition 1 permutations
│   ├── s03_charging_engines.py    # Two-cycle UC/OC/DLB + CWEPT/LP-EDF/HiGHS-MILP SC solver
│   ├── s04_frontier_and_decomp.py # Multi-regime (G, N) Pareto frontiers & synchronization decomposition
│   ├── s05_cwept_grid_stats.py    # Coincidence factors, CWEPT attribution & week-block bootstraps
│   ├── s06_generate_figures_and_tables.py
│   └── s07_enhanced_experiments.py# Dwell sweep, staggering, B_cap reflow, P_port spectrum, LDC, BESS & feeders
├── tests/
│   └── test_physics_and_math.py   # Mandatory verification suite (T1–T8)
├── run_all.py                     # Deterministic end-to-end driver
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

---

## Quickstart & Verification

### 1. Environment Setup

Tested on **Python 3.11.7** (uses `scipy.optimize.milp` with the built-in HiGHS backend):

```bash
pip install -r requirements.txt
```

### 2. Run Automated Physics & Mathematical Verification (`T1`–`T8`)

Runs all automated integrity, conservation, Lemma 1 agreement, Proposition 1 marginal match, CWEPT zero-violation, and frontier monotonicity checks directly against the cached tensors:

```bash
pytest tests/test_physics_and_math.py -v
```

### 3. Reproduce Optimization & Outputs

```bash
# Fast end-to-end run reusing cached 10 Hz physics tensors in data_processed/
python run_all.py

# Include Stage s07 (dwell transitions, active staggering, BESS, LDC & multi-depot feeders)
python run_all.py --with-enhanced

# Full rebuild from raw 35 GB DT-CARGO v2 CSV telemetry (set DT_CARGO_RAW_DIR first)
export DT_CARGO_RAW_DIR=/path/to/dt_cargo_v2
python run_all.py --force-s01
```

---

## Key Empirical & Methodological Findings (`95%` Operational Reliability)

| Fleet | Operational Archetype | Trucks / Days | `150 kW` UC (`Sync / Indep`, kW) | `150 kW` SC (`Sync / Indep`, kW) | `50 kW` SC (`Sync / Indep`, kW) | Online `OC` Capture (`150 kW`) | Top-10% CWEPT Tightness (`150 / 50 kW`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **F1** | High-intensity regional multi-shift | `15 / 119 d` | `719 / 627` (`+14.6%`) | `356 / 300` (**`+18.7%`**) | `150 / 134` (**`+11.6%`**) | `75%` | `99.8% / 97.3%` |
| **F2** | Early-shift single-base regional | `5 / 110 d` | `600 / 473` (`+26.9%`) | `150 / 150` (`0.0%`) | `131 / 124` (`+6.0%`) | `93%` | `97.0% / 97.8%` |
| **F3** | Daytime urban/regional multi-yard | `9 / 119 d` | `700 / 602` (`+16.3%`) | `150 / 150` (`0.0%`) | `130 / 121` (`+7.7%`) | `95%` | `100.0% / 98.8%` |
| **F4** | High-demand regional–long-haul | `11 / 96 d` | `553 / 463` (`+19.5%`) | `300 / 300` (`0.0%`) | `200 / 190` (`+5.5%`) | `56%` | `98.4% / 98.3%` |
| **F5** | Night-driving, daytime-charging | `5 / 119 d` | `600 / 519` (`+15.7%`) | `300 / 300` (`0.0%`) | `150 / 150` (`0.0%`) | `82%` | `100.0% / 96.9%` |

- **Minutes for Megawatts (`F1` at `150 kW`)**: Increasing turnaround dwell overhead `δ_prep` from `20 → 30 min` pushes `G_95^SC` by `+59.6 kW` (`356.1 → 415.7 kW`), breaching the `400 kVA` (`380 kW`) IEC limit into `630 kVA`. Applying `±30–60 min` energy-balanced active staggering eliminates `90.5%–98.7%` of the residual wave peak without hardware.
- **Stationary BESS & MV Feeder Aggregation**: Smart charging displaces `85%–90%` of on-site peak-shaving BESS requirements in `F1` (`290.0 kW / 493.8 kWh` under `UC`). Co-connecting comparable overnight fleets with daytime-charging fleet `F5` delivers `20.6%–24.9%` peak diversity gains; aggregating all five depots cuts hub capacity by `35.0%` (`1,256.1 → 816.6 kW`, fitting a single `1,000 kVA` transformer instead of `2,000 kVA` and lifting the `95%` load factor from `0.23` to `0.35`).

---

## Automated Verification Suite (`tests/test_physics_and_math.py`)

- **`T1`**: Continuous-to-discrete slot energy conservation (`< 10⁻⁶ kWh` across all `151,598` trips).
- **`T2`**: Zero free charging when `α_{i,t} = 0` (`UC`, `OC`, and `SC` all return infeasible).
- **`T3`**: Exact `O(2T)` agreement between **Lemma 1** and full periodic LP feasibility (`120/120` random trials + en-route projection check).
- **`T4`**: **Proposition 1** conservation (`W₁ < 10⁻⁹` and slot-wise mean errors `< 10⁻⁹`) on both `Desync-Strat` and `Desync-Indep`.
- **`T5` & `T7`**: Strict policy ordering (`G_LB ≤ g_SC(M) ≤ g_SC(N) ≤ g_OC(N)`) and zero CWEPT violations across all `616,954` real periodic SC evaluations.
- **`T6`**: Exact weak Pareto frontier monotonicity `G_ε^SC(N+1) ≤ G_ε^SC(N)` under uniform `R = 30` replications across all fleets, power regimes, and counterfactual layers.
- **`T8`**: Byte-identical deterministic permutation reproducibility under fixed seed `20261211`.

---

## Data Source & License

- **Dataset**: Balke G., Adenaw L., Paper A. *Dataset of Trucks' Anonymized Recorded Driving and Operation (DT-CARGO)*, Zenodo (2025). DOI: [`10.5281/zenodo.16411298`](https://doi.org/10.5281/zenodo.16411298).
- **Code & Outputs License**: Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
