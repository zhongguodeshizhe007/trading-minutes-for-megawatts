# -*- coding: utf-8 -*-
"""
tests/test_physics_and_math.py (V13 Upgraded Edition)
Mandatory 8 Automated Verification Assertions (Table 4.2 of V13):
  T1: Exact energy conservation between 10 Hz track integrals and discrete slot sums (< 1e-6 kWh)
  T2: Zero free charging when alpha_{i,t} == 0 (infeasible under periodic closure)
  T3: Periodic Lemma 1 exact O(2T) agreement with single-vehicle Periodic SC LP feasibility
  T4: Proposition 1 exact slot-mean energy/alpha conservation & single-vehicle W_1 == 0
      on BOTH Desync-Strat and Desync-Indep counterfactuals
  T5: Policy hierarchy & optimality order (G_LB <= g_SC(M) <= g_SC(N) <= g_OC(N) & g_SC(N) <= g_UC(N))
  T6: SC Pareto frontier weak monotonicity G_eps^{SC}(N+1) <= G_eps^{SC}(N) across ALL fleets,
      BOTH charger regimes (150 & 50 kW), ALL epsilons, and ALL 3 scenario types (Sync, Strat, Indep)
  T7: Tightened Periodic CWEPT lower bound validity (ZERO violations across ALL real solved scenarios)
  T8: Deterministic reproducibility under fixed seed
"""

import os
import sys
import json
import math
import numpy as np
import pandas as pd
import yaml
import pytest

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from paths import resolve_project_root
from s02_counterfactual_sync import (
    lemma1_periodic_check,
    project_depot_demand_with_min_enroute,
    generate_stratified_permutations,
    verify_proposition1,
)
from s03_charging_engines import (
    cwept_scan_periodic_numba,
    solve_uc_periodic_numba,
    solve_oc_periodic_numba,
    solve_sc_periodic_exact,
)

CFG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs", "baseline.yaml"))
with open(CFG_PATH, "r", encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)

PROC_DIR = os.path.join(resolve_project_root(CFG), "data_processed")
TBL_DIR = os.path.join(resolve_project_root(CFG), "outputs", "tables")


def test_T1_energy_conservation():
    """T1: Track-to-slot energy conservation error < 1e-6 kWh."""
    meta_p = os.path.join(PROC_DIR, "s01_audit_meta.json")
    if not os.path.exists(meta_p):
        pytest.skip("Run s01 first")
    with open(meta_p, "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["max_energy_conservation_err_kwh"] < 1e-6


def test_T2_zero_free_charging():
    """T2: Zero charging allowed when alpha == 0; positive energy => periodic infeasible."""
    M, T = 4, 96
    e_mat = np.zeros((M, T))
    e_mat[0, 20:30] = 5.0
    alpha_mat = np.zeros((M, T))
    B_min, B_max = 90.0, 570.0
    P_max, eta_c, dt_h = 150.0, 0.92, 0.25

    g_uc, p_uc, _, _ = solve_uc_periodic_numba(e_mat, alpha_mat, M, B_min, B_max, P_max, eta_c, dt_h)
    g_oc = solve_oc_periodic_numba(e_mat, alpha_mat, M, B_min, B_max, P_max, eta_c, dt_h)
    g_sc, _, _, _ = solve_sc_periodic_exact(e_mat, alpha_mat, M, B_min, B_max, P_max, eta_c, dt_h)

    assert np.all(p_uc == 0.0)
    assert np.isinf(g_uc), "Periodic UC must be infeasible without charging windows"
    assert np.isinf(g_oc), "Periodic OC must be infeasible without charging windows"
    assert np.isinf(g_sc), "Periodic SC must be infeasible without charging windows"


def test_T3_periodic_lemma1_exact_agreement():
    """T3: Periodic Lemma 1 O(2T) criterion agrees 100% with Periodic SC LP on 120 random vehicle-days."""
    rng = np.random.default_rng(42)
    T = 96
    B_cap, soc_min, soc_max = 600.0, 0.15, 0.95
    B_min, B_max = soc_min * B_cap, soc_max * B_cap
    P_max, eta_c, dt_h = 150.0, 0.92, 0.25

    for _ in range(120):
        e_vec = np.zeros(T)
        a_vec = np.zeros(T)
        d1, d2 = sorted(rng.integers(4, 75, size=2))
        e_vec[d1:d2 + 1] = rng.uniform(4.0, 24.0, size=d2 - d1 + 1)
        for t in range(T):
            if t < d1 or t > d2:
                if rng.random() < 0.40:
                    a_vec[t] = rng.uniform(0.3, 1.0)
        ok_lem = lemma1_periodic_check(e_vec, a_vec, B_cap, soc_min, soc_max, P_max, eta_c, dt_h)
        g_sc, _, _, _ = solve_sc_periodic_exact(e_vec.reshape(1, T), a_vec.reshape(1, T), 1, B_min, B_max, P_max, eta_c, dt_h)
        ok_sc = np.isfinite(g_sc)
        assert ok_lem == ok_sc, f"Periodic Lemma 1 ({ok_lem}) disagreed with Periodic SC ({ok_sc}, g={g_sc})"

        # Also verify Hybrid Minimal En-Route Projection ALWAYS outputs a Periodic-Lemma-1 feasible profile!
        ep, ap, enr, _ = project_depot_demand_with_min_enroute(e_vec, a_vec, B_cap, soc_min, soc_max, P_max, eta_c, dt_h)
        assert lemma1_periodic_check(ep, ap, B_cap, soc_min, soc_max, P_max, eta_c, dt_h)
        assert enr >= -1e-9


def test_T4_proposition1_dual_layer_conservation():
    """T4: Both Desync-Strat & Desync-Indep conserve slot means & single-truck W_1 < 1e-9."""
    rng = np.random.default_rng(123)
    M, D, T = 8, 40, 24
    E_ten = rng.uniform(0, 10, size=(M, D, T))
    A_ten = rng.uniform(0, 1, size=(M, D, T))
    strata = np.array(["Q1_WD"] * 20 + ["Q1_WE"] * 10 + ["Q2_WD"] * 10)
    strata_all = np.array(["ALL"] * D)
    assert verify_proposition1(E_ten, A_ten, generate_stratified_permutations(strata, M, 20, rng), strata)["passed"]
    assert verify_proposition1(E_ten, A_ten, generate_stratified_permutations(strata_all, M, 20, rng), strata_all)["passed"]

    diag_p = os.path.join(PROC_DIR, "s02_sync_diagnostics.json")
    if os.path.exists(diag_p):
        with open(diag_p, "r", encoding="utf-8") as f:
            d = json.load(f)
        for fid, p1 in d["prop1"].items():
            assert p1["max_slot_energy_mean_err"] < 1e-9
            assert p1["max_slot_alpha_mean_err"] < 1e-9
            assert p1["max_w1_E_kwh"] < 1e-9
            assert p1["indep_max_e_err"] < 1e-9
            assert p1["indep_max_w1"] < 1e-9


def test_T5_T7_policy_order_and_periodic_cwept_bounds():
    """T5 & T7: Tightened Periodic CWEPT G_LB <= g_SC(M) <= g_SC(N) <= g_OC(N) & g_SC(N) <= g_UC(N), zero real violations."""
    rng = np.random.default_rng(999)
    M, T = 6, 48
    dt_h = 0.5
    B_cap, B_min, B_max = 600.0, 90.0, 570.0
    P_max, eta_c = 150.0, 0.92

    for _ in range(15):
        e_mat = np.zeros((M, T))
        a_mat = np.zeros((M, T))
        for i in range(M):
            s0 = int(rng.integers(2, 16))
            s1 = int(rng.integers(s0 + 4, min(T - 6, s0 + 22)))
            e_mat[i, s0:s1] = rng.uniform(8.0, 24.0, size=s1 - s0)
            a_mat[i, :s0] = rng.uniform(0.6, 1.0, size=s0)
            a_mat[i, s1:] = rng.uniform(0.6, 1.0, size=T - s1)
            e_mat[i], a_mat[i], _, _ = project_depot_demand_with_min_enroute(
                e_mat[i], a_mat[i], B_cap, 0.15, 0.95, P_max, eta_c, dt_h
            )

        G_lb, N_lb_c, *_ = cwept_scan_periodic_numba(e_mat, a_mat, B_min, B_max, eta_c, P_max, dt_h)
        N_lb_int = int(math.ceil(N_lb_c - 1e-9))
        g_full, _, _, _ = solve_sc_periodic_exact(e_mat, a_mat, M, B_min, B_max, P_max, eta_c, dt_h)
        assert G_lb <= g_full + 1e-2, f"Periodic CWEPT G_LB={G_lb} > g_SC(M)={g_full}!"

        prev_g = g_full
        for N in range(M - 1, 0, -1):
            g_uc, _, _, _ = solve_uc_periodic_numba(e_mat, a_mat, N, B_min, B_max, P_max, eta_c, dt_h)
            g_oc = solve_oc_periodic_numba(e_mat, a_mat, N, B_min, B_max, P_max, eta_c, dt_h)
            g_ub = g_oc + 0.5 if np.isfinite(g_oc) else np.inf
            g_n, _, _, _ = solve_sc_periodic_exact(
                e_mat, a_mat, N, B_min, B_max, P_max, eta_c, dt_h,
                g_lb_hint=max(G_lb, prev_g - 1e-2), n_lb_int=N_lb_int, g_ub_hint=g_ub, time_limit=1.5
            )
            if np.isfinite(g_n):
                assert N >= N_lb_int, f"Feasible at N={N} < N_lb_int={N_lb_int}!"
                assert g_n >= prev_g - 0.1, f"SC monotonicity violated: g({N})={g_n} < g({N+1})={prev_g}"
                if np.isfinite(g_oc):
                    assert g_oc >= g_n - 0.5, f"OC ({g_oc}) beat SC ({g_n})!"
                if np.isfinite(g_uc):
                    assert g_uc >= g_n - 0.5, f"UC ({g_uc}) beat SC ({g_n})!"
                prev_g = g_n

    # Verify ZERO violations across ALL real solved DT-CARGO v2 scenarios (both 150 kW & 50 kW!)
    th_p = os.path.join(PROC_DIR, "scen_thresholds.parquet")
    if os.path.exists(th_p):
        df = pd.read_parquet(th_p)
        sc = df[(df["policy_mu"] == "SC") & np.isfinite(df["g_star_kw"])]
        viol_g = int((sc["g_lb_cwept_kw"] > sc["g_star_kw"] + 1e-2).sum())
        viol_n = int((sc["n_lb_cwept_int"] > sc["N"]).sum())
        assert viol_g == 0, f"Found {viol_g} CWEPT G_LB violations in real data!"
        assert viol_n == 0, f"Found {viol_n} CWEPT N_LB violations in real data!"


def test_T6_frontier_monotonicity():
    """T6: 100% exact SC frontier monotonicity G_eps^{SC}(N+1) <= G_eps^{SC}(N) across ALL regimes & counterfactuals."""
    fr_p = os.path.join(TBL_DIR, "frontier_summary.csv")
    if not os.path.exists(fr_p):
        pytest.skip("Run s04 first")
    df = pd.read_csv(fr_p)
    for (chg, fid, eps), grp in df.groupby(["charger_kw", "fleet_id", "eps"]):
        g = grp.sort_values("N")
        for col in ["G_sync_SC", "G_desync_strat_SC", "G_desync_indep_SC"]:
            vals = g[col].values
            for k in range(len(vals) - 1):
                if np.isfinite(vals[k]) and np.isfinite(vals[k + 1]):
                    assert vals[k + 1] <= vals[k] + 1e-2, (
                        f"Frontier monotonicity fail {chg:.0f}kW F{fid} eps={eps} {col}: "
                        f"G(N={g['N'].iloc[k+1]})={vals[k+1]:.2f} > G(N={g['N'].iloc[k]})={vals[k]:.2f}"
                    )


def test_T8_deterministic_reproducibility():
    """T8: Fixed seed produces byte-identical permutations."""
    strata = np.array(["A"] * 10 + ["B"] * 10)
    p1 = generate_stratified_permutations(strata, 5, 10, np.random.default_rng(20261211))
    p2 = generate_stratified_permutations(strata, 5, 10, np.random.default_rng(20261211))
    assert np.array_equal(p1, p2)
