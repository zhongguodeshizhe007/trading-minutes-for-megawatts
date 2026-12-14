# -*- coding: utf-8 -*-
"""
s07_enhanced_experiments.py (Stage 1 P0-P2 Enhancement Suite)
Computes additional mechanism, energy-system translation, feeder aggregation,
and solver/supplementary audits directly on cached DT-CARGO v2 V13 data
without altering any existing s01-s06 scripts or ALL_TABLES_V13 outputs.
"""

import os
import sys
import json
import math
import time
import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from scipy.optimize import linprog
from joblib import Parallel, delayed
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from s02_counterfactual_sync import (
    project_depot_demand_with_min_enroute,
    build_fleet_tensors_periodic,
)
from s03_charging_engines import (
    cwept_scan_periodic_numba,
    solve_uc_periodic_numba,
    solve_oc_periodic_numba,
    solve_sc_periodic_exact,
)
from s04_frontier_and_decomp import weighted_quantile

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Microsoft YaHei"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.labelsize": 9.2,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.6,
    "figure.titlesize": 11.2,
    "figure.titleweight": "bold",
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COL_SYNC_UC = "#C0392B"
COL_SYNC_OC = "#7D3C98"
COL_SYNC_SC = "#1B4F72"
COL_DES_ST_SC = "#2E86C1"
COL_DES_IN_SC = "#7FB3D5"
COL_CWEPT = "#117A65"
COL_AMBER = "#D97706"
COL_GRAY = "#64748B"


def iec_transformer_kva(g_kw, pf=0.95):
    tiers = [400, 630, 1000, 1600, 2500, 3150]
    req = float(g_kw) / pf
    for s in tiers:
        if req <= s + 1e-6:
            return float(s)
    return float(tiers[-1])


def reconstruct_alpha_for_delta(ae_df, fid, vids, common_days, dp_min, dt_sec=900.0, T=96):
    """Exact fractional slot overlap reconstruction from arrival_events.parquet for arbitrary delta_prep (min)."""
    sub_ae = ae_df[(ae_df["fleet_id"] == fid) & (ae_df["vehicle_id"].isin(vids))]
    day_set = set(int(d) for d in common_days)
    vmap = {int(v): i for i, v in enumerate(vids)}
    dmap = {int(d): j for j, d in enumerate(common_days)}
    A = np.zeros((len(vids), len(common_days), T), dtype=np.float64)
    half_sec = 0.5 * dp_min * 60.0
    dp_sec = dp_min * 60.0
    for r in sub_ae.itertuples(index=False):
        gap_sec = float(r.dwell_h) * 3600.0
        if gap_sec <= dp_sec:
            continue
        t_a = float(r.op_day) * 86400.0 + float(r.arr_sec) + half_sec
        t_b = float(r.op_day) * 86400.0 + float(r.arr_sec) + gap_sec - half_sec
        if t_b <= t_a:
            continue
        i = vmap[int(r.vehicle_id)]
        s0 = int(np.floor(t_a / dt_sec))
        s1 = int(np.floor((t_b - 1e-9) / dt_sec))
        for s_abs in range(s0, s1 + 1):
            d_ord = s_abs // T
            if d_ord not in day_set:
                continue
            j = dmap[d_ord]
            sl = s_abs - d_ord * T
            s_lo = s_abs * dt_sec
            ov = min(t_b, s_lo + dt_sec) - max(t_a, s_lo)
            if ov > 0:
                A[i, j, sl] = min(1.0, A[i, j, sl] + ov / dt_sec)
    return A


def extract_e_raw_tensor(blocks_df, fid, vids, common_days, T=96):
    sub_b = blocks_df[
        (blocks_df["fleet_id"] == fid)
        & (blocks_df["vehicle_id"].isin(vids))
        & (blocks_df["op_day"].isin(common_days))
    ]
    vmap = {int(v): i for i, v in enumerate(vids)}
    dmap = {int(d): j for j, d in enumerate(common_days)}
    E_raw = np.zeros((len(vids), len(common_days), T), dtype=np.float64)
    for r in sub_b.itertuples(index=False):
        E_raw[vmap[int(r.vehicle_id)], dmap[int(r.op_day)], :] = np.asarray(r.e_vec, dtype=np.float64)
    return E_raw


def project_from_raw_tensors(E_raw, A_raw, B_cap=600.0, soc_min=0.15, soc_max=0.95, P_max=150.0, eta_c=0.92, dt_h=0.25):
    M, D, T = E_raw.shape
    E_p = np.zeros_like(E_raw)
    A_p = np.zeros_like(A_raw)
    Pure = np.zeros((M, D), dtype=bool)
    raw_tot = float(np.sum(E_raw))
    enr_tot = 0.0
    for i in range(M):
        for j in range(D):
            ep, ap, enr, isp = project_depot_demand_with_min_enroute(
                E_raw[i, j], A_raw[i, j],
                B_cap=B_cap, soc_min=soc_min, soc_max=soc_max,
                P_max=P_max, eta_c=eta_c, dt_h=dt_h
            )
            E_p[i, j] = ep
            A_p[i, j] = ap
            Pure[i, j] = isp
            enr_tot += enr
    share = (raw_tot - enr_tot) / max(1e-6, raw_tot)
    return E_p, A_p, share, float(np.mean(Pure))


def solve_day_sc_uc_fullN(e_mat, a_mat, B_min, B_max, P_max, eta_c, dt_h, return_trace=False):
    M = e_mat.shape[0]
    G_lb, _, _, _ = cwept_scan_periodic_numba(e_mat, a_mat, B_min, B_max, eta_c, P_max, dt_h)
    g_uc, p_uc, _, _ = solve_uc_periodic_numba(e_mat, a_mat, M, B_min, B_max, P_max, eta_c, dt_h)
    g_sc, _, _, trace_sc = solve_sc_periodic_exact(
        e_mat, a_mat, M, B_min, B_max, P_max, eta_c, dt_h,
        g_lb_hint=G_lb, g_ub_hint=(g_uc + 0.5 if np.isfinite(g_uc) else np.inf),
        return_trace=return_trace
    )
    if np.isfinite(g_uc) and np.isfinite(g_sc) and g_sc > g_uc:
        g_sc = float(g_uc)
    if return_trace:
        p_sc_tot = np.sum(trace_sc["p_mat"], axis=0) if trace_sc is not None else np.zeros(e_mat.shape[1])
        # solve_uc_periodic_numba always fills Cycle-2 p_mat even on the 1-2 periodic-closure edge days
        p_uc_tot = np.sum(p_uc, axis=0)
        return float(g_sc), float(g_uc), p_sc_tot, p_uc_tot
    return float(g_sc), float(g_uc)


def solve_panel_sc_uc(E_ten, A_ten, B_min, B_max, P_max, eta_c, dt_h, n_jobs=-1, return_traces=False):
    D = E_ten.shape[1]
    res = Parallel(n_jobs=n_jobs)(
        delayed(solve_day_sc_uc_fullN)(
            E_ten[:, d, :], A_ten[:, d, :], B_min, B_max, P_max, eta_c, dt_h, return_traces
        )
        for d in range(D)
    )
    g_sc = np.array([r[0] for r in res], dtype=np.float64)
    g_uc = np.array([r[1] for r in res], dtype=np.float64)
    if return_traces:
        P_sc = np.vstack([r[2] for r in res])
        P_uc = np.vstack([r[3] for r in res])
        return g_sc, g_uc, P_sc, P_uc
    return g_sc, g_uc


def solve_perm_sc_fullN(E_ten, A_ten, perm_idx, r_use, B_min, B_max, P_max, eta_c, dt_h, n_jobs=-1):
    M, D, T = E_ten.shape
    def run_rep(r):
        out = np.empty(D, dtype=np.float64)
        for d in range(D):
            e_m = np.empty((M, T), dtype=np.float64)
            a_m = np.empty((M, T), dtype=np.float64)
            for i in range(M):
                sd = perm_idx[r, i, d]
                e_m[i] = E_ten[i, sd]
                a_m[i] = A_ten[i, sd]
            G_lb, _, _, _ = cwept_scan_periodic_numba(e_m, a_m, B_min, B_max, eta_c, P_max, dt_h)
            g_sc, _, _, _ = solve_sc_periodic_exact(e_m, a_m, M, B_min, B_max, P_max, eta_c, dt_h, g_lb_hint=G_lb)
            out[d] = g_sc
        return out
    reps = Parallel(n_jobs=n_jobs)(delayed(run_rep)(r) for r in range(r_use))
    return np.concatenate(reps)


def q_uniform(vals, q):
    return weighted_quantile(vals, np.ones(len(vals), dtype=np.float64), q)


# =============================================================================
# Module P0-1A: Fine-grained delta_prep sweep
# =============================================================================
def run_p0_1a(ae_df, raw_E_map, meta, common_days_map, cfg, out_tab_dir):
    print("\n[P0-1A] Running fine-grained delta_prep sweep...")
    dp_list = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]
    cases = [(1, 150.0), (1, 50.0), (2, 50.0), (3, 50.0), (4, 150.0)]
    B_cap = cfg["battery_and_charger"]["B_cap_kwh"]
    smin = cfg["battery_and_charger"]["soc_min"]
    smax = cfg["battery_and_charger"]["soc_max"]
    eta_c = cfg["battery_and_charger"]["eta_c"]
    dt_h = cfg["time"]["dt_hours"]
    B_min, B_max = smin * B_cap, smax * B_cap

    # Cache A_raw by (fid, dp)
    rows = []
    for fid, P_max in cases:
        vids = meta["panel_summary"][str(fid)]["balanced_vehicles"]
        days = common_days_map[fid]
        E_raw = raw_E_map[fid]
        base_g95 = None
        g95_map = {}
        for dp in dp_list:
            A_raw = reconstruct_alpha_for_delta(ae_df, fid, vids, days, dp)
            E_p, A_p, share, pure_rate = project_from_raw_tensors(
                E_raw, A_raw, B_cap=B_cap, soc_min=smin, soc_max=smax, P_max=P_max, eta_c=eta_c, dt_h=dt_h
            )
            g_sc, g_uc = solve_panel_sc_uc(E_p, A_p, B_min, B_max, P_max, eta_c, dt_h)
            g95_sc = q_uniform(g_sc, 0.95)
            g90_sc = q_uniform(g_sc, 0.90)
            g95_uc = q_uniform(g_uc, 0.95)
            p_avg = float(np.sum(E_p) / (E_p.shape[1] * 24.0 * eta_c))
            g95_map[dp] = g95_sc
            rows.append({
                "fleet_id": fid,
                "charger_kw": P_max,
                "M_f": len(vids),
                "delta_prep_min": dp,
                "depot_energy_share": share,
                "pure_depot_day_rate": pure_rate,
                "P_depot_avg_kw": p_avg,
                "G95_sync_SC_kw": g95_sc,
                "G90_sync_SC_kw": g90_sc,
                "G95_sync_UC_kw": g95_uc,
                "S_tr_SC_kva": iec_transformer_kva(g95_sc),
                "S_tr_UC_kva": iec_transformer_kva(g95_uc),
            })
        base_g95 = g95_map[20.0]
        for r in rows[-len(dp_list):]:
            r["deltaG95_vs_20min_kw"] = r["G95_sync_SC_kw"] - base_g95
            r["pct_vs_20min"] = 100.0 * (r["G95_sync_SC_kw"] - base_g95) / max(1e-6, base_g95)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_tab_dir, "p0_1a_delta_prep_sweep.csv"), index=False)
    print(df[df["fleet_id"] == 1][["charger_kw", "delta_prep_min", "depot_energy_share", "G95_sync_SC_kw", "deltaG95_vs_20min_kw", "S_tr_SC_kva"]].to_string(index=False))
    return df


# =============================================================================
# Module P0-1B: Positive Active Dispatch Staggering (Wave De-bunching)
# =============================================================================
def build_shift_vector(M, k_slots, mode, mean_e_per_veh):
    if k_slots == 0:
        return np.zeros(M, dtype=int)
    grid = np.round(np.linspace(-k_slots, k_slots, M)).astype(int)
    # Force exact zero sum / median ~ 0
    if mode == "sequential":
        return grid
    elif mode == "energy_balanced":
        # Interleave heavy-energy vehicles evenly across shifts [-k..+k]
        veh_order = np.argsort(-mean_e_per_veh)  # descending mean energy
        # Order shift targets from center-alternating extremes: 0, +k, -k, ... or round-robin sorted by magnitude
        # Round-robin modulo across distinct buckets of [-k..+k]:
        # Actually, sort shifts symmetrically: alternate extreme pairs (+k, -k, ...) across heavy trucks!
        shifts_ordered = []
        lo, hi = 0, M - 1
        while lo <= hi:
            if hi != lo:
                shifts_ordered.append(grid[hi])
                shifts_ordered.append(grid[lo])
            else:
                shifts_ordered.append(grid[lo])
            lo += 1
            hi -= 1
        out = np.zeros(M, dtype=int)
        for rank, vid_idx in enumerate(veh_order):
            out[vid_idx] = shifts_ordered[rank]
        return out
    raise ValueError(mode)


def run_p0_1b(npz, cfg, out_tab_dir, f1_indep_g95=300.0):
    print("\n[P0-1B] Running positive active dispatch staggering (wave de-bunching)...")
    B_cap = cfg["battery_and_charger"]["B_cap_kwh"]
    B_min = cfg["battery_and_charger"]["soc_min"] * B_cap
    B_max = cfg["battery_and_charger"]["soc_max"] * B_cap
    eta_c = cfg["battery_and_charger"]["eta_c"]
    dt_h = cfg["time"]["dt_hours"]

    configs = [
        (1, 150.0, 300.0),
        (1, 50.0, 134.431890),
        (3, 50.0, 120.966810),
        (4, 150.0, 300.0),
    ]
    k_list = [0, 1, 2, 3, 4, 5, 6]  # 0 to 90 min half-bandwidth (total spread 2*15*k min)
    rows = []
    for fid, P_max, indep_ref in configs:
        suffix = "150" if P_max == 150.0 else "50"
        E_ten = npz[f"E{suffix}_f{fid}"]
        A_ten = npz[f"A{suffix}_f{fid}"]
        M = E_ten.shape[0]
        mean_e = np.mean(np.sum(E_ten, axis=2), axis=1)

        base_sc = None
        for mode in ["sequential", "energy_balanced"]:
            for k in k_list:
                shifts = build_shift_vector(M, k, mode, mean_e)
                E_st = np.empty_like(E_ten)
                A_st = np.empty_like(A_ten)
                for i in range(M):
                    if shifts[i] == 0:
                        E_st[i] = E_ten[i]
                        A_st[i] = A_ten[i]
                    else:
                        E_st[i] = np.roll(E_ten[i], shift=int(shifts[i]), axis=-1)
                        A_st[i] = np.roll(A_ten[i], shift=int(shifts[i]), axis=-1)
                g_sc, g_uc = solve_panel_sc_uc(E_st, A_st, B_min, B_max, P_max, eta_c, dt_h)
                g95_sc = q_uniform(g_sc, 0.95)
                g90_sc = q_uniform(g_sc, 0.90)
                g95_uc = q_uniform(g_uc, 0.95)
                if k == 0 and mode == "sequential":
                    base_sc = g95_sc
                resid_gap = max(0.0, base_sc - indep_ref)
                elim_pct = (100.0 * min(resid_gap, max(0.0, base_sc - g95_sc)) / resid_gap) if resid_gap > 1e-3 else np.nan
                rows.append({
                    "fleet_id": fid,
                    "charger_kw": P_max,
                    "strategy": mode,
                    "k_slots": k,
                    "half_band_min": k * 15,
                    "total_spread_min": 2 * k * 15,
                    "G95_SC_kw": g95_sc,
                    "G90_SC_kw": g90_sc,
                    "G95_UC_kw": g95_uc,
                    "deltaG95_SC_kw": g95_sc - base_sc,
                    "pct_drop_SC": 100.0 * (base_sc - g95_sc) / max(1e-6, base_sc),
                    "desync_indep_ref_kw": indep_ref,
                    "pct_residual_sync_eliminated": elim_pct,
                })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_tab_dir, "p0_1b_active_staggering.csv"), index=False)
    print(df[(df["fleet_id"] == 1) & (df["charger_kw"] == 150.0)][["strategy", "half_band_min", "total_spread_min", "G95_SC_kw", "G95_UC_kw", "pct_residual_sync_eliminated"]].to_string(index=False))
    return df


# =============================================================================
# Module P0-1C: Battery Capacity B_cap Sweep (Depot Load Reflow)
# =============================================================================
def run_p0_1c(raw_E_map, raw_A20_map, npz, st_df, cfg, out_tab_dir):
    print("\n[P0-1C] Running B_cap sweep (depot load reflow)...")
    bcaps = [450.0, 525.0, 600.0, 675.0, 750.0]
    fids = [1, 4, 5]
    P_max = 150.0
    smin = cfg["battery_and_charger"]["soc_min"]
    smax = cfg["battery_and_charger"]["soc_max"]
    eta_c = cfg["battery_and_charger"]["eta_c"]
    dt_h = cfg["time"]["dt_hours"]

    rows = []
    for fid in fids:
        E_raw = raw_E_map[fid]
        A_raw = raw_A20_map[fid]
        perm_indep = npz[f"perm_indep_f{fid}"]
        for bc in bcaps:
            B_min, B_max = smin * bc, smax * bc
            E_p, A_p, share, pure_rate = project_from_raw_tensors(
                E_raw, A_raw, B_cap=bc, soc_min=smin, soc_max=smax, P_max=P_max, eta_c=eta_c, dt_h=dt_h
            )
            p_avg = float(np.sum(E_p) / (E_p.shape[1] * 24.0 * eta_c))
            if bc == 600.0:
                sub = st_df[(st_df["charger_kw"] == 150.0) & (st_df["fleet_id"] == fid) & (st_df["N"] == E_p.shape[0])]
                g95_sync = q_uniform(sub[(sub["scen_type"] == "sync") & (sub["policy_mu"] == "SC")]["g_star_kw"].values, 0.95)
                g95_indep = q_uniform(sub[(sub["scen_type"] == "desync_indep") & (sub["policy_mu"] == "SC")]["g_star_kw"].values, 0.95)
                g95_uc = q_uniform(sub[(sub["scen_type"] == "sync") & (sub["policy_mu"] == "UC")]["g_star_kw"].values, 0.95)
            else:
                g_sc, g_uc = solve_panel_sc_uc(E_p, A_p, B_min, B_max, P_max, eta_c, dt_h)
                g_indep_arr = solve_perm_sc_fullN(E_p, A_p, perm_indep, perm_indep.shape[0], B_min, B_max, P_max, eta_c, dt_h)
                g95_sync = q_uniform(g_sc, 0.95)
                g95_indep = q_uniform(g_indep_arr, 0.95)
                g95_uc = q_uniform(g_uc, 0.95)
            rows.append({
                "fleet_id": fid,
                "B_cap_kwh": bc,
                "depot_energy_share": share,
                "pure_depot_day_rate": pure_rate,
                "P_depot_avg_kw": p_avg,
                "G95_sync_SC_kw": g95_sync,
                "G95_desync_indep_SC_kw": g95_indep,
                "Pi_indep_SC_pct": 100.0 * (g95_sync - g95_indep) / max(1e-6, g95_indep),
                "G95_sync_UC_kw": g95_uc,
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_tab_dir, "p0_1c_bcap_reflow.csv"), index=False)
    print(df.to_string(index=False))
    return df


# =============================================================================
# Module P0-1D: Charger Power Spectrum P_port Phase Transition
# =============================================================================
def run_p0_1d(raw_E_map, raw_A20_map, npz, st_df, cfg, out_tab_dir):
    print("\n[P0-1D] Running charger power spectrum P_port phase transition (F1-F5)...")
    p_list = [50.0, 75.0, 100.0, 125.0, 150.0, 200.0, 300.0]
    B_cap = cfg["battery_and_charger"]["B_cap_kwh"]
    smin = cfg["battery_and_charger"]["soc_min"]
    smax = cfg["battery_and_charger"]["soc_max"]
    eta_c = cfg["battery_and_charger"]["eta_c"]
    dt_h = cfg["time"]["dt_hours"]
    B_min, B_max = smin * B_cap, smax * B_cap

    rows = []
    for fid in [1, 2, 3, 4, 5]:
        E_raw = raw_E_map[fid]
        A_raw = raw_A20_map[fid]
        perm_indep = npz[f"perm_indep_f{fid}"]
        M = E_raw.shape[0]
        for P_max in p_list:
            E_p, A_p, share, pure_rate = project_from_raw_tensors(
                E_raw, A_raw, B_cap=B_cap, soc_min=smin, soc_max=smax, P_max=P_max, eta_c=eta_c, dt_h=dt_h
            )
            p_avg = float(np.sum(E_p) / (E_p.shape[1] * 24.0 * eta_c))
            if P_max in (50.0, 150.0):
                sub = st_df[(st_df["charger_kw"] == P_max) & (st_df["fleet_id"] == fid) & (st_df["N"] == M)]
                g95_sync_sc = q_uniform(sub[(sub["scen_type"] == "sync") & (sub["policy_mu"] == "SC")]["g_star_kw"].values, 0.95)
                g95_indep_sc = q_uniform(sub[(sub["scen_type"] == "desync_indep") & (sub["policy_mu"] == "SC")]["g_star_kw"].values, 0.95)
                g95_sync_uc = q_uniform(sub[(sub["scen_type"] == "sync") & (sub["policy_mu"] == "UC")]["g_star_kw"].values, 0.95)
                g95_indep_uc = q_uniform(sub[(sub["scen_type"] == "desync_indep") & (sub["policy_mu"] == "UC")]["g_star_kw"].values, 0.95)
            else:
                g_sc, g_uc = solve_panel_sc_uc(E_p, A_p, B_min, B_max, P_max, eta_c, dt_h)
                r_all = perm_indep.shape[0]
                g_indep_sc = solve_perm_sc_fullN(E_p, A_p, perm_indep, r_all, B_min, B_max, P_max, eta_c, dt_h)
                # Compute Desync-Indep UC across all R=30 matched replications
                D = E_p.shape[1]
                T = E_p.shape[2]
                g_uc_indep_list = []
                for r in range(r_all):
                    for d in range(D):
                        e_m = np.empty((M, T)); a_m = np.empty((M, T))
                        for i in range(M):
                            sd = perm_indep[r, i, d]
                            e_m[i] = E_p[i, sd]; a_m[i] = A_p[i, sd]
                        gu, _, _, _ = solve_uc_periodic_numba(e_m, a_m, M, B_min, B_max, P_max, eta_c, dt_h)
                        g_uc_indep_list.append(gu)
                g95_sync_sc = q_uniform(g_sc, 0.95)
                g95_indep_sc = q_uniform(g_indep_sc, 0.95)
                g95_sync_uc = q_uniform(g_uc, 0.95)
                g95_indep_uc = q_uniform(np.array(g_uc_indep_list), 0.95)
            rows.append({
                "fleet_id": fid,
                "M_f": M,
                "P_port_kw": P_max,
                "depot_energy_share": share,
                "pure_depot_day_rate": pure_rate,
                "P_depot_avg_kw": p_avg,
                "G95_sync_UC_kw": g95_sync_uc,
                "G95_desync_indep_UC_kw": g95_indep_uc,
                "Pi_indep_UC_pct": 100.0 * (g95_sync_uc - g95_indep_uc) / max(1e-6, g95_indep_uc),
                "G95_sync_SC_kw": g95_sync_sc,
                "G95_desync_indep_SC_kw": g95_indep_sc,
                "DeltaG_indep_SC_kw": g95_sync_sc - g95_indep_sc,
                "Pi_indep_SC_pct": 100.0 * (g95_sync_sc - g95_indep_sc) / max(1e-6, g95_indep_sc),
                "Flex_saving_pct": 100.0 * (g95_sync_uc - g95_sync_sc) / max(1e-6, g95_sync_uc),
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_tab_dir, "p0_1d_pport_spectrum.csv"), index=False)
    print(df[df["fleet_id"].isin([1, 4])][["fleet_id", "P_port_kw", "depot_energy_share", "G95_sync_SC_kw", "G95_desync_indep_SC_kw", "Pi_indep_SC_pct", "G95_sync_UC_kw"]].to_string(index=False))
    return df


# =============================================================================
# Module P0-2A: Continuous Risk-Capacity Curve G_eps
# =============================================================================
def run_p0_2a(st_df, out_tab_dir):
    print("\n[P0-2A] Computing continuous risk-capacity curve from scen_thresholds.parquet...")
    qs = [0.80, 0.82, 0.84, 0.85, 0.86, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00]
    m_map = {1: 15, 2: 5, 3: 9, 4: 11, 5: 5}
    rows = []
    sub = st_df[(st_df["N"] == st_df["fleet_id"].map(m_map)) & (st_df["scen_type"].isin(["sync", "desync_indep"])) & (st_df["policy_mu"].isin(["UC", "OC", "SC"]))]
    for (P_max, fid, stype, pol), grp in sub.groupby(["charger_kw", "fleet_id", "scen_type", "policy_mu"]):
        vals = grp["g_star_kw"].values
        for q in qs:
            rows.append({
                "charger_kw": float(P_max),
                "fleet_id": int(fid),
                "scen_type": stype,
                "policy_mu": pol,
                "reliability": q,
                "eps": round(1.0 - q, 4),
                "G_q_kw": q_uniform(vals, q),
                "S_tr_kva": iec_transformer_kva(q_uniform(vals, q)),
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_tab_dir, "p0_2a_risk_curve.csv"), index=False)
    return df


# =============================================================================
# Module P0-2B & P0-2C & P1 Helpers: Exact 15-min Load Traces + Periodic BESS LP
# =============================================================================
def collect_all_sync_traces(npz, cfg):
    print("\n[Traces] Collecting exact 15-min Sync load profiles (F1-F5 x 150kW & 50kW)...")
    B_cap = cfg["battery_and_charger"]["B_cap_kwh"]
    B_min = cfg["battery_and_charger"]["soc_min"] * B_cap
    B_max = cfg["battery_and_charger"]["soc_max"] * B_cap
    eta_c = cfg["battery_and_charger"]["eta_c"]
    dt_h = cfg["time"]["dt_hours"]
    traces = {}  # (fid, P_max) -> dict(P_sc[D,96], P_uc[D,96], g_sc, g_uc)
    for P_max in [150.0, 50.0]:
        suf = "150" if P_max == 150.0 else "50"
        for fid in [1, 2, 3, 4, 5]:
            E_ten = npz[f"E{suf}_f{fid}"]
            A_ten = npz[f"A{suf}_f{fid}"]
            g_sc, g_uc, P_sc, P_uc = solve_panel_sc_uc(
                E_ten, A_ten, B_min, B_max, P_max, eta_c, dt_h, return_traces=True
            )
            traces[(fid, P_max)] = {
                "g_sc": g_sc, "g_uc": g_uc,
                "P_sc": P_sc, "P_uc": P_uc,
                "E_ten": E_ten, "A_ten": A_ten,
            }
    return traces


def run_p0_2b(traces, out_tab_dir):
    print("\n[P0-2B] Computing Load Duration Curves (LDC) & overload hours...")
    rows = []
    for (fid, P_max), d in sorted(traces.items()):
        for pol, mat in [("UC", d["P_uc"]), ("SC", d["P_sc"])]:
            flat = mat.ravel()
            hrs_yr = 8760.0 / len(flat)  # scale 15-min slot count to hours/year (8760h/yr)
            rows.append({
                "charger_kw": P_max,
                "fleet_id": fid,
                "policy": pol,
                "D_days": mat.shape[0],
                "mean_kw": float(np.mean(flat)),
                "p95_slot_kw": float(np.percentile(flat, 95)),
                "p99_slot_kw": float(np.percentile(flat, 99)),
                "max_slot_kw": float(np.max(flat)),
                "LF": float(np.mean(flat) / max(1e-6, np.max(flat))),
                "hrs_yr_gt_300kw": float(np.sum(flat > 300.0 + 1e-3) * hrs_yr),
                "hrs_yr_gt_380kw_400kva": float(np.sum(flat > 380.0 + 1e-3) * hrs_yr),
                "hrs_yr_gt_598kw_630kva": float(np.sum(flat > 598.5 + 1e-3) * hrs_yr),
                "hrs_yr_gt_760kw_800kva": float(np.sum(flat > 760.0 + 1e-3) * hrs_yr),
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_tab_dir, "p0_2b_ldc_summary.csv"), index=False)
    print(df[df["charger_kw"] == 150.0][["fleet_id", "policy", "mean_kw", "p99_slot_kw", "max_slot_kw", "hrs_yr_gt_300kw", "hrs_yr_gt_380kw_400kva", "hrs_yr_gt_598kw_630kva"]].to_string(index=False))
    return df


def solve_posthoc_bess_day(p_load, G_cap, eta_ch=0.95, eta_dis=0.95, dt_h=0.25):
    """Exact 96-slot periodic stationary BESS sizing LP to cap daily grid power <= G_cap."""
    if not np.all(np.isfinite(p_load)):
        return np.inf, np.inf
    if float(np.max(p_load)) <= G_cap + 1e-6:
        return 0.0, 0.0
    T = len(p_load)
    # Vars: P_bess (0), E_use (1), p_ch[T] (2..2+T-1), p_dis[T] (2+T..2+2T-1), S[T+1] (2+2T..2+3T)
    n_vars = 2 + 3 * T + 1
    c = np.zeros(n_vars)
    c[0] = 100.0
    c[1] = 1.0
    c[2:2 + 2 * T] = 1e-4

    lb = np.zeros(n_vars)
    ub = np.full(n_vars, np.inf)
    # No reverse export to grid: p_dis[t] <= p_load[t]
    ub[2 + T:2 + 2 * T] = np.maximum(0.0, p_load)

    eq_r, eq_c, eq_v = [], [], []
    b_eq = np.zeros(T)
    s0_idx = 2 + 2 * T
    for t in range(T):
        eq_r.extend([t, t, t, t])
        eq_c.extend([s0_idx + t + 1, s0_idx + t, 2 + t, 2 + T + t])
        eq_v.extend([1.0, -1.0, -eta_ch * dt_h, dt_h / eta_dis])
    A_eq = sparse.csc_matrix((eq_v, (eq_r, eq_c)), shape=(T, n_vars))

    ub_r, ub_c, ub_v, b_ub = [], [], [], []
    rid = 0
    # 1. Grid cap: p_ch[t] - p_dis[t] <= G_cap - p_load[t]
    for t in range(T):
        ub_r.extend([rid, rid]); ub_c.extend([2 + t, 2 + T + t]); ub_v.extend([1.0, -1.0])
        b_ub.append(G_cap - p_load[t]); rid += 1
    # 2. p_ch[t] - P_bess <= 0; p_dis[t] - P_bess <= 0
    for t in range(T):
        ub_r.extend([rid, rid]); ub_c.extend([2 + t, 0]); ub_v.extend([1.0, -1.0]); b_ub.append(0.0); rid += 1
        ub_r.extend([rid, rid]); ub_c.extend([2 + T + t, 0]); ub_v.extend([1.0, -1.0]); b_ub.append(0.0); rid += 1
    # 3. S[t] - E_use <= 0
    for t in range(T + 1):
        ub_r.extend([rid, rid]); ub_c.extend([s0_idx + t, 1]); ub_v.extend([1.0, -1.0]); b_ub.append(0.0); rid += 1
    # 4. Periodic closure: S[0] - S[T] <= 0
    ub_r.extend([rid, rid]); ub_c.extend([s0_idx, s0_idx + T]); ub_v.extend([1.0, -1.0]); b_ub.append(0.0); rid += 1

    A_ub = sparse.csc_matrix((ub_v, (ub_r, ub_c)), shape=(rid, n_vars))
    res = linprog(c, A_ub=A_ub, b_ub=np.array(b_ub), A_eq=A_eq, b_eq=b_eq,
                  bounds=list(zip(lb, ub)), method="highs")
    if not res.success:
        return np.inf, np.inf
    return float(res.x[0]), float(res.x[1])


def solve_joint_sc_bess_day(e_mat, a_mat, G_cap, B_min, B_max, P_max, eta_c, dt_h, eta_ch=0.95, eta_dis=0.95):
    """Exact Joint Smart-Charging + Stationary BESS Co-Optimization LP at full port N=M."""
    M, T = e_mat.shape
    act_mask = a_mat > 1e-9
    act_i, act_t = np.where(act_mask)
    n_act = len(act_i)
    n_B = M * (T + 1)
    # Vars: P_bess (0), E_use (1), p_{i,t} (2..2+n_act-1), B_{i,t} (..), p_ch[T], p_dis[T], S[T+1]
    idx_p = 2
    idx_B = idx_p + n_act
    idx_ch = idx_B + n_B
    idx_dis = idx_ch + T
    idx_S = idx_dis + T
    n_vars = idx_S + (T + 1)

    c = np.zeros(n_vars)
    c[0] = 100.0
    c[1] = 1.0
    c[idx_ch:idx_S] = 1e-4

    lb = np.zeros(n_vars)
    ub = np.full(n_vars, np.inf)
    ub[idx_p:idx_B] = P_max * a_mat[act_i, act_t]
    lb[idx_B:idx_ch] = B_min
    ub[idx_B:idx_ch] = B_max

    p_map = np.full((M, T), -1, dtype=np.int32)
    p_map[act_i, act_t] = np.arange(idx_p, idx_p + n_act, dtype=np.int32)

    eq_r, eq_c, eq_v = [], [], []
    b_eq = np.zeros(M * T + T)
    rid = 0
    for i in range(M):
        bb = idx_B + i * (T + 1)
        for t in range(T):
            eq_r.extend([rid, rid]); eq_c.extend([bb + t + 1, bb + t]); eq_v.extend([1.0, -1.0])
            pc = p_map[i, t]
            if pc != -1:
                eq_r.append(rid); eq_c.append(int(pc)); eq_v.append(-eta_c * dt_h)
            b_eq[rid] = -e_mat[i, t]
            rid += 1
    for t in range(T):
        eq_r.extend([rid, rid, rid, rid])
        eq_c.extend([idx_S + t + 1, idx_S + t, idx_ch + t, idx_dis + t])
        eq_v.extend([1.0, -1.0, -eta_ch * dt_h, dt_h / eta_dis])
        b_eq[rid] = 0.0
        rid += 1
    A_eq = sparse.csc_matrix((eq_v, (eq_r, eq_c)), shape=(rid, n_vars))

    ub_r, ub_c, ub_v, b_ub = [], [], [], []
    ur = 0
    # 1. Net grid load <= G_cap, and no export (p_dis - sum p <= 0)
    for t in range(T):
        pcs = p_map[:, t]
        pcs = pcs[pcs != -1]
        for pc in pcs:
            ub_r.append(ur); ub_c.append(int(pc)); ub_v.append(1.0)
        ub_r.extend([ur, ur]); ub_c.extend([idx_ch + t, idx_dis + t]); ub_v.extend([1.0, -1.0])
        b_ub.append(G_cap); ur += 1

        for pc in pcs:
            ub_r.append(ur); ub_c.append(int(pc)); ub_v.append(-1.0)
        ub_r.append(ur); ub_c.append(idx_dis + t); ub_v.append(1.0)
        b_ub.append(0.0); ur += 1
    # 2. Periodic closure for trucks and BESS
    for i in range(M):
        bb = idx_B + i * (T + 1)
        ub_r.extend([ur, ur]); ub_c.extend([bb, bb + T]); ub_v.extend([1.0, -1.0]); b_ub.append(0.0); ur += 1
    ub_r.extend([ur, ur]); ub_c.extend([idx_S, idx_S + T]); ub_v.extend([1.0, -1.0]); b_ub.append(0.0); ur += 1
    # 3. BESS power & energy limits
    for t in range(T):
        ub_r.extend([ur, ur]); ub_c.extend([idx_ch + t, 0]); ub_v.extend([1.0, -1.0]); b_ub.append(0.0); ur += 1
        ub_r.extend([ur, ur]); ub_c.extend([idx_dis + t, 0]); ub_v.extend([1.0, -1.0]); b_ub.append(0.0); ur += 1
    for t in range(T + 1):
        ub_r.extend([ur, ur]); ub_c.extend([idx_S + t, 1]); ub_v.extend([1.0, -1.0]); b_ub.append(0.0); ur += 1

    A_ub = sparse.csc_matrix((ub_v, (ub_r, ub_c)), shape=(ur, n_vars))
    res = linprog(c, A_ub=A_ub, b_ub=np.array(b_ub), A_eq=A_eq, b_eq=b_eq,
                  bounds=list(zip(lb, ub)), method="highs")
    if not res.success:
        return np.inf, np.inf
    return float(res.x[0]), float(res.x[1])


def run_p0_2c(traces, raw_E_map, ae_df, meta, common_days_map, cfg, out_tab_dir):
    print("\n[P0-2C] Computing equivalent stationary BESS sizing...")
    B_cap = cfg["battery_and_charger"]["B_cap_kwh"]
    smin = cfg["battery_and_charger"]["soc_min"]
    smax = cfg["battery_and_charger"]["soc_max"]
    eta_c = cfg["battery_and_charger"]["eta_c"]
    dt_h = cfg["time"]["dt_hours"]
    B_min, B_max = smin * B_cap, smax * B_cap
    dod = 0.80  # rated BESS DoD = 80%, consistent with 15%-95% truck SoC window

    # Build F1 delta=30 trace
    vids1 = meta["panel_summary"]["1"]["balanced_vehicles"]
    days1 = common_days_map[1]
    A30_f1 = reconstruct_alpha_for_delta(ae_df, 1, vids1, days1, 30.0)
    E30_f1, A30_f1_p, _, _ = project_from_raw_tensors(raw_E_map[1], A30_f1, B_cap=B_cap, soc_min=smin, soc_max=smax, P_max=150.0, eta_c=eta_c, dt_h=dt_h)
    _, _, P_sc_f1_d30, _ = solve_panel_sc_uc(E30_f1, A30_f1_p, B_min, B_max, 150.0, eta_c, dt_h, return_traces=True)

    # Also F1 delta=10 trace for joint comparison
    tasks = [
        ("F1_SC_d20_to_300_Indep", 1, 150.0, traces[(1, 150.0)]["P_sc"], 300.0, traces[(1, 150.0)]["E_ten"], traces[(1, 150.0)]["A_ten"]),
        ("F1_SC_d30_to_380_400kVA", 1, 150.0, P_sc_f1_d30, 380.0, E30_f1, A30_f1_p),
        ("F1_UC_d20_to_598_630kVA", 1, 150.0, traces[(1, 150.0)]["P_uc"], 598.5, None, None),
        ("F1_UC_d20_to_380_400kVA", 1, 150.0, traces[(1, 150.0)]["P_uc"], 380.0, None, None),
        ("F1_UC_d20_to_356_SC_eq", 1, 150.0, traces[(1, 150.0)]["P_uc"], 356.057, None, None),
        ("F4_SC_d20_to_280", 4, 150.0, traces[(4, 150.0)]["P_sc"], 280.0, traces[(4, 150.0)]["E_ten"], traces[(4, 150.0)]["A_ten"]),
        ("F4_UC_d20_to_380_400kVA", 4, 150.0, traces[(4, 150.0)]["P_uc"], 380.0, None, None),
    ]

    rows = []
    for name, fid, P_max, P_mat, G_cap, E_t, A_t in tasks:
        D = P_mat.shape[0]
        p_ph = []; e_ph = []
        for d in range(D):
            pb, eu = solve_posthoc_bess_day(P_mat[d], G_cap)
            p_ph.append(pb); e_ph.append(eu)
        p_ph = np.array(p_ph); e_ph = np.array(e_ph)
        g95_orig = q_uniform(np.max(P_mat, axis=1), 0.95)
        n_exceed = int(np.sum(np.max(P_mat, axis=1) > G_cap + 1e-3))

        p_jnt95 = np.nan; e_jnt95 = np.nan
        if E_t is not None:
            jres = Parallel(n_jobs=-1)(
                delayed(solve_joint_sc_bess_day)(E_t[:, d, :], A_t[:, d, :], G_cap, B_min, B_max, P_max, eta_c, dt_h)
                for d in range(D)
            )
            pj = np.array([x[0] for x in jres]); ej = np.array([x[1] for x in jres])
            p_jnt95 = q_uniform(pj, 0.95)
            e_jnt95 = q_uniform(ej, 0.95) / dod

        rows.append({
            "case": name,
            "fleet_id": fid,
            "G_orig_95_kw": g95_orig,
            "G_target_kw": G_cap,
            "days_total": D,
            "days_exceed_target": n_exceed,
            "posthoc_P_bess_95_kw": q_uniform(p_ph, 0.95),
            "posthoc_E_rated_95_kwh": q_uniform(e_ph, 0.95) / dod,
            "posthoc_P_bess_max_kw": float(np.max(p_ph)),
            "posthoc_E_rated_max_kwh": float(np.max(e_ph)) / dod,
            "joint_P_bess_95_kw": p_jnt95,
            "joint_E_rated_95_kwh": e_jnt95,
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_tab_dir, "p0_2c_bess_sizing.csv"), index=False)
    print(df[["case", "G_orig_95_kw", "G_target_kw", "posthoc_P_bess_95_kw", "posthoc_E_rated_95_kwh", "joint_P_bess_95_kw", "joint_E_rated_95_kwh"]].to_string(index=False))
    return df


# =============================================================================
# Module P1: MV Substation Multi-Depot Feeder Complementarity
# =============================================================================
def rotate_to_local_clock(P_mat, t0_hour):
    # Operational slot s starts at (t0_hour + 0.25*s) mod 24 -> shift right by +4*t0_hour to align s=0 at 00:00
    shift_slots = int(round(t0_hour * 4))
    return np.roll(P_mat, shift=shift_slots, axis=1)


def run_p1(traces, blocks_df, common_days_map, meta, out_tab_dir):
    print("\n[P1] Running MV Substation Multi-Depot Feeder Complementarity (local-clock aligned)...")
    # Local-clock aligned traces and date metadata
    day_meta_map = {}
    local_traces = {}
    for fid in [1, 2, 3, 4, 5]:
        t0 = meta["panel_summary"][str(fid)]["t0_hour"]
        days = common_days_map[fid]
        sub_d = blocks_df[(blocks_df["fleet_id"] == fid) & (blocks_df["op_day"].isin(days))].drop_duplicates("op_day").set_index("op_day").loc[days]
        day_meta_map[fid] = pd.DataFrame({
            "day_idx": np.arange(len(days)),
            "op_day": days,
            "op_date": sub_d["op_date"].values,
            "is_weekday": sub_d["is_weekday"].values,
        })
        for P_max in [150.0, 50.0]:
            local_traces[(fid, P_max, "SC")] = rotate_to_local_clock(traces[(fid, P_max)]["P_sc"], t0)
            local_traces[(fid, P_max, "UC")] = rotate_to_local_clock(traces[(fid, P_max)]["P_uc"], t0)

    bundles = [
        ("SamePhase_F1_F3", [1, 3]),
        ("SamePhase_F1_F4", [1, 4]),
        ("SamePhase_F3_F4", [3, 4]),
        ("AntiPhase_F1_F5", [1, 5]),
        ("AntiPhase_F3_F5", [3, 5]),
        ("AntiPhase_F4_F5", [4, 5]),
        ("Hub_F1_F3_F4_F5", [1, 3, 4, 5]),
        ("Hub_All_5_Fleets", [1, 2, 3, 4, 5]),
    ]

    rng = np.random.default_rng(20261211)
    R_mc = 300
    rows = []

    for P_max in [150.0, 50.0]:
        for pol in ["SC", "UC"]:
            for bname, fids in bundles:
                # 1. Exact Calendar-Date Overlap
                common_dates = set(day_meta_map[fids[0]]["op_date"])
                for f in fids[1:]:
                    common_dates &= set(day_meta_map[f]["op_date"])
                common_dates = sorted(common_dates)
                if len(common_dates) >= 20:
                    sum_solo = 0.0
                    feeder_mat = np.zeros((len(common_dates), 96), dtype=np.float64)
                    for f in fids:
                        dm = day_meta_map[f].set_index("op_date").loc[common_dates]
                        idx = dm["day_idx"].values
                        mat_f = local_traces[(f, P_max, pol)][idx]
                        sum_solo += q_uniform(np.max(mat_f, axis=1), 0.95)
                        feeder_mat += mat_f
                    g_feed = q_uniform(np.max(feeder_mat, axis=1), 0.95)
                    mean_feed = float(np.mean(feeder_mat))
                    saved = sum_solo - g_feed
                    rows.append({
                        "pairing_mode": "Exact_Calendar_Overlap",
                        "charger_kw": P_max,
                        "policy": pol,
                        "bundle": bname,
                        "fleets": "+".join(f"F{f}" for f in fids),
                        "n_days": len(common_dates),
                        "G95_solo_sum_kw": sum_solo,
                        "G95_feeder_kw": g_feed,
                        "Peak_saved_kw": saved,
                        "Diversity_gain_pct": 100.0 * saved / max(1e-6, sum_solo),
                        "Combined_LF": mean_feed / max(1e-6, g_feed),
                        "S_tr_solo_sum_kva": sum(iec_transformer_kva(q_uniform(np.max(local_traces[(f, P_max, pol)][day_meta_map[f].set_index("op_date").loc[common_dates]["day_idx"].values], axis=1), 0.95)) for f in fids),
                        "S_tr_feeder_kva": iec_transformer_kva(g_feed),
                    })

                # 2. WD/WE-Stratified Paired Panel across full panels (e.g. F4/F5 winter-spring alignment)
                # Preserve global F1 calendar share of WD/WE (~5/7 WD, 2/7 WE), sample matched WD/WE days for all fleets
                base_wd = day_meta_map[1]["is_weekday"].values
                D_ref = len(base_wd)
                solo_full = sum(q_uniform(np.max(local_traces[(f, P_max, pol)], axis=1), 0.95) for f in fids)
                solo_kva_sum = sum(iec_transformer_kva(q_uniform(np.max(local_traces[(f, P_max, pol)], axis=1), 0.95)) for f in fids)
                wd_pool = {f: day_meta_map[f][day_meta_map[f]["is_weekday"] == 1]["day_idx"].values for f in fids}
                we_pool = {f: day_meta_map[f][day_meta_map[f]["is_weekday"] == 0]["day_idx"].values for f in fids}

                mc_peaks = np.empty((R_mc, D_ref), dtype=np.float64)
                mc_means = np.empty(R_mc, dtype=np.float64)
                for r in range(R_mc):
                    feed_r = np.zeros((D_ref, 96), dtype=np.float64)
                    for f in fids:
                        idx_r = np.empty(D_ref, dtype=int)
                        n_wd = int(np.sum(base_wd == 1))
                        n_we = int(np.sum(base_wd == 0))
                        idx_r[base_wd == 1] = rng.choice(wd_pool[f], size=n_wd, replace=True)
                        idx_r[base_wd == 0] = rng.choice(we_pool[f], size=n_we, replace=True)
                        feed_r += local_traces[(f, P_max, pol)][idx_r]
                    mc_peaks[r] = np.max(feed_r, axis=1)
                    mc_means[r] = float(np.mean(feed_r))
                g_feed_mc = q_uniform(mc_peaks.ravel(), 0.95)
                mean_feed_mc = float(np.mean(mc_means))
                saved_mc = solo_full - g_feed_mc
                rows.append({
                    "pairing_mode": "WD_WE_Stratified_Full",
                    "charger_kw": P_max,
                    "policy": pol,
                    "bundle": bname,
                    "fleets": "+".join(f"F{f}" for f in fids),
                    "n_days": D_ref,
                    "G95_solo_sum_kw": solo_full,
                    "G95_feeder_kw": g_feed_mc,
                    "Peak_saved_kw": saved_mc,
                    "Diversity_gain_pct": 100.0 * saved_mc / max(1e-6, solo_full),
                    "Combined_LF": mean_feed_mc / max(1e-6, g_feed_mc),
                    "S_tr_solo_sum_kva": solo_kva_sum,
                    "S_tr_feeder_kva": iec_transformer_kva(g_feed_mc),
                })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_tab_dir, "p1_multidepot_feeder.csv"), index=False)
    print(df[(df["charger_kw"] == 150.0) & (df["policy"] == "SC")][["pairing_mode", "bundle", "n_days", "G95_solo_sum_kw", "G95_feeder_kw", "Peak_saved_kw", "Diversity_gain_pct", "Combined_LF"]].to_string(index=False))
    return df


# =============================================================================
# Module P2-1 & P2-2: Algorithm 3 Audit & 90%/Half-Port Table
# =============================================================================
def run_p2(st_df, fs_df, out_tab_dir):
    print("\n[P2] Auditing Algorithm 3 certificates (1.85M rows) & 90%/Half-Port summary...")
    sc = st_df[st_df["policy_mu"] == "SC"].copy()

    def bucket(s):
        if s in ("PRUNED_CWEPT", "PRUNED_MONO"):
            return "Pruned_CWEPT"
        if s == "PRUNED_Q_INFEAS":
            return "Pruned_Q_Infeas"
        if s == "PROPAGATED_LP":
            return "Propagated_K_LP"
        if s.startswith("OPTIMAL_LP_K"):
            return "Exact_LP_Pure"
        if s == "EXACT_OC_MATCH":
            return "Exact_OC_Match"
        if s == "OPTIMAL_LP_PACKED":
            return "Exact_EDF_LP_Pack"
        if s == "PRUNED_SUBQ":
            return "Pruned_SubQuantile"
        if s in ("OPTIMAL_MILP", "TIME_LIMIT_FEAS", "PACK_FEAS_UB", "INFEASIBLE", "STATUS_1"):
            return "MILP_Invoked"
        return "Other"

    sc["cat"] = sc["solver_status"].map(bucket)
    cats = ["Pruned_CWEPT", "Pruned_Q_Infeas", "Propagated_K_LP", "Exact_LP_Pure",
            "Exact_OC_Match", "Exact_EDF_LP_Pack", "Pruned_SubQuantile", "MILP_Invoked"]

    rows = []
    for P_max in [150.0, 50.0]:
        for fid in [1, 2, 3, 4, 5]:
            grp = sc[(sc["charger_kw"] == P_max) & (sc["fleet_id"] == fid)]
            tot = len(grp)
            vc = grp["cat"].value_counts()
            milp_cnt = int(vc.get("MILP_Invoked", 0))
            opt_milp = int((grp["solver_status"] == "OPTIMAL_MILP").sum())
            tl_milp = int((grp["solver_status"] == "TIME_LIMIT_FEAS").sum())
            r = {
                "charger_kw": P_max,
                "fleet_id": fid,
                "total_SC_evals": tot,
                "MILP_bypass_pct": 100.0 * (tot - milp_cnt) / max(1, tot),
                "MILP_invoked_cnt": milp_cnt,
                "MILP_opt_cnt": opt_milp,
                "MILP_timelimit_cnt": tl_milp,
                "total_cpu_sec": float(grp["solve_sec"].sum()),
                "mean_ms": 1000.0 * float(grp["solve_sec"].mean()),
                "p95_ms": 1000.0 * float(np.percentile(grp["solve_sec"].values, 95)),
                "max_sec": float(grp["solve_sec"].max()),
            }
            for c_name in cats:
                cnt = int(vc.get(c_name, 0))
                r[f"{c_name}_cnt"] = cnt
                r[f"{c_name}_pct"] = 100.0 * cnt / max(1, tot)
            rows.append(r)

    # Overall All SC
    tot = len(sc)
    vc = sc["cat"].value_counts()
    milp_cnt = int(vc.get("MILP_Invoked", 0))
    r_all = {
        "charger_kw": "ALL",
        "fleet_id": "ALL",
        "total_SC_evals": tot,
        "MILP_bypass_pct": 100.0 * (tot - milp_cnt) / max(1, tot),
        "MILP_invoked_cnt": milp_cnt,
        "MILP_opt_cnt": int((sc["solver_status"] == "OPTIMAL_MILP").sum()),
        "MILP_timelimit_cnt": int((sc["solver_status"] == "TIME_LIMIT_FEAS").sum()),
        "total_cpu_sec": float(sc["solve_sec"].sum()),
        "mean_ms": 1000.0 * float(sc["solve_sec"].mean()),
        "p95_ms": 1000.0 * float(np.percentile(sc["solve_sec"].values, 95)),
        "max_sec": float(sc["solve_sec"].max()),
    }
    for c_name in cats:
        cnt = int(vc.get(c_name, 0))
        r_all[f"{c_name}_cnt"] = cnt
        r_all[f"{c_name}_pct"] = 100.0 * cnt / max(1, tot)
    rows.append(r_all)

    df_p21 = pd.DataFrame(rows)
    df_p21.to_csv(os.path.join(out_tab_dir, "p2_1_algorithm3_audit.csv"), index=False)
    print(df_p21[["charger_kw", "fleet_id", "total_SC_evals", "MILP_bypass_pct", "MILP_invoked_cnt", "mean_ms", "p95_ms", "total_cpu_sec"]].to_string(index=False))

    # P2-2: 90% & Half-Port summary
    rows_22 = []
    for P_max in [150.0, 50.0]:
        for fid in [1, 2, 3, 4, 5]:
            sub_f = fs_df[(fs_df["charger_kw"] == P_max) & (fs_df["fleet_id"] == fid)]
            M_f = int(sub_f["M_f"].iloc[0])
            N_half = int(math.ceil(M_f / 2.0))
            for eps in [0.10, 0.05]:
                for N_sel, regime in [(M_f, "Full_Port"), (N_half, "Half_Port")]:
                    rr = sub_f[(np.isclose(sub_f["eps"], eps)) & (sub_f["N"] == N_sel)]
                    if rr.empty:
                        continue
                    r0 = rr.iloc[0]
                    rows_22.append({
                        "charger_kw": P_max,
                        "fleet_id": fid,
                        "M_f": M_f,
                        "reliability_pct": int(r0["reliability_pct"]),
                        "regime": regime,
                        "N": N_sel,
                        "G_sync_UC": r0["G_sync_UC"],
                        "G_sync_OC": r0["G_sync_OC"],
                        "G_sync_SC": r0["G_sync_SC"],
                        "G_desync_strat_SC": r0["G_desync_strat_SC"],
                        "G_desync_indep_SC": r0["G_desync_indep_SC"],
                        "Pi_strat_SC_pct": r0["Pi_strat_SC_pct"],
                        "Pi_indep_SC_pct": r0["Pi_indep_SC_pct"],
                        "Flex_saving_pct": r0["Flex_saving_pct"],
                        "Phi_indep": r0["Phi_indep"],
                    })
    df_p22 = pd.DataFrame(rows_22)
    df_p22.to_csv(os.path.join(out_tab_dir, "p2_2_90pct_halfport.csv"), index=False)
    return df_p21, df_p22


# =============================================================================
# Figures Fig7 & Fig8 (300 DPI PNG + Vector PDF)
# =============================================================================
def save_fig(fig, out_fig_dir, name):
    fig.savefig(os.path.join(out_fig_dir, f"{name}.png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(out_fig_dir, f"{name}.pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[s07] Saved {name}.png & .pdf")


def make_fig7(df_1a, df_1b, df_1c, df_1d, out_fig_dir):
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.8))
    plt.subplots_adjust(hspace=0.35, wspace=0.38)

    # Panel (A): Continuous delta_prep Sweep (F1 150kW + F1 Depot Energy Share right axis)
    ax = axes[0, 0]
    f1_150 = df_1a[(df_1a["fleet_id"] == 1) & (df_1a["charger_kw"] == 150.0)]
    ax.plot(f1_150["delta_prep_min"], f1_150["G95_sync_SC_kw"], "-o", color=COL_SYNC_SC, lw=2.3, ms=5.5, label="F1 Sync SC (150 kW)")
    ax.axhline(380.0, color="#DC2626", ls="--", lw=1.3, label="IEC 400 kVA Limit (380 kW)")
    ax.axhline(300.0, color=COL_CWEPT, ls=":", lw=1.4, label="F1 Desync-Indep SC (300 kW)")
    ax.axvline(20.0, color=COL_GRAY, ls="-.", lw=1.0, alpha=0.8)
    ax_a2 = ax.twinx()
    ax_a2.plot(f1_150["delta_prep_min"], 100.0 * f1_150["depot_energy_share"], "--s", color=COL_AMBER, lw=1.6, ms=4.5, alpha=0.88, label="F1 Depot Share (%, right)")
    ax_a2.set_ylabel("Depot-Electrified Share (%)", color="#B45309", fontsize=8.6)
    ax_a2.tick_params(axis="y", colors="#B45309")
    ax_a2.set_ylim(38, 60)
    ax.annotate("20 -> 30 min:\n+59.6 kW (+16.8%)\ncrosses 400 kVA", xy=(30, 415.7), xytext=(22.5, 434),
                fontsize=7.3, color="#991B1B", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0))
    ax.annotate("En-route spillover\n(share drops to 43.8%)", xy=(40, 335.4), xytext=(25.5, 310),
                fontsize=7.0, color="#334155", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#334155", lw=0.9))
    ax.set_title("(A) Dwell-Overhead Phase Transition ($\\delta_{prep}$ vs. $G_{95}^{SC}$)", loc="left")
    ax.set_xlabel("Plug-in + Pre-Departure Dwell Loss $\\delta_{prep}$ (min)")
    ax.set_ylabel("95% Smart Grid Capacity $G_{95}^{SC}$ (kW)")
    ax.set_xlim(-1, 41)
    ax.set_ylim(275, 488)
    ax.grid(True)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_a2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, framealpha=0.94, fontsize=6.9)

    # Panel (B): Active Dispatch Staggering on F1 150kW
    ax = axes[0, 1]
    b_seq = df_1b[(df_1b["fleet_id"] == 1) & (df_1b["charger_kw"] == 150.0) & (df_1b["strategy"] == "sequential")]
    b_bal = df_1b[(df_1b["fleet_id"] == 1) & (df_1b["charger_kw"] == 150.0) & (df_1b["strategy"] == "energy_balanced")]
    ax.plot(b_seq["half_band_min"], b_seq["G95_SC_kw"], "--^", color=COL_DES_ST_SC, lw=1.9, ms=5.5, label="Sequential Stagger (SC)")
    ax.plot(b_bal["half_band_min"], b_bal["G95_SC_kw"], "-o", color=COL_SYNC_SC, lw=2.4, ms=6.0, label="Energy-Balanced Stagger (SC)")
    ax.axhline(300.0, color=COL_CWEPT, ls=":", lw=1.5, label="Desync-Indep SC Baseline (300 kW)")
    ax.set_ylim(281, 384)
    ax2 = ax.twinx()
    ax2.plot(b_bal["half_band_min"], b_bal["G95_UC_kw"], ":s", color=COL_SYNC_UC, lw=1.6, ms=4.5, alpha=0.85, label="Energy-Balanced (UC, right)")
    ax2.set_ylabel("95% Unmanaged Peak $G_{95}^{UC}$ (kW)", color=COL_SYNC_UC, fontsize=8.6)
    ax2.tick_params(axis="y", colors=COL_SYNC_UC)
    ax2.set_ylim(620, 845)
    ax.annotate("-90.5% wave sync\nat +-30 min", xy=(30, 305.35), xytext=(4, 284),
                fontsize=7.3, color=COL_SYNC_SC, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=COL_SYNC_SC, lw=1.1))
    ax.annotate("-98.7% (300.7 kW)\nat +-60 min", xy=(60, 300.74), xytext=(48, 284),
                fontsize=7.3, color=COL_CWEPT, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=COL_CWEPT, lw=1.1))
    ax.set_title("(B) Active Dispatch Staggering: Erasing F1 Residual Wave Sync", loc="left")
    ax.set_xlabel("Half-Bandwidth of Fleet Shift Stagger $\\Delta_{stag}$ (min)")
    ax.set_ylabel("95% Smart Grid Capacity $G_{95}^{SC}$ (kW)")
    ax.grid(True)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=6.7)

    # Panel (C): B_cap Reflow Effect (F1, F4, F5)
    ax = axes[1, 0]
    fcols = {1: COL_SYNC_SC, 4: COL_AMBER, 5: COL_CWEPT}
    for fid in [1, 4, 5]:
        sub = df_1c[df_1c["fleet_id"] == fid]
        ax.plot(sub["B_cap_kwh"], 100.0 * sub["depot_energy_share"], "-o", color=fcols[fid], lw=2.1, ms=5.5,
                label=f"F{fid} Depot Share (%)")
    ax.set_ylim(31, 76)
    ax_r = ax.twinx()
    for fid in [1, 4, 5]:
        sub = df_1c[df_1c["fleet_id"] == fid]
        ax_r.plot(sub["B_cap_kwh"], sub["G95_sync_SC_kw"], "--^", color=fcols[fid], lw=1.6, ms=4.5, alpha=0.8,
                  label=f"F{fid} $G_{{95}}^{{SC}}$ (right)")
    ax_r.set_ylim(288, 430)
    ax.set_title("(C) Battery Scaling ($B_{cap}$): Depot Energy Reflow vs. Peak Demand", loc="left")
    ax.set_xlabel("Onboard Battery Capacity $B_{cap}$ (kWh)")
    ax.set_ylabel("Depot-Electrified Energy Share (%)")
    ax_r.set_ylabel("95% Smart Grid Capacity $G_{95}^{SC}$ (kW)")
    ax.set_xticks([450, 525, 600, 675, 750])
    ax.grid(True)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", bbox_to_anchor=(0.01, 0.87), ncol=2, frameon=True, framealpha=0.95, fontsize=6.8)

    # Panel (D): Full Charger Power Spectrum P_port (Pi_indep_SC)
    ax = axes[1, 1]
    pcols = {1: COL_SYNC_SC, 2: COL_DES_ST_SC, 3: COL_CWEPT, 4: COL_AMBER, 5: COL_SYNC_OC}
    for fid in [1, 3, 4, 5]:
        sub = df_1d[df_1d["fleet_id"] == fid]
        ax.plot(sub["P_port_kw"], sub["Pi_indep_SC_pct"], "-o", color=pcols[fid], lw=2.1, ms=5.0,
                label=f"F{fid} (M={int(sub['M_f'].iloc[0])})")
    ax.axhline(0.0, color=COL_GRAY, lw=1.0, ls="--")
    ax.set_title("(D) Charger Power Spectrum ($P_{port}$): Smart Sync Premium $\\Pi_{indep}^{SC}$", loc="left")
    ax.set_xlabel("Single-Port Rated Power $P_{port}$ (kW)")
    ax.set_ylabel("Total Smart Sync Premium $\\Pi_{indep}^{SC}$ (%)")
    ax.set_xticks([50, 75, 100, 125, 150, 200, 300])
    ax.grid(True)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    save_fig(fig, out_fig_dir, "Fig7_Minutes_For_MW_Phase_Transitions")


def make_fig8(df_2a, traces, df_2c, df_p1, out_fig_dir):
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.8))
    plt.subplots_adjust(hspace=0.35, wspace=0.36)

    # Panel (a): Continuous Risk-Capacity Frontier G_eps on F1 (150 kW)
    ax = axes[0, 0]
    sub = df_2a[(df_2a["charger_kw"] == 150.0) & (df_2a["fleet_id"] == 1)]
    for stype, pol, col, ls, lbl in [
        ("sync", "UC", COL_SYNC_UC, "-", "Sync UC-FIFO"),
        ("desync_indep", "UC", COL_AMBER, "--", "Desync-Indep UC"),
        ("sync", "OC", COL_SYNC_OC, "-", "Sync Online OC"),
        ("sync", "SC", COL_SYNC_SC, "-", "Sync Smart SC"),
        ("desync_indep", "SC", COL_DES_IN_SC, "--", "Desync-Indep SC"),
    ]:
        s = sub[(sub["scen_type"] == stype) & (sub["policy_mu"] == pol)].sort_values("reliability")
        ax.plot(100.0 * s["reliability"], s["G_q_kw"], ls=ls, color=col, lw=2.1, marker="o", ms=3.5, label=lbl)
    ax.axvline(95.0, color=COL_GRAY, ls=":", lw=1.2)
    ax.axhline(380.0, color="#DC2626", ls=":", lw=1.1, label="400 kVA Limit (380 kW)")
    ax.set_title("(A) Continuous Risk-Capacity Frontier (F1, 150 kW, $1-\\varepsilon \\in [80\\%,100\\%]$)", loc="left")
    ax.set_xlabel("Target Operational Reliability $1-\\varepsilon$ (%)")
    ax.set_ylabel("Required Grid Capacity $G_{\\varepsilon}$ (kW)")
    ax.set_xlim(79.5, 100.5)
    ax.grid(True)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)

    # Panel (b): Full-Panel 15-min Load Duration Curve (F1 & F4 150 kW)
    ax = axes[0, 1]
    for fid, pol, col, ls, lbl in [
        (1, "P_uc", COL_SYNC_UC, "-", "F1 Unmanaged UC (150 kW)"),
        (1, "P_sc", COL_SYNC_SC, "-", "F1 Smart SC (150 kW)"),
        (4, "P_uc", COL_AMBER, "--", "F4 Unmanaged UC (150 kW)"),
        (4, "P_sc", COL_CWEPT, "--", "F4 Smart SC (150 kW)"),
    ]:
        arr = np.sort(traces[(fid, 150.0)][pol].ravel())[::-1]
        hrs = np.linspace(0, 8760.0, len(arr))
        # Downsample cleanly for fast sharp plotting
        idx = np.unique(np.concatenate([np.arange(0, min(600, len(arr))), np.linspace(0, len(arr) - 1, 500, dtype=int)]))
        ax.plot(hrs[idx], arr[idx], ls=ls, color=col, lw=2.0, label=lbl)
    ax.axhline(380.0, color="#DC2626", ls=":", lw=1.2, label="400 kVA (380 kW)")
    ax.axhline(598.5, color="#7F1D1D", ls="-.", lw=1.1, label="630 kVA (598.5 kW)")
    ax.set_title("(B) Annualized 15-min Load Duration Curve (UC vs. SC)", loc="left")
    ax.set_xlabel("Annualized Duration (hours / year)")
    ax.set_ylabel("15-min Aggregate Depot Power (kW)")
    ax.set_xlim(0, 8760)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.1)

    # Panel (c): Stationary BESS Equivalent Sizing
    ax = axes[1, 0]
    b_sub = df_2c[df_2c["case"].isin([
        "F1_SC_d20_to_300_Indep",
        "F1_SC_d30_to_380_400kVA",
        "F1_UC_d20_to_598_630kVA",
        "F1_UC_d20_to_380_400kVA",
    ])].copy()
    x_labels = [
        "F1 SC (d=20)\n-> 300 kW\n(Wave Sync)",
        "F1 SC (d=30)\n-> 380 kW\n(10m Dwell)",
        "F1 UC\n-> 598.5 kW\n(630 kVA)",
        "F1 UC\n-> 380 kW\n(400 kVA)",
    ]
    x = np.arange(len(b_sub))
    w = 0.36
    bars1 = ax.bar(x - w / 2, b_sub["posthoc_E_rated_95_kwh"], w, color=COL_SYNC_SC, label="Rated Energy $E_{BESS}$ (kWh, 80% DoD)")
    ax.set_ylabel("Stationary BESS Rated Energy (kWh)")
    ax_b = ax.twinx()
    bars2 = ax_b.bar(x + w / 2, b_sub["posthoc_P_bess_95_kw"], w, color=COL_AMBER, alpha=0.88, label="BESS Inverter $P_{BESS}$ (kW, right)")
    ax_b.set_ylabel("Stationary BESS Power Rating (kW)", color=COL_AMBER)
    ax_b.tick_params(axis="y", colors=COL_AMBER)
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 10, f"{h:.0f}", ha="center", va="bottom", fontsize=7.4, color=COL_SYNC_SC, fontweight="bold")
    for bar in bars2:
        h = bar.get_height()
        ax_b.text(bar.get_x() + bar.get_width() / 2, h + 6, f"{h:.0f}", ha="center", va="bottom", fontsize=7.4, color="#B45309", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=7.6)
    ax.set_ylim(0, 585)
    ax_b.set_ylim(0, 345)
    ax.set_title("(C) Equivalent Stationary BESS Sizing (95% Reliability)", loc="left")
    ax.grid(True, axis="y")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_b.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)

    # Panel (d): Multi-Depot MV Feeder Complementarity (150 kW SC, WD/WE stratified + Exact overlap)
    ax = axes[1, 1]
    p1_sub = df_p1[(df_p1["charger_kw"] == 150.0) & (df_p1["policy"] == "SC") & (df_p1["pairing_mode"] == "WD_WE_Stratified_Full")].copy()
    order_b = ["SamePhase_F1_F3", "SamePhase_F1_F4", "SamePhase_F3_F4",
               "AntiPhase_F1_F5", "AntiPhase_F3_F5", "AntiPhase_F4_F5",
               "Hub_F1_F3_F4_F5", "Hub_All_5_Fleets"]
    p1_sub = p1_sub.set_index("bundle").loc[order_b].reset_index()
    short_lbls = ["F1+F3\n(Same)", "F1+F4\n(Same)", "F3+F4\n(Same)",
                  "F1+F5\n(Anti)", "F3+F5\n(Anti)", "F4+F5\n(Anti)",
                  "F1+3+4+5\n(40 veh)", "All 5\n(45 veh)"]
    bar_cols = [COL_DES_ST_SC]*3 + [COL_CWEPT]*3 + [COL_SYNC_SC]*2
    xx = np.arange(len(p1_sub))
    bars = ax.bar(xx, p1_sub["Diversity_gain_pct"], 0.62, color=bar_cols, edgecolor="#1E293B", lw=0.7)
    for bar, (_, r) in zip(bars, p1_sub.iterrows()):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}%\n(-{r['Peak_saved_kw']:.0f} kW)",
                ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax.set_xticks(xx)
    ax.set_xticklabels(short_lbls, fontsize=7.2)
    ax.set_ylim(0, max(p1_sub["Diversity_gain_pct"]) * 1.25)
    ax.set_title("(D) MV Feeder Aggregation: Same-Phase vs. Anti-Phase Depots", loc="left")
    ax.set_ylabel("Substation Peak Diversity Gain (%)")
    ax.grid(True, axis="y")

    save_fig(fig, out_fig_dir, "Fig8_Risk_LDC_BESS_Feeder")


# =============================================================================
# Report Writer
# =============================================================================
def df_to_md(df):
    return df.to_markdown(index=False, floatfmt=".2f")


def write_report(df_1a, df_1b, df_1c, df_1d, df_2b, df_2c, df_p1, df_p21, df_p22, out_tab_dir):
    rep = []
    rep.append("# Stage 1 Enhanced P0–P2 Empirical Report (DT-CARGO v2 Real Data)\n")
    rep.append("## P0-1A. Fine-Grained Dwell-Overhead Sweep (`delta_prep`)\n")
    rep.append(df_to_md(df_1a) + "\n")
    rep.append("## P0-1B. Positive Active Dispatch Staggering (`Delta_stag`)\n")
    rep.append(df_to_md(df_1b) + "\n")
    rep.append("## P0-1C. Battery Scaling & Depot Load Reflow (`B_cap`)\n")
    rep.append(df_to_md(df_1c) + "\n")
    rep.append("## P0-1D. Full Charger Power Spectrum (`P_port`)\n")
    rep.append(df_to_md(df_1d) + "\n")
    rep.append("## P0-2B. Annualized 15-min Load Duration Curve (LDC)\n")
    rep.append(df_to_md(df_2b) + "\n")
    rep.append("## P0-2C. Equivalent Stationary BESS Sizing (Post-Hoc & Joint SC+BESS)\n")
    rep.append(df_to_md(df_2c) + "\n")
    rep.append("## P1. MV Substation Multi-Depot Feeder Complementarity (Local-Clock Aligned)\n")
    rep.append(df_to_md(df_p1) + "\n")
    rep.append("## P2-1. Algorithm 3 Certificate Audit (All 616,954 SC Evaluations)\n")
    rep.append(df_to_md(df_p21) + "\n")
    rep.append("## P2-2. Complete 90% Reliability & Half-Port Dual-Regime Comparison\n")
    rep.append(df_to_md(df_p22) + "\n")
    out_p = os.path.join(out_tab_dir, "ENHANCED_P0_P2_REPORT.md")
    with open(out_p, "w", encoding="utf-8") as f:
        f.write("\n".join(rep))
    print(f"\n[s07] Wrote comprehensive report -> {out_p}")


def main():
    t_start = time.perf_counter()
    with open(os.path.join(ROOT_DIR, "configs", "baseline.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    dp_dir = os.path.join(ROOT_DIR, "data_processed")
    out_tab_dir = os.path.join(ROOT_DIR, "outputs", "tables")
    out_fig_dir = os.path.join(ROOT_DIR, "outputs", "figures")
    os.makedirs(out_tab_dir, exist_ok=True)
    os.makedirs(out_fig_dir, exist_ok=True)

    with open(os.path.join(dp_dir, "s01_audit_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    blocks_df = pd.read_parquet(os.path.join(dp_dir, "op_day_blocks.parquet"))
    ae_df = pd.read_parquet(os.path.join(dp_dir, "arrival_events.parquet"))
    cd_df = pd.read_parquet(os.path.join(dp_dir, "common_panel_days.parquet"))
    npz = np.load(os.path.join(dp_dir, "s02_tensors_and_perms.npz"))
    st_df = pd.read_parquet(os.path.join(dp_dir, "scen_thresholds.parquet"))
    fs_df = pd.read_csv(os.path.join(out_tab_dir, "frontier_summary.csv"))

    common_days_map = {}
    raw_E_map = {}
    raw_A20_map = {}
    for fid in [1, 2, 3, 4, 5]:
        vids = meta["panel_summary"][str(fid)]["balanced_vehicles"]
        days = sorted(cd_df[cd_df["fleet_id"] == fid]["op_day"].tolist())
        common_days_map[fid] = days
        raw_E_map[fid] = extract_e_raw_tensor(blocks_df, fid, vids, days)
        raw_A20_map[fid] = reconstruct_alpha_for_delta(ae_df, fid, vids, days, 20.0)
        # Assert exact match to op_day_blocks alpha_20
        sub_b = blocks_df[(blocks_df["fleet_id"] == fid) & (blocks_df["vehicle_id"].isin(vids)) & (blocks_df["op_day"].isin(days))]
        vmap = {int(v): i for i, v in enumerate(vids)}
        dmap = {int(d): j for j, d in enumerate(days)}
        ref = np.zeros_like(raw_A20_map[fid])
        for r in sub_b.itertuples(index=False):
            ref[vmap[int(r.vehicle_id)], dmap[int(r.op_day)], :] = np.asarray(r.alpha_20, dtype=np.float64)
        err = float(np.max(np.abs(raw_A20_map[fid] - ref)))
        assert err < 1e-6, f"alpha_20 reconstruction mismatch on F{fid}: {err}"
    print("[Verify] alpha_20 exact reconstruction assertion PASSED across F1-F5 (<1e-6).")

    df_1a = run_p0_1a(ae_df, raw_E_map, meta, common_days_map, cfg, out_tab_dir)
    df_1b = run_p0_1b(npz, cfg, out_tab_dir)
    df_1c = run_p0_1c(raw_E_map, raw_A20_map, npz, st_df, cfg, out_tab_dir)
    df_1d = run_p0_1d(raw_E_map, raw_A20_map, npz, st_df, cfg, out_tab_dir)
    df_2a = run_p0_2a(st_df, out_tab_dir)

    traces = collect_all_sync_traces(npz, cfg)
    df_2b = run_p0_2b(traces, out_tab_dir)
    df_2c = run_p0_2c(traces, raw_E_map, ae_df, meta, common_days_map, cfg, out_tab_dir)
    df_p1 = run_p1(traces, blocks_df, common_days_map, meta, out_tab_dir)
    df_p21, df_p22 = run_p2(st_df, fs_df, out_tab_dir)

    make_fig7(df_1a, df_1b, df_1c, df_1d, out_fig_dir)
    make_fig8(df_2a, traces, df_2c, df_p1, out_fig_dir)
    write_report(df_1a, df_1b, df_1c, df_1d, df_2b, df_2c, df_p1, df_p21, df_p22, out_tab_dir)

    print(f"\n[s07] ALL Stage 1 P0-P2 modules finished cleanly in {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
