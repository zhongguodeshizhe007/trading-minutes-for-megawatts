# -*- coding: utf-8 -*-
"""
s02_counterfactual_sync.py (V13 Upgraded Edition)
Implements Algorithm 2 of V13:
  - Focuses on Primary High-Quality Continuous Fleets F1-F5 (F6 audited & transparently excluded)
  - Periodic Steady-State Hybrid Depot + Minimal En-Route Projection (Lemma 1 Periodic)
    at both 150 kW (fast/multi-shift depot) and 50 kW (overnight slow depot) regimes
  - Dual-Layer Marginally Matched Counterfactuals (R = 30 uniform matched replications):
      (1) Desync-Strat: within-stratum (Season x WD/WE) bijection -> isolates Same-Day Wave Sync
      (2) Desync-Indep: unstratified bijection -> isolates Total Sync (Calendar Rhythm + Same-Day Waves)
  - Exact Proposition 1 numerical conservation assertions (slot means & W_1 < 1e-9)
"""

import os
import json
import time
import numpy as np
import pandas as pd
import yaml
from paths import DEFAULT_CFG_PATH, resolve_project_root, resolve_raw_data_dir
from scipy.stats import wasserstein_distance


def lemma1_periodic_check(e_vec, a_vec, B_cap=600.0, soc_min=0.15, soc_max=0.95, P_max=150.0, eta_c=0.92, dt_h=0.25):
    """
    Exact O(2T) Periodic Steady-State Feasibility Check (Lemma 1 Periodic):
    A vehicle-day admits B_{t} in [B_min, B_max] and B_T >= B_0 for some B_0 in [B_min, B_max]
    under unlimited shared depot resources iff 2-cycle greedy upper envelope stays >= B_min and closes >= b1.
    """
    B_min = soc_min * B_cap
    B_max = soc_max * B_cap
    if eta_c * P_max * dt_h * float(np.sum(a_vec)) < float(np.sum(e_vec)) - 1e-6:
        return False
    B = B_max
    for t in range(len(e_vec)):
        B = min(B_max, B - e_vec[t] + eta_c * P_max * a_vec[t] * dt_h)
        if B < B_min - 1e-6:
            return False
    b1 = B
    for t in range(len(e_vec)):
        B = min(B_max, B - e_vec[t] + eta_c * P_max * a_vec[t] * dt_h)
        if B < B_min - 1e-6:
            return False
    return bool(B >= b1 - 1e-6)


def project_depot_demand_with_min_enroute(e_vec, a_vec, B_cap=600.0, soc_min=0.15, soc_max=0.95,
                                          P_max=150.0, eta_c=0.92, dt_h=0.25):
    """
    Single-Vehicle Hybrid Depot + Minimal En-Route Projection (applied BEFORE permutation):
      - If no depot visit (sum(a_vec) == 0): truck is away on multi-day tour -> (0, 0), enroute = sum(e_vec).
      - If pure depot periodic feasible (Lemma 1 Periodic PASS): ZERO modification (enroute = 0.0)!
      - If truck visits depot but total energy exceeds single-battery usable capacity or short dwell:
        injects exact minimal en-route top-up so truck still draws its full feasible depot recharge
        instead of unrealistically zeroing out heavy weekdays.
    Returns: (e_depot[T], a_depot[T], enroute_kwh, is_pure_depot_bool)
    """
    T = len(e_vec)
    e = np.asarray(e_vec, dtype=np.float64).copy()
    a = np.asarray(a_vec, dtype=np.float64).copy()
    e_raw_tot = float(np.sum(e))
    max_depot_e = eta_c * P_max * dt_h * float(np.sum(a))

    if max_depot_e <= 1e-6:
        return np.zeros(T, dtype=np.float64), np.zeros(T, dtype=np.float64), e_raw_tot, (e_raw_tot <= 1e-6)

    if lemma1_periodic_check(e, a, B_cap, soc_min, soc_max, P_max, eta_c, dt_h):
        return e, a, 0.0, True

    B_min = soc_min * B_cap
    B_max = soc_max * B_cap

    # Cap total depot energy to max deliverable during available dwell
    if e_raw_tot > max_depot_e:
        e *= (max_depot_e / e_raw_tot)

    # Iterative 2-cycle periodic greedy en-route top-up whenever SOC dips below B_min
    for _ in range(3):
        B = B_max
        for t in range(T):
            B_next = B - e[t] + eta_c * P_max * a[t] * dt_h
            if B_next < B_min:
                shortfall = B_min - B_next
                if e[t] > 0:
                    e[t] -= min(e[t], shortfall)
                B = B_min
            else:
                B = min(B_max, B_next)
        b_start = B
        for t in range(T):
            B_next = B - e[t] + eta_c * P_max * a[t] * dt_h
            if B_next < B_min:
                shortfall = B_min - B_next
                if e[t] > 0:
                    e[t] -= min(e[t], shortfall)
                B = B_min
            else:
                B = min(B_max, B_next)
        if B < b_start - 1e-6:
            tot_cur = float(np.sum(e))
            if tot_cur > 1e-6:
                deficit = (b_start - B) + 1e-5
                e *= max(0.0, (tot_cur - deficit) / tot_cur)
        if lemma1_periodic_check(e, a, B_cap, soc_min, soc_max, P_max, eta_c, dt_h):
            break

    # Final safety guard (numerical rounding)
    if not lemma1_periodic_check(e, a, B_cap, soc_min, soc_max, P_max, eta_c, dt_h):
        e *= 0.995
    enr_kwh = max(0.0, e_raw_tot - float(np.sum(e)))
    return e, a, enr_kwh, False


def build_strata(op_days_df, min_stratum_days=5):
    s = op_days_df["stratum_h"].copy()
    vc = s.value_counts()
    if (vc < min_stratum_days).any():
        dates = pd.to_datetime(op_days_df["op_date"])
        half = dates.dt.year.astype(str) + "H" + ((dates.dt.month > 6).astype(int) + 1).astype(str)
        wd_lbl = np.where(op_days_df["is_weekday"] == 1, "WD", "WE")
        s2 = half + "_" + wd_lbl
        if (s2.value_counts() < min_stratum_days).any():
            return pd.Series(wd_lbl, index=op_days_df.index).values, "WD_WE_fallback"
        return s2.values, "HalfYear_WD_WE"
    return s.values, "Quarter_WD_WE"


def build_fleet_tensors_periodic(blocks_df, fleet_id, balanced_vids, common_days,
                                 alpha_col="alpha_20", P_max=150.0, B_cap=600.0,
                                 soc_min=0.15, soc_max=0.95, eta_c=0.92, dt_h=0.25,
                                 kappa=1.0, T=96):
    """
    Constructs aligned periodic-feasible depot tensors using Hybrid Depot + Minimal En-Route Projection.
    """
    sub = blocks_df[
        (blocks_df["fleet_id"] == fleet_id)
        & (blocks_df["vehicle_id"].isin(balanced_vids))
        & (blocks_df["op_day"].isin(common_days))
    ].copy()

    vid_to_idx = {int(v): i for i, v in enumerate(balanced_vids)}
    day_to_idx = {int(d): j for j, d in enumerate(common_days)}
    M_f = len(balanced_vids)
    D_f = len(common_days)

    E_ten = np.zeros((M_f, D_f, T), dtype=np.float64)
    A_ten = np.zeros((M_f, D_f, T), dtype=np.float64)
    Pure_mat = np.zeros((M_f, D_f), dtype=bool)
    Visit_mat = np.zeros((M_f, D_f), dtype=bool)
    raw_E_tot = 0.0
    enr_E_tot = 0.0

    for row in sub.itertuples(index=False):
        i = vid_to_idx[int(row.vehicle_id)]
        j = day_to_idx[int(row.op_day)]
        ev = np.asarray(row.e_vec, dtype=np.float64) * kappa
        av = np.asarray(getattr(row, alpha_col), dtype=np.float64)
        raw_E_tot += float(np.sum(ev))
        if np.sum(av) > 1e-6:
            Visit_mat[i, j] = True
        ep, ap, enr, is_pure = project_depot_demand_with_min_enroute(
            ev, av, B_cap=B_cap, soc_min=soc_min, soc_max=soc_max,
            P_max=P_max, eta_c=eta_c, dt_h=dt_h
        )
        E_ten[i, j, :] = ep
        A_ten[i, j, :] = ap
        Pure_mat[i, j] = is_pure
        enr_E_tot += enr

    day_meta = (
        sub.drop_duplicates("op_day")
        .set_index("op_day")
        .loc[common_days, ["op_date", "iso_year", "iso_week", "weekday", "is_weekday", "stratum_h"]]
        .reset_index()
    )
    stats = {
        "raw_E_total_kwh": raw_E_tot,
        "depot_E_total_kwh": raw_E_tot - enr_E_tot,
        "enroute_E_total_kwh": enr_E_tot,
        "depot_energy_share": (raw_E_tot - enr_E_tot) / max(1e-6, raw_E_tot),
        "pure_depot_day_rate": float(np.mean(Pure_mat)),
        "depot_visit_day_rate": float(np.mean(Visit_mat)),
    }
    return E_ten, A_ten, Pure_mat, Visit_mat, day_meta, stats


def generate_stratified_permutations(strata_arr, M_f, R_reps, rng):
    D_f = len(strata_arr)
    perm_idx = np.empty((R_reps, M_f, D_f), dtype=np.int32)
    unique_strata = np.unique(strata_arr)
    stratum_positions = {h: np.where(strata_arr == h)[0] for h in unique_strata}
    for r in range(R_reps):
        for i in range(M_f):
            p = np.arange(D_f, dtype=np.int32)
            for h, pos in stratum_positions.items():
                p[pos] = rng.permutation(pos).astype(np.int32)
            perm_idx[r, i, :] = p
    return perm_idx


def verify_proposition1(E_ten, A_ten, perm_idx, strata_arr):
    R_reps, M_f, D_f = perm_idx.shape
    max_e_mean_err = 0.0
    max_a_mean_err = 0.0
    max_w1_E = 0.0
    max_w1_W = 0.0

    unique_strata = np.unique(strata_arr)
    E_day_sync = np.sum(E_ten, axis=2)
    W_day_sync = np.sum(A_ten, axis=2)

    for h in unique_strata:
        pos = np.where(strata_arr == h)[0]
        sync_e_mean = np.mean(np.sum(E_ten[:, pos, :], axis=0), axis=0)
        sync_a_mean = np.mean(np.sum(A_ten[:, pos, :], axis=0), axis=0)
        for r in range(R_reps):
            des_e_sum = np.zeros_like(E_ten[0, pos, :])
            des_a_sum = np.zeros_like(A_ten[0, pos, :])
            for i in range(M_f):
                idx_i = perm_idx[r, i, pos]
                des_e_sum += E_ten[i, idx_i, :]
                des_a_sum += A_ten[i, idx_i, :]
            max_e_mean_err = max(max_e_mean_err, float(np.max(np.abs(np.mean(des_e_sum, axis=0) - sync_e_mean))))
            max_a_mean_err = max(max_a_mean_err, float(np.max(np.abs(np.mean(des_a_sum, axis=0) - sync_a_mean))))

    for i in range(M_f):
        des_E_i = E_day_sync[i, perm_idx[:, i, :].ravel()]
        des_W_i = W_day_sync[i, perm_idx[:, i, :].ravel()]
        max_w1_E = max(max_w1_E, float(wasserstein_distance(E_day_sync[i], des_E_i)))
        max_w1_W = max(max_w1_W, float(wasserstein_distance(W_day_sync[i], des_W_i)))

    assert max_e_mean_err < 1e-9, f"Prop 1 energy mean violation: {max_e_mean_err}"
    assert max_a_mean_err < 1e-9, f"Prop 1 alpha mean violation: {max_a_mean_err}"
    assert max_w1_E < 1e-9, f"Prop 1 W1(E) violation: {max_w1_E}"
    assert max_w1_W < 1e-9, f"Prop 1 W1(W) violation: {max_w1_W}"

    return {
        "max_slot_energy_mean_err": max_e_mean_err,
        "max_slot_alpha_mean_err": max_a_mean_err,
        "max_w1_E_kwh": max_w1_E,
        "max_w1_W_slots": max_w1_W,
        "passed": True,
    }


def compute_sync_diagnostics(E_ten, A_ten, perm_strat, perm_indep, arrivals_f, balanced_vids, common_days, cfg):
    dt_h = cfg["time"]["dt_hours"]
    R_reps, M_f, D_f = perm_strat.shape
    T = E_ten.shape[2]
    beta = cfg["counterfactual"]["tail_beta"]

    a_bin = (A_ten > 1e-9).astype(np.int32)
    O_sync = np.sum(a_bin, axis=0)
    E_day_v = np.sum(E_ten, axis=2)
    W_day_v = np.sum(A_ten, axis=2) * dt_h
    E_fleet_sync = np.sum(E_day_v, axis=0)

    H_mat = np.zeros((M_f, D_f), dtype=np.int32)
    for i in range(M_f):
        act = E_day_v[i] > 1e-3
        if np.sum(act) >= 5:
            qE = np.quantile(E_day_v[i, act], 1.0 - beta)
            qW = np.quantile(W_day_v[i, act], beta)
            H_mat[i] = ((E_day_v[i] >= qE) & (W_day_v[i] <= qW) & act).astype(np.int32)
    K_sync = np.sum(H_mat, axis=0)

    vid_to_idx = {int(v): i for i, v in enumerate(balanced_vids)}
    day_to_idx = {int(d): j for j, d in enumerate(common_days)}
    arr_slot = np.zeros((M_f, D_f, T), dtype=np.int32)
    sub_arr = arrivals_f[arrivals_f["vehicle_id"].isin(balanced_vids) & arrivals_f["op_day"].isin(common_days)]
    for row in sub_arr.itertuples(index=False):
        i = vid_to_idx[int(row.vehicle_id)]
        j = day_to_idx[int(row.op_day)]
        sl = int(np.clip(np.floor(row.arr_sec / (dt_h * 3600.0)), 0, T - 1))
        arr_slot[i, j, sl] += 1

    def roll_peak(a_f, w_min):
        k_slots = max(1, int(round(w_min / (dt_h * 60.0))))
        cs = np.cumsum(np.pad(a_f, ((0, 0), (1, 0))), axis=1)
        return np.max(cs[:, k_slots:] - cs[:, :-k_slots], axis=1)

    C30_sync = roll_peak(np.sum(arr_slot, axis=0), 30)

    def eval_perm_stats(perm):
        E_list, K_list, C30_list = [], [], []
        for r in range(perm.shape[0]):
            Ed = np.zeros(D_f)
            Kd = np.zeros(D_f, dtype=np.int32)
            Ad = np.zeros((D_f, T), dtype=np.int32)
            for i in range(M_f):
                p = perm[r, i]
                Ed += E_day_v[i, p]
                Kd += H_mat[i, p]
                Ad += arr_slot[i, p, :]
            E_list.append(Ed)
            K_list.append(Kd)
            C30_list.append(roll_peak(Ad, 30))
        return np.concatenate(E_list), np.concatenate(K_list), np.concatenate(C30_list)

    E_des_strat, K_des_strat, C30_des_strat = eval_perm_stats(perm_strat)
    E_des_indep, K_des_indep, C30_des_indep = eval_perm_stats(perm_indep)

    stds = np.std(E_day_v, axis=1)
    good_v = stds > 1e-6
    mean_pair_corr = float(np.nanmean(np.corrcoef(E_day_v[good_v])[np.triu_indices(np.sum(good_v), k=1)])) if np.sum(good_v) >= 2 else 0.0

    var_s = float(np.var(E_fleet_sync, ddof=1))
    var_ds = float(np.var(E_des_strat, ddof=1))
    var_di = float(np.var(E_des_indep, ddof=1))

    diag = {
        "M_f": int(M_f),
        "D_f": int(D_f),
        "mean_pairwise_daily_E_corr": mean_pair_corr,
        "fleet_E_mean_sync": float(np.mean(E_fleet_sync)),
        "fleet_E_p95_sync": float(np.quantile(E_fleet_sync, 0.95)),
        "fleet_E_p95_desync_strat": float(np.quantile(E_des_strat, 0.95)),
        "fleet_E_p95_desync_indep": float(np.quantile(E_des_indep, 0.95)),
        "var_ratio_vs_strat": var_s / max(1e-9, var_ds),
        "var_ratio_vs_indep": var_s / max(1e-9, var_di),
        "C_30m_p95_sync": float(np.quantile(C30_sync, 0.95)),
        "C_30m_p95_desync_strat": float(np.quantile(C30_des_strat, 0.95)),
        "C_30m_p95_desync_indep": float(np.quantile(C30_des_indep, 0.95)),
        "Pr_K_ge_2_sync": float(np.mean(K_sync >= 2)),
        "Pr_K_ge_2_desync_strat": float(np.mean(K_des_strat >= 2)),
        "Pr_K_ge_2_desync_indep": float(np.mean(K_des_indep >= 2)),
        "DeltaTail_2_strat": float(np.mean(K_sync >= 2) - np.mean(K_des_strat >= 2)),
        "DeltaTail_2_indep": float(np.mean(K_sync >= 2) - np.mean(K_des_indep >= 2)),
    }
    pcache = {
        "E_fleet_sync": E_fleet_sync,
        "E_fleet_desync_strat": E_des_strat,
        "E_fleet_desync_indep": E_des_indep,
        "O_sync_slot_mean": np.mean(O_sync, axis=0),
        "C_30m_sync": C30_sync,
        "C_30m_desync_strat": C30_des_strat,
        "C_30m_desync_indep": C30_des_indep,
        "K_sync": K_sync,
        "K_desync_strat": K_des_strat,
        "K_desync_indep": K_des_indep,
    }
    return diag, pcache


def run_s02(cfg_path):
    t0 = time.time()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proj_root = resolve_project_root(cfg)
    proc_dir = os.path.join(proj_root, "data_processed")
    blocks_df = pd.read_parquet(os.path.join(proc_dir, "op_day_blocks.parquet"))
    arrivals_df = pd.read_parquet(os.path.join(proc_dir, "arrival_events.parquet"))
    panel_days_df = pd.read_parquet(os.path.join(proc_dir, "common_panel_days.parquet"))
    with open(os.path.join(proc_dir, "s01_audit_meta.json"), "r", encoding="utf-8") as f:
        s01_meta = json.load(f)

    rng = np.random.default_rng(cfg["seed"])
    R_reps = cfg["counterfactual"]["R_reps"]
    T = cfg["time"]["T_slots"]
    cb = cfg["battery_and_charger"]
    primary_fids = cfg["primary_fleets"]

    all_diag = {}
    all_prop1 = {}
    all_depot_stats = {}
    perm_store = {}
    plot_cache = {}

    for fid in primary_fids:
        pinfo = s01_meta["panel_summary"][str(fid)]
        bal_vids = pinfo["balanced_vehicles"]
        common_days = sorted(panel_days_df[panel_days_df["fleet_id"] == fid]["op_day"].tolist())

        # Build BOTH 150 kW (primary fast/multi-shift) AND 50 kW (standard overnight) periodic hybrid tensors
        E_150, A_150, Pure_150, Vis_150, day_meta, st_150 = build_fleet_tensors_periodic(
            blocks_df, fid, bal_vids, common_days, alpha_col="alpha_20",
            P_max=cb["P_port_kw"], B_cap=cb["B_cap_kwh"], soc_min=cb["soc_min"], soc_max=cb["soc_max"],
            eta_c=cb["eta_c"], dt_h=cfg["time"]["dt_hours"], kappa=1.0, T=T
        )
        E_50, A_50, Pure_50, _, _, st_50 = build_fleet_tensors_periodic(
            blocks_df, fid, bal_vids, common_days, alpha_col="alpha_20",
            P_max=cb["P_port_slow_kw"], B_cap=cb["B_cap_kwh"], soc_min=cb["soc_min"], soc_max=cb["soc_max"],
            eta_c=cb["eta_c"], dt_h=cfg["time"]["dt_hours"], kappa=1.0, T=T
        )

        strata_arr, strat_mode = build_strata(day_meta, cfg["counterfactual"]["min_stratum_days"])
        strata_all = np.array(["ALL"] * len(common_days))

        perm_strat = generate_stratified_permutations(strata_arr, len(bal_vids), R_reps, rng)
        perm_indep = generate_stratified_permutations(strata_all, len(bal_vids), R_reps, rng)

        prop1_strat = verify_proposition1(E_150, A_150, perm_strat, strata_arr)
        prop1_indep = verify_proposition1(E_150, A_150, perm_indep, strata_all)
        prop1_strat["strat_mode"] = strat_mode
        prop1_strat["n_strata"] = int(len(np.unique(strata_arr)))
        prop1_strat["indep_max_e_err"] = prop1_indep["max_slot_energy_mean_err"]
        prop1_strat["indep_max_w1"] = prop1_indep["max_w1_E_kwh"]

        arr_f = arrivals_df[arrivals_df["fleet_id"] == fid]
        diag, pcache = compute_sync_diagnostics(E_150, A_150, perm_strat, perm_indep, arr_f, bal_vids, common_days, cfg)
        diag["strat_mode"] = strat_mode
        diag["depot_energy_share_150"] = st_150["depot_energy_share"]
        diag["depot_energy_share_50"] = st_50["depot_energy_share"]
        diag["pure_depot_day_rate_150"] = st_150["pure_depot_day_rate"]
        diag["pure_depot_day_rate_50"] = st_50["pure_depot_day_rate"]

        all_prop1[fid] = prop1_strat
        all_diag[fid] = diag
        all_depot_stats[fid] = {"P150": st_150, "P50": st_50}

        perm_store[f"perm_strat_f{fid}"] = perm_strat
        perm_store[f"perm_indep_f{fid}"] = perm_indep
        perm_store[f"strata_f{fid}"] = strata_arr
        perm_store[f"E150_f{fid}"] = E_150
        perm_store[f"A150_f{fid}"] = A_150
        perm_store[f"Pure150_f{fid}"] = Pure_150
        perm_store[f"E50_f{fid}"] = E_50
        perm_store[f"A50_f{fid}"] = A_50
        perm_store[f"days_f{fid}"] = np.array(common_days, dtype=np.int64)
        perm_store[f"weeks_f{fid}"] = (day_meta["iso_year"].values * 100 + day_meta["iso_week"].values).astype(np.int64)
        for k_p, v_p in pcache.items():
            plot_cache[f"f{fid}_{k_p}"] = v_p

        print(
            f"[s02-V13] F{fid} (M={diag['M_f']}, D={diag['D_f']}): "
            f"DepotE(150/50)={st_150['depot_energy_share']:.1%}/{st_50['depot_energy_share']:.1%} | "
            f"PureDay(150)={st_150['pure_depot_day_rate']:.1%} | "
            f"VarRatio(vsStrat/vsIndep)={diag['var_ratio_vs_strat']:.2f}x/{diag['var_ratio_vs_indep']:.2f}x | "
            f"r={diag['mean_pairwise_daily_E_corr']:+.3f} | "
            f"Prop1 err={prop1_strat['max_slot_energy_mean_err']:.1e}"
        )

    np.savez_compressed(os.path.join(proc_dir, "s02_tensors_and_perms.npz"), **perm_store)
    np.savez_compressed(os.path.join(proc_dir, "s02_plot_cache.npz"), **plot_cache)
    with open(os.path.join(proc_dir, "s02_sync_diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump({
            "prop1": all_prop1,
            "diagnostics": all_diag,
            "depot_stats": all_depot_stats,
            "runtime_sec": round(time.time() - t0, 2),
        }, f, indent=2)
    print(f"[s02-V13] Completed in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    cfg_p = DEFAULT_CFG_PATH
    run_s02(cfg_p)
