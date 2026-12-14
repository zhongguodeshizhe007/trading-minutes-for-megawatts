# -*- coding: utf-8 -*-
"""
s05_cwept_grid_stats.py (V13 Upgraded Edition)
Implements Algorithm 5 of V13 for Primary Continuous Fleets F1-F5 across BOTH 150 kW & 50 kW:
  - Part 1: Tightened Periodic CWEPT Power-Wall vs. Port-Wall bottleneck decomposition
            & representative top-decile peak-stress day traces (150 kW & 50 kW)
  - Part 2: Sub-fleet Coincidence Factor CF(n_v) & per-truck capacity scaling (F1 M=15, F3 M=9, F4 M=11)
            for Sync, Desync-Strat, and Desync-Indep under both UC and SC
  - Part 3: IEC MV transformer tier crossings & cost-ratio gamma=(c_N/c_G) optimal (G*, N*)
  - Part 4: 1000-resample paired fleet-week block Bootstrap 95% CIs (vs_strat & vs_indep) & n_eff
"""

import os
import json
import time
import math
import numpy as np
import pandas as pd
import yaml
from paths import DEFAULT_CFG_PATH, resolve_project_root, resolve_raw_data_dir
from joblib import Parallel, delayed

from s03_charging_engines import (
    cwept_scan_periodic_numba,
    solve_uc_periodic_numba,
    solve_sc_periodic_exact,
)
from s04_frontier_and_decomp import weighted_quantile


def compute_neff(series_vals, max_lag=14):
    """Effective independent sample size n_eff via Geyer initial positive autocorrelation sequence."""
    x = np.asarray(series_vals, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10 or np.std(x) < 1e-9:
        return float(n), 0.0
    xc = x - np.mean(x)
    denom = float(np.dot(xc, xc))
    L = min(max_lag, n // 4)
    rho_sum = 0.0
    rho1 = 0.0
    for lag in range(1, L + 1):
        rho = float(np.dot(xc[:-lag], xc[lag:]) / denom)
        if lag == 1:
            rho1 = rho
        if rho <= 0.0:
            break
        rho_sum += rho
    n_eff = n / (1.0 + 2.0 * rho_sum)
    return float(n_eff), float(rho1)


def transformer_tier_kva(G_kw, tiers, cos_phi=0.95):
    if not np.isfinite(G_kw):
        return np.nan
    req_kva = G_kw / cos_phi
    for s in sorted(tiers):
        if s >= req_kva - 1e-6:
            return float(s)
    return float(math.ceil(req_kva / 500.0) * 500.0)


def paired_week_bootstrap_v13(thresh_f, weeks_arr, N_val, eps, B_boot, rng):
    """
    Paired fleet-week block Bootstrap across BOTH counterfactual layers (desync_strat & desync_indep).
    """
    uniq_w = np.unique(weeks_arr)
    nw = len(uniq_w)
    week_to_days = {int(w): np.where(weeks_arr == w)[0] for w in uniq_w}
    D_f = len(weeks_arr)

    def get_arrays(pol):
        sub_s = thresh_f[(thresh_f["scen_type"] == "sync") & (thresh_f["policy_mu"] == pol) & (thresh_f["N"] == N_val)]
        sub_ds = thresh_f[(thresh_f["scen_type"] == "desync_strat") & (thresh_f["policy_mu"] == pol) & (thresh_f["N"] == N_val)]
        sub_di = thresh_f[(thresh_f["scen_type"] == "desync_indep") & (thresh_f["policy_mu"] == pol) & (thresh_f["N"] == N_val)]
        if len(sub_s) == 0 or len(sub_ds) == 0 or len(sub_di) == 0:
            return None, None, None
        s_vec = np.full(D_f, np.inf)
        s_vec[sub_s["day_idx"].values] = sub_s["g_star_kw"].values

        def to_mat(sub_d):
            reps = sorted(sub_d["rep_r"].unique())
            r_map = {r: idx for idx, r in enumerate(reps)}
            mat = np.full((len(reps), D_f), np.inf)
            for row in sub_d.itertuples(index=False):
                mat[r_map[row.rep_r], row.day_idx] = row.g_star_kw
            return mat

        return s_vec, to_mat(sub_ds), to_mat(sub_di)

    s_uc, ds_uc, di_uc = get_arrays("UC")
    s_sc, ds_sc, di_sc = get_arrays("SC")
    if s_sc is None:
        return {}

    q_target = 1.0 - eps
    dg_st_uc = np.empty(B_boot)
    dg_in_uc = np.empty(B_boot)
    dg_st_sc = np.empty(B_boot)
    dg_in_sc = np.empty(B_boot)
    dflex_b = np.empty(B_boot)

    for b in range(B_boot):
        draw_w = rng.choice(uniq_w, size=nw, replace=True)
        d_idx = np.concatenate([week_to_days[int(w)] for w in draw_w])
        wt_s = np.ones(len(d_idx)) / len(d_idx)

        gs_sc = weighted_quantile(s_sc[d_idx], wt_s, q_target)
        v_ds_sc = ds_sc[:, d_idx].ravel()
        v_di_sc = di_sc[:, d_idx].ravel()
        gds_sc = weighted_quantile(v_ds_sc, np.ones(len(v_ds_sc)) / len(v_ds_sc), q_target)
        gdi_sc = weighted_quantile(v_di_sc, np.ones(len(v_di_sc)) / len(v_di_sc), q_target)
        dg_st_sc[b] = gs_sc - gds_sc if (np.isfinite(gs_sc) and np.isfinite(gds_sc)) else np.nan
        dg_in_sc[b] = gs_sc - gdi_sc if (np.isfinite(gs_sc) and np.isfinite(gdi_sc)) else np.nan

        if s_uc is not None:
            gs_uc = weighted_quantile(s_uc[d_idx], wt_s, q_target)
            v_ds_uc = ds_uc[:, d_idx].ravel()
            v_di_uc = di_uc[:, d_idx].ravel()
            gds_uc = weighted_quantile(v_ds_uc, np.ones(len(v_ds_uc)) / len(v_ds_uc), q_target)
            gdi_uc = weighted_quantile(v_di_uc, np.ones(len(v_di_uc)) / len(v_di_uc), q_target)
            dg_st_uc[b] = gs_uc - gds_uc if (np.isfinite(gs_uc) and np.isfinite(gds_uc)) else np.nan
            dg_in_uc[b] = gs_uc - gdi_uc if (np.isfinite(gs_uc) and np.isfinite(gdi_uc)) else np.nan
            dflex_b[b] = gs_uc - gs_sc if (np.isfinite(gs_uc) and np.isfinite(gs_sc)) else np.nan
        else:
            dg_st_uc[b] = np.nan
            dg_in_uc[b] = np.nan
            dflex_b[b] = np.nan

    def ci_pair(arr):
        v = arr[np.isfinite(arr)]
        if len(v) < 20:
            return np.nan, np.nan
        return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))

    return {
        "ci_dg_strat_uc_lo": ci_pair(dg_st_uc)[0], "ci_dg_strat_uc_hi": ci_pair(dg_st_uc)[1],
        "ci_dg_indep_uc_lo": ci_pair(dg_in_uc)[0], "ci_dg_indep_uc_hi": ci_pair(dg_in_uc)[1],
        "ci_dg_strat_sc_lo": ci_pair(dg_st_sc)[0], "ci_dg_strat_sc_hi": ci_pair(dg_st_sc)[1],
        "ci_dg_indep_sc_lo": ci_pair(dg_in_sc)[0], "ci_dg_indep_sc_hi": ci_pair(dg_in_sc)[1],
        "ci_dflex_lo": ci_pair(dflex_b)[0], "ci_dflex_hi": ci_pair(dflex_b)[1],
    }


def compute_coincidence_scaling_v13(E_ten, A_ten, perm_strat, perm_indep, fid, charger_kw,
                                    B_min, B_max, P_max, eta_c, dt_h, n_draws=15, n_jobs=10):
    """
    Sub-fleet Coincidence Factor CF(n_v) & per-truck reliable capacity g_bar(n_v)
    for Sync, Desync-Strat, and Desync-Indep under both UC and SC (unlimited ports N = n_v).
    """
    M_f, D_f, T = E_ten.shape
    if M_f < 8:
        return pd.DataFrame()

    if M_f <= 10:
        nv_list = [2, 4, 6, 8, M_f]
    elif M_f <= 12:
        nv_list = [2, 4, 6, 8, 10, M_f]
    else:
        nv_list = [2, 4, 6, 8, 10, 12, 14, M_f]
    nv_list = sorted(set([v for v in nv_list if v <= M_f]))

    indiv_uc = np.zeros(M_f)
    indiv_sc = np.zeros(M_f)
    for i in range(M_f):
        gu_i = np.empty(D_f)
        gs_i = np.empty(D_f)
        for d in range(D_f):
            gu_i[d], _, _, _ = solve_uc_periodic_numba(E_ten[i:i+1, d, :], A_ten[i:i+1, d, :], 1, B_min, B_max, P_max, eta_c, dt_h)
            gs_i[d], _, _, _ = solve_sc_periodic_exact(E_ten[i:i+1, d, :], A_ten[i:i+1, d, :], 1, B_min, B_max, P_max, eta_c, dt_h)
        indiv_uc[i] = weighted_quantile(gu_i, np.ones(D_f), 0.95)
        indiv_sc[i] = weighted_quantile(gs_i, np.ones(D_f), 0.95)

    rng = np.random.default_rng(20261255 + fid * 10 + int(charger_kw))
    R_sub = min(10, perm_strat.shape[0])

    def eval_one_draw(nv, draw_idx, v_sub):
        sum_ind_uc = float(np.sum(indiv_uc[v_sub]))
        sum_ind_sc = float(np.sum(indiv_sc[v_sub]))

        s_uc = np.empty(D_f)
        s_sc = np.empty(D_f)
        for d in range(D_f):
            e_m = E_ten[v_sub, d, :]
            a_m = A_ten[v_sub, d, :]
            s_uc[d], _, _, _ = solve_uc_periodic_numba(e_m, a_m, nv, B_min, B_max, P_max, eta_c, dt_h)
            s_sc[d], _, _, _ = solve_sc_periodic_exact(e_m, a_m, nv, B_min, B_max, P_max, eta_c, dt_h)

        def run_perm(perm_arr):
            du = np.empty(R_sub * D_f)
            ds = np.empty(R_sub * D_f)
            k = 0
            for r in range(R_sub):
                for d in range(D_f):
                    e_m = np.empty((nv, T))
                    a_m = np.empty((nv, T))
                    for li, oi in enumerate(v_sub):
                        sd = perm_arr[r, oi, d]
                        e_m[li] = E_ten[oi, sd]
                        a_m[li] = A_ten[oi, sd]
                    du[k], _, _, _ = solve_uc_periodic_numba(e_m, a_m, nv, B_min, B_max, P_max, eta_c, dt_h)
                    ds[k], _, _, _ = solve_sc_periodic_exact(e_m, a_m, nv, B_min, B_max, P_max, eta_c, dt_h)
                    k += 1
            return weighted_quantile(du, np.ones(len(du)), 0.95), weighted_quantile(ds, np.ones(len(ds)), 0.95)

        G_s_uc = weighted_quantile(s_uc, np.ones(D_f), 0.95)
        G_s_sc = weighted_quantile(s_sc, np.ones(D_f), 0.95)
        G_ds_uc, G_ds_sc = run_perm(perm_strat)
        G_di_uc, G_di_sc = run_perm(perm_indep)

        return {
            "charger_kw": float(charger_kw), "fleet_id": fid, "n_v": nv, "draw": draw_idx,
            "G95_sync_UC": G_s_uc, "G95_desync_strat_UC": G_ds_uc, "G95_desync_indep_UC": G_di_uc,
            "G95_sync_SC": G_s_sc, "G95_desync_strat_SC": G_ds_sc, "G95_desync_indep_SC": G_di_sc,
            "CF_sync_UC": G_s_uc / sum_ind_uc if sum_ind_uc > 1e-6 else np.nan,
            "CF_desync_strat_UC": G_ds_uc / sum_ind_uc if sum_ind_uc > 1e-6 else np.nan,
            "CF_desync_indep_UC": G_di_uc / sum_ind_uc if sum_ind_uc > 1e-6 else np.nan,
            "CF_sync_SC": G_s_sc / sum_ind_sc if sum_ind_sc > 1e-6 else np.nan,
            "CF_desync_strat_SC": G_ds_sc / sum_ind_sc if sum_ind_sc > 1e-6 else np.nan,
            "CF_desync_indep_SC": G_di_sc / sum_ind_sc if sum_ind_sc > 1e-6 else np.nan,
            "g_per_veh_sync_UC": G_s_uc / nv,
            "g_per_veh_sync_SC": G_s_sc / nv,
            "g_per_veh_desync_strat_SC": G_ds_sc / nv,
            "g_per_veh_desync_indep_SC": G_di_sc / nv,
        }

    jobs = []
    for nv in nv_list:
        nd = 1 if nv == M_f else n_draws
        for dr in range(nd):
            v_sub = np.arange(M_f) if nv == M_f else np.sort(rng.choice(M_f, size=nv, replace=False))
            jobs.append((nv, dr, v_sub))

    res_list = Parallel(n_jobs=n_jobs)(delayed(eval_one_draw)(*j) for j in jobs)
    return pd.DataFrame(res_list)


def run_s05(cfg_path):
    t0 = time.time()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proj_root = resolve_project_root(cfg)
    proc_dir = os.path.join(proj_root, "data_processed")
    out_tbl_dir = os.path.join(proj_root, "outputs", "tables")

    thresh_df = pd.read_parquet(os.path.join(proc_dir, "scen_thresholds.parquet"))
    frontier_df = pd.read_csv(os.path.join(out_tbl_dir, "frontier_summary.csv"))
    with open(os.path.join(proc_dir, "s01_audit_meta.json"), "r", encoding="utf-8") as f:
        s01_meta = json.load(f)
    npz = np.load(os.path.join(proc_dir, "s02_tensors_and_perms.npz"))

    dt_h = cfg["time"]["dt_hours"]
    cb = cfg["battery_and_charger"]
    B_cap = cb["B_cap_kwh"]
    B_min = cb["soc_min"] * B_cap
    B_max = cb["soc_max"] * B_cap
    eta_c = cb["eta_c"]
    tiers = cfg["grid_and_economics"]["transformer_tiers_kva"]
    cos_phi = cfg["grid_and_economics"]["power_factor"]
    gamma_grid = cfg["grid_and_economics"]["gamma_grid_kw_per_port"]
    B_boot = cfg["grid_and_economics"]["bootstrap_B"]
    primary_fids = cfg["primary_fleets"]

    rng_boot = np.random.default_rng(cfg["seed"] + 777)

    boot_rows = []
    cwept_rows = []
    cost_rows = []
    rep_traces = {}

    for chg_kw, e_pref, a_pref in [
        (cb["P_port_kw"], "E150", "A150"),
        (cb["P_port_slow_kw"], "E50", "A50"),
    ]:
        P_max = min(chg_kw, cb["P_veh_kw"])
        chg_tag = f"{int(chg_kw)}"

        for fid in primary_fids:
            pinfo = s01_meta["panel_summary"][str(fid)]
            M_f = pinfo["M_f"]
            N_half = max(1, int(math.ceil(0.5 * M_f)))
            E_ten = npz[f"{e_pref}_f{fid}"]
            A_ten = npz[f"{a_pref}_f{fid}"]
            weeks_arr = npz[f"weeks_f{fid}"]
            days_arr = npz[f"days_f{fid}"]

            tf = thresh_df[(thresh_df["charger_kw"] == chg_kw) & (thresh_df["fleet_id"] == fid)]
            s_sc_full = tf[(tf["scen_type"] == "sync") & (tf["policy_mu"] == "SC") & (tf["N"] == M_f)].sort_values("day_idx")
            s_uc_full = tf[(tf["scen_type"] == "sync") & (tf["policy_mu"] == "UC") & (tf["N"] == M_f)].sort_values("day_idx")
            s_sc_half = tf[(tf["scen_type"] == "sync") & (tf["policy_mu"] == "SC") & (tf["N"] == N_half)].sort_values("day_idx")

            neff_sc, rho1_sc = compute_neff(s_sc_full["g_star_kw"].values)
            neff_uc, rho1_uc = compute_neff(s_uc_full["g_star_kw"].values)

            g_full = s_sc_full["g_star_kw"].values
            g_half = s_sc_half["g_star_kw"].values
            g_lb = s_sc_full["g_lb_cwept_kw"].values
            q90_cut = np.quantile(g_full[np.isfinite(g_full)], 0.90)
            top_mask = np.isfinite(g_full) & (g_full >= q90_cut)
            tight_vec = g_lb / np.maximum(1e-6, g_full)
            tightness = float(np.nanmean(tight_vec[top_mask]))
            port_pen_half = float(np.nanmean(np.where(np.isfinite(g_half[top_mask]), g_half[top_mask] - g_full[top_mask], np.nan)))

            cwept_rows.append({
                "charger_kw": float(chg_kw), "fleet_id": fid, "M_f": M_f, "N_half": N_half,
                "n_days": len(g_full), "n_eff_SC": neff_sc, "rho1_SC": rho1_sc,
                "n_eff_UC": neff_uc, "rho1_UC": rho1_uc,
                "top10_G_full_mean": float(np.mean(g_full[top_mask])),
                "top10_G_LB_mean": float(np.mean(g_lb[top_mask])),
                "top10_LB_tightness_ratio": tightness,
                "top10_port_wall_penalty_halfN_kw": port_pen_half,
            })

            # Pick objective representative P95-regime peak day: among top-15% peak-stress days with finite UC > SC
            # and high CWEPT tightness (>=0.90), select the day closest to P95(G_SC) with clear shaving & window width!
            g_uc_vec = s_uc_full["g_star_kw"].values
            q85_cut = np.quantile(g_full[np.isfinite(g_full)], 0.85)
            q95_val = np.quantile(g_full[np.isfinite(g_full)], 0.95)
            cand_mask = np.isfinite(g_full) & np.isfinite(g_uc_vec) & (g_full >= q85_cut) & (g_uc_vec > g_full + 20.0) & (tight_vec >= 0.90)
            cand_idx = np.where(cand_mask)[0]
            if len(cand_idx) == 0:
                cand_idx = np.where(top_mask)[0]
            win_len = (s_sc_full["crit_t2"].values - s_sc_full["crit_t1"].values + 1)
            # Score: proximity to exact P95 sizing day + preference for visible >= 1h window + strong shaving
            score_c = (
                -np.abs(g_full[cand_idx] - q95_val) / max(1.0, q95_val) * 3.0
                + np.minimum(win_len[cand_idx], 8) * 0.08
                + (g_uc_vec[cand_idx] - g_full[cand_idx]) / max(1.0, np.nanmax(g_uc_vec[cand_idx])) * 0.5
            )
            best_c = cand_idx[int(np.argmax(score_c))]
            d_rep = int(s_sc_full.iloc[best_c]["day_idx"])
            e_rep = E_ten[:, d_rep, :]
            a_rep = A_ten[:, d_rep, :]
            g_lb_r, n_lb_r, t1_r, t2_r = cwept_scan_periodic_numba(e_rep, a_rep, B_min, B_max, eta_c, P_max, dt_h)
            g_uc_r, p_uc_r, u_uc_r, b_uc_r = solve_uc_periodic_numba(e_rep, a_rep, M_f, B_min, B_max, P_max, eta_c, dt_h)
            g_sc_r, _, _, tr_sc_r = solve_sc_periodic_exact(e_rep, a_rep, M_f, B_min, B_max, P_max, eta_c, dt_h, return_trace=True)
            g_sc_h, _, _, tr_sc_h = solve_sc_periodic_exact(e_rep, a_rep, N_half, B_min, B_max, P_max, eta_c, dt_h, return_trace=True)

            key_p = f"c{chg_tag}_f{fid}"
            rep_traces[f"{key_p}_e"] = e_rep
            rep_traces[f"{key_p}_alpha"] = a_rep
            rep_traces[f"{key_p}_p_uc"] = p_uc_r
            rep_traces[f"{key_p}_u_uc"] = u_uc_r
            rep_traces[f"{key_p}_b_uc"] = b_uc_r
            if tr_sc_r is not None:
                rep_traces[f"{key_p}_p_sc"] = tr_sc_r["p_mat"]
                rep_traces[f"{key_p}_u_sc"] = tr_sc_r["u_mat"]
                rep_traces[f"{key_p}_b_sc"] = tr_sc_r["B_mat"]
            if tr_sc_h is not None:
                rep_traces[f"{key_p}_p_sc_half"] = tr_sc_h["p_mat"]
                rep_traces[f"{key_p}_u_sc_half"] = tr_sc_h["u_mat"]
            rep_traces[f"{key_p}_meta"] = np.array(
                [d_rep, days_arr[d_rep], g_uc_r, g_sc_r, g_sc_h, g_lb_r, t1_r, t2_r, M_f, N_half],
                dtype=np.float64,
            )

            # Paired Fleet-Week Bootstrap at M_f and N_half
            for eps in cfg["reliability"]["epsilons"]:
                for N_b in sorted(set([M_f, N_half])):
                    ci = paired_week_bootstrap_v13(tf, weeks_arr, N_b, eps, B_boot, rng_boot)
                    boot_rows.append({"charger_kw": float(chg_kw), "fleet_id": fid, "N": N_b, "eps": eps, **ci})

            # Cost-ratio gamma & IEC MV Transformer Tiers on 95% Frontier
            ff95 = frontier_df[(frontier_df["charger_kw"] == chg_kw) & (frontier_df["fleet_id"] == fid) & (frontier_df["eps"] == 0.05)].copy()
            r_full = ff95[ff95["N"] == M_f].iloc[0]
            str_s_uc = transformer_tier_kva(r_full["G_sync_UC"], tiers, cos_phi)
            str_di_uc = transformer_tier_kva(r_full["G_desync_indep_UC"], tiers, cos_phi)

            for gamma in gamma_grid:
                val_s = ff95[np.isfinite(ff95["G_sync_SC"])].copy()
                val_ds = ff95[np.isfinite(ff95["G_desync_strat_SC"])].copy()
                val_di = ff95[np.isfinite(ff95["G_desync_indep_SC"])].copy()
                if len(val_s) > 0 and len(val_di) > 0:
                    val_s["obj"] = val_s["G_sync_SC"] + gamma * val_s["N"]
                    val_ds["obj"] = val_ds["G_desync_strat_SC"] + gamma * val_ds["N"]
                    val_di["obj"] = val_di["G_desync_indep_SC"] + gamma * val_di["N"]
                    bs = val_s.loc[val_s["obj"].idxmin()]
                    bds = val_ds.loc[val_ds["obj"].idxmin()]
                    bdi = val_di.loc[val_di["obj"].idxmin()]
                    str_s_sc = transformer_tier_kva(bs["G_sync_SC"], tiers, cos_phi)
                    str_ds_sc = transformer_tier_kva(bds["G_desync_strat_SC"], tiers, cos_phi)
                    str_di_sc = transformer_tier_kva(bdi["G_desync_indep_SC"], tiers, cos_phi)
                    cost_rows.append({
                        "charger_kw": float(chg_kw), "fleet_id": fid, "M_f": M_f, "gamma_kw_per_port": gamma,
                        "G_opt_sync_SC": bs["G_sync_SC"], "N_opt_sync_SC": int(bs["N"]),
                        "G_opt_desync_strat_SC": bds["G_desync_strat_SC"], "N_opt_desync_strat_SC": int(bds["N"]),
                        "G_opt_desync_indep_SC": bdi["G_desync_indep_SC"], "N_opt_desync_indep_SC": int(bdi["N"]),
                        "G_full_sync_UC": r_full["G_sync_UC"], "G_full_desync_indep_UC": r_full["G_desync_indep_UC"],
                        "S_tr_sync_SC_kva": str_s_sc, "S_tr_desync_strat_SC_kva": str_ds_sc, "S_tr_desync_indep_SC_kva": str_di_sc,
                        "S_tr_sync_UC_kva": str_s_uc, "S_tr_desync_indep_UC_kva": str_di_uc,
                        "tier_jump_SC_vs_indep": int(str_s_sc > str_di_sc),
                        "tier_jump_UC_vs_indep": int(str_s_uc > str_di_uc),
                        "tier_saved_by_SC_kva": str_s_uc - str_s_sc if (np.isfinite(str_s_uc) and np.isfinite(str_s_sc)) else np.nan,
                    })

            print(
                f"[s05-V13] F{fid}@{chg_kw:.0f}kW: n_eff(SC/UC)={neff_sc:.1f}/{neff_uc:.1f} | "
                f"Top10 CWEPT tightness={tightness:.1%} | RepDay Tightness={100*g_lb_r/max(1e-6,g_sc_r):.1f}% "
                f"(UC={g_uc_r:.0f}, SC={g_sc_r:.0f}, LB={g_lb_r:.0f} kW)"
            )

    # Part 2: Sub-Fleet Coincidence Factor CF(n_v) Scaling on F1 (M=15), F3 (M=9), F4 (M=11) at BOTH 150 & 50 kW
    print("\n[s05-V13] Running Sub-Fleet Coincidence Factor CF(n_v) scaling (F1, F3, F4 x 150 & 50 kW) ...")
    cf_frames = []
    for chg_kw, e_pref, a_pref in [(cb["P_port_kw"], "E150", "A150"), (cb["P_port_slow_kw"], "E50", "A50")]:
        P_max = min(chg_kw, cb["P_veh_kw"])
        for fid in primary_fids:
            if s01_meta["panel_summary"][str(fid)]["M_f"] < 8:
                continue
            E_ten = npz[f"{e_pref}_f{fid}"]
            A_ten = npz[f"{a_pref}_f{fid}"]
            perm_s = npz[f"perm_strat_f{fid}"]
            perm_i = npz[f"perm_indep_f{fid}"]
            cf_f = compute_coincidence_scaling_v13(
                E_ten, A_ten, perm_s, perm_i, fid, chg_kw,
                B_min, B_max, P_max, eta_c, dt_h,
                n_draws=cfg["grid_and_economics"]["subfleet_draws"],
                n_jobs=cfg["solver"]["n_jobs"],
            )
            cf_frames.append(cf_f)
            agg = cf_f.groupby("n_v")[["CF_sync_UC", "CF_desync_indep_UC", "CF_sync_SC", "CF_desync_indep_SC"]].mean()
            print(
                f"  [CF F{fid}@{chg_kw:.0f}kW] n_v={agg.index.min()}->{agg.index.max()}: "
                f"UC(Sync/Indep)={agg['CF_sync_UC'].iloc[-1]:.3f}/{agg['CF_desync_indep_UC'].iloc[-1]:.3f} | "
                f"SC(Sync/Indep)={agg['CF_sync_SC'].iloc[-1]:.3f}/{agg['CF_desync_indep_SC'].iloc[-1]:.3f}"
            )

    cf_df = pd.concat(cf_frames, ignore_index=True) if cf_frames else pd.DataFrame()
    boot_df = pd.DataFrame(boot_rows)
    cwept_df = pd.DataFrame(cwept_rows)
    cost_df = pd.DataFrame(cost_rows)

    frontier_df["S_tr_sync_SC_kva"] = frontier_df["G_sync_SC"].apply(lambda g: transformer_tier_kva(g, tiers, cos_phi))
    frontier_df["S_tr_desync_strat_SC_kva"] = frontier_df["G_desync_strat_SC"].apply(lambda g: transformer_tier_kva(g, tiers, cos_phi))
    frontier_df["S_tr_desync_indep_SC_kva"] = frontier_df["G_desync_indep_SC"].apply(lambda g: transformer_tier_kva(g, tiers, cos_phi))
    frontier_df["S_tr_sync_UC_kva"] = frontier_df["G_sync_UC"].apply(lambda g: transformer_tier_kva(g, tiers, cos_phi))
    frontier_df["S_tr_desync_indep_UC_kva"] = frontier_df["G_desync_indep_UC"].apply(lambda g: transformer_tier_kva(g, tiers, cos_phi))

    frontier_merged = frontier_df.merge(boot_df, on=["charger_kw", "fleet_id", "N", "eps"], how="left")
    frontier_merged.to_csv(os.path.join(out_tbl_dir, "frontier_summary.csv"), index=False)
    boot_df.to_csv(os.path.join(out_tbl_dir, "bootstrap_ci.csv"), index=False)
    cwept_df.to_csv(os.path.join(out_tbl_dir, "cwept_bottleneck_summary.csv"), index=False)
    cost_df.to_csv(os.path.join(out_tbl_dir, "cost_ratio_transformer.csv"), index=False)
    cf_df.to_csv(os.path.join(out_tbl_dir, "coincidence_scaling.csv"), index=False)
    np.savez_compressed(os.path.join(proc_dir, "s05_rep_day_traces.npz"), **rep_traces)

    print(f"\n[s05-V13] Completed in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    cfg_p = DEFAULT_CFG_PATH
    run_s05(cfg_p)
