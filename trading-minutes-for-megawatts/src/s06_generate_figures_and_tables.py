# -*- coding: utf-8 -*-
"""
s06_generate_figures_and_tables.py (V13 Upgraded Publication Edition)
Generates ALL 6 Main Figures + Graphical Abstract (300 DPI PNG + Vector PDF)
and ALL Publication Tables (ALL_TABLES_V13.md + CSVs) strictly from verified DT-CARGO v2 V13 outputs.
Styled for Elsevier Energy publication standards with zero label/legend overlaps.
"""

import os
import json
import math
import numpy as np
import pandas as pd
import yaml
from paths import DEFAULT_CFG_PATH, resolve_project_root, resolve_raw_data_dir
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec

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
    "legend.fontsize": 7.8,
    "figure.titlesize": 11.4,
    "figure.titleweight": "bold",
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-Safe Publication Palette
COL_SYNC_UC = "#C0392B"       # Crimson Red
COL_DES_ST_UC = "#E67E22"     # Warm Orange
COL_DES_IN_UC = "#F5B041"     # Amber Gold
COL_SYNC_OC = "#7D3C98"       # Royal Purple
COL_SYNC_SC = "#1B4F72"       # Deep Navy Blue
COL_DES_ST_SC = "#2E86C1"     # Medium Sky Blue
COL_DES_IN_SC = "#7FB3D5"     # Light Steel Blue
COL_CWEPT = "#117A65"         # Emerald Teal
COL_AMBER = "#D97706"
COL_GRAY = "#64748B"


def save_fig(fig, out_dir, name):
    png_p = os.path.join(out_dir, f"{name}.png")
    pdf_p = os.path.join(out_dir, f"{name}.pdf")
    fig.savefig(png_p, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[s06-V13] Saved {name}.png & .pdf")


def draw_cwept_span(ax, t1, t2, T=96, color="#10B981", alpha=0.22, edge_col="#117A65", label=None):
    """Draws CWEPT critical window span, cleanly handling circular wrap-around when t2 >= T."""
    if t2 < T:
        ax.axvspan(t1 * 0.25, (t2 + 1) * 0.25, color=color, alpha=alpha, label=label)
        ax.axvline(t1 * 0.25, color=edge_col, ls="--", lw=1.3)
        ax.axvline((t2 + 1) * 0.25, color=edge_col, ls="--", lw=1.3)
    else:
        ax.axvspan(t1 * 0.25, T * 0.25, color=color, alpha=alpha, label=label)
        ax.axvspan(0.0, ((t2 % T) + 1) * 0.25, color=color, alpha=alpha)
        ax.axvline(t1 * 0.25, color=edge_col, ls="--", lw=1.3)
        ax.axvline(((t2 % T) + 1) * 0.25, color=edge_col, ls="--", lw=1.3)


def make_fig1(blocks_df, panel_days_df, s01_meta, npz, primary_fids, out_fig_dir):
    """Fig. 1: 6-Fleet Telemetry Audit (F1-F5 Included, F6 Transparently Excluded) & Primary Operational Archetypes."""
    all_fids = sorted(int(k) for k in s01_meta["panel_summary"].keys())
    fig = plt.figure(figsize=(15.5, 9.4))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.18, 1.0], hspace=0.40, wspace=0.28)

    gs_top = gs[0, :].subgridspec(2, 3, hspace=0.48, wspace=0.22)
    cmap_cov = matplotlib.colors.ListedColormap(["#E2E8F0", "#1D4ED8", "#F59E0B", "#FCA5A5"])

    for idx, fid in enumerate(all_fids):
        ax = fig.add_subplot(gs_top[idx // 3, idx % 3])
        pinfo = s01_meta["panel_summary"][str(fid)]
        vids = pinfo["balanced_vehicles"]
        days = sorted(panel_days_df[panel_days_df["fleet_id"] == fid]["op_day"].tolist())
        sub = blocks_df[(blocks_df["fleet_id"] == fid) & (blocks_df["vehicle_id"].isin(vids)) & (blocks_df["op_day"].isin(days))]

        mat = np.zeros((len(vids), len(days)), dtype=np.int8)
        vmap = {v: i for i, v in enumerate(vids)}
        dmap = {d: j for j, d in enumerate(days)}

        if fid in primary_fids:
            pure_mat = npz[f"Pure150_f{fid}"]
            E150 = npz[f"E150_f{fid}"]
            A150 = npz[f"A150_f{fid}"]
            for r in sub.itertuples(index=False):
                i, j = vmap[int(r.vehicle_id)], dmap[int(r.op_day)]
                e_raw = float(r.E_day_kwh)
                has_depot = np.sum(A150[i, j]) > 1e-6
                if e_raw <= 1.0:
                    mat[i, j] = 0  # Idle/Parked
                elif pure_mat[i, j]:
                    mat[i, j] = 1  # Pure Depot-Feasible
                elif has_depot and np.sum(E150[i, j]) > 1.0:
                    mat[i, j] = 2  # Hybrid Depot + Minimal En-Route
                else:
                    mat[i, j] = 3  # Away Multi-Day Tour
            ax.set_title(f"F{fid} [Primary]: M={len(vids)}, D={len(days)}d, t0={pinfo['t0_hour']:02d}:00", fontsize=8.8, color="#0F172A")
        else:
            for r in sub.itertuples(index=False):
                i, j = vmap[int(r.vehicle_id)], dmap[int(r.op_day)]
                if float(r.E_day_kwh) <= 1.0:
                    mat[i, j] = 0
                elif r.lemma1_feasible:
                    mat[i, j] = 1
                else:
                    mat[i, j] = 3
            ax.set_title(f"F{fid} [EXCLUDED]: D={len(days)}d sparse, 15-52 km gaps", fontsize=8.6, color="#B91C1C")
            for sp in ax.spines.values():
                sp.set_edgecolor("#DC2626")
                sp.set_linewidth(1.6)

        ax.imshow(mat, aspect="auto", cmap=cmap_cov, vmin=0, vmax=3, interpolation="nearest")
        ax.set_ylabel("Truck #", fontsize=8)
        if idx >= 3:
            ax.set_xlabel("Common Operational Day Index", fontsize=8)
        ax.tick_params(labelsize=7.5)

    patches = [
        mpatches.Patch(color="#1D4ED8", label="Pure Depot-Feasible (Periodic Lemma 1)"),
        mpatches.Patch(color="#F59E0B", label="Hybrid Depot + Min. En-Route Top-Up"),
        mpatches.Patch(color="#E2E8F0", label="Parked / Idle (0 kWh)"),
        mpatches.Patch(color="#FCA5A5", label="Away Multi-Day / Telemetry Gap"),
    ]
    fig.legend(handles=patches, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.995), fontsize=8.4)

    # Bottom Panel A: Active Daily Depot Energy (150 kW Periodic Hybrid) for F1-F5
    ax1 = fig.add_subplot(gs[1, 0])
    e_data = []
    for fid in primary_fids:
        ed = np.sum(npz[f"E150_f{fid}"], axis=2).ravel()
        e_data.append(ed[ed > 1.0])
    bp = ax1.boxplot(e_data, labels=[f"F{f}" for f in primary_fids], patch_artist=True, showfliers=False,
                     medianprops=dict(color="#111827", lw=1.6))
    for patch in bp["boxes"]:
        patch.set_facecolor("#93C5FD")
        patch.set_edgecolor("#1B4F72")
    ax1.axhline(480, color="#DC2626", ls="--", lw=1.1, label="Usable 600 kWh (80% DoD)")
    ax1.set_title("(A) Active Daily Depot Energy Demand (F1-F5)")
    ax1.set_ylabel("Daily Depot Battery Energy (kWh/truck)")
    ax1.set_ylim(0, 620)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper right", fontsize=7.6)

    # Bottom Panel B: Net Depot Dwell Window W_day (h)
    ax2 = fig.add_subplot(gs[1, 1])
    w_data = []
    for fid in primary_fids:
        ed = np.sum(npz[f"E150_f{fid}"], axis=2).ravel()
        wd = (np.sum(npz[f"A150_f{fid}"], axis=2) * 0.25).ravel()
        w_data.append(wd[ed > 1.0])
    bp2 = ax2.boxplot(w_data, labels=[f"F{f}" for f in primary_fids], patch_artist=True, showfliers=False,
                      medianprops=dict(color="#111827", lw=1.6))
    for patch in bp2["boxes"]:
        patch.set_facecolor("#A7F3D0")
        patch.set_edgecolor("#065F46")
    ax2.set_title("(B) Net Depot Dwell Window on Active Days (h)")
    ax2.set_ylabel("Available Charging Duration (h/day)")
    ax2.grid(True, axis="y")

    # Bottom Panel C: Normalized 24h Diurnal Parked Fraction (Local Europe/Berlin Clock)
    ax3 = fig.add_subplot(gs[1, 2])
    hours = np.arange(24)
    cols5 = [COL_SYNC_SC, "#2E86C1", COL_CWEPT, "#D35400", COL_SYNC_OC]
    for c, fid in zip(cols5, primary_fids):
        t0_h = s01_meta["panel_summary"][str(fid)]["t0_hour"]
        slot_mean = np.mean(npz[f"A150_f{fid}"] > 1e-9, axis=(0, 1))
        hr_clock = np.roll(slot_mean.reshape(24, 4).mean(axis=1), t0_h)
        lw = 2.4 if fid in (1, 5) else 1.7
        ls = "--" if fid == 5 else "-"
        lbl = f"F{fid} (t0={t0_h:02d}h)" + (" [Day-Chg]" if fid == 5 else "")
        ax3.plot(hours, hr_clock * 100.0, label=lbl, color=c, lw=lw, ls=ls)
    ax3.set_title("(C) Diurnal Depot Availability (Local Clock)")
    ax3.set_xlabel("Hour of Day (Europe/Berlin)")
    ax3.set_ylabel("Fleet Parked at Depot (%)")
    ax3.set_xticks(range(0, 24, 4))
    ax3.set_ylim(0, 105)
    ax3.grid(True)
    ax3.legend(ncol=1, fontsize=7.4, loc="lower left")

    fig.suptitle("Fig. 1. DT-CARGO v2 Telemetry Audit (F1-F5 Primary, F6 Excluded) & Multi-Fleet Operational Archetypes", y=1.03)
    save_fig(fig, out_fig_dir, "Fig1_Coverage_and_Operations")


def make_fig2(rep_traces, s01_meta, out_fig_dir):
    """Fig. 2: Unified Research Framework — Dual-Layer Counterfactual, Real F1 High-Tightness Day & 2x2 Matrix."""
    fig = plt.figure(figsize=(15.4, 6.2))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.18, 1.02], wspace=0.27)

    # Panel A: Dual-Layer Marginally Matched Counterfactual Concept
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.axis("off")
    ax0.set_xlim(0, 10)
    ax0.set_ylim(0, 10)
    ax0.set_title("(A) Dual-Layer Counterfactual (Prop. 1)", pad=8)

    ax0.text(0.4, 9.35, "Observed Synchronized Fleet (Sync)", fontweight="bold", fontsize=8.8, color=COL_SYNC_SC)
    day_cols = ["#1D4ED8", "#059669", "#D97706", "#DC2626", "#7C3AED"]
    for i in range(4):
        ax0.text(0.15, 8.3 - i * 0.68, f"V{i+1}", fontsize=7.8, va="center")
        for j in range(5):
            rect = mpatches.FancyBboxPatch((0.85 + j * 1.68, 8.07 - i * 0.68), 1.48, 0.48,
                                           boxstyle="round,pad=0.04", fc=day_cols[j], ec="white", alpha=0.88)
            ax0.add_patch(rect)
            ax0.text(1.59 + j * 1.68, 8.31 - i * 0.68, f"d{j+1}", color="white", fontsize=7.3, ha="center", va="center", fontweight="bold")

    ax0.annotate("", xy=(2.8, 4.95), xytext=(4.5, 5.75), arrowprops=dict(arrowstyle="->", lw=1.8, color=COL_DES_ST_SC))
    ax0.annotate("", xy=(7.2, 4.95), xytext=(5.5, 5.75), arrowprops=dict(arrowstyle="->", lw=1.8, color=COL_DES_IN_SC))
    ax0.text(0.3, 5.35, "Within Season×WD/WE\n(Same-Day Wave Sync)", fontsize=7.2, color=COL_SYNC_SC, fontweight="bold")
    ax0.text(5.85, 5.35, "Unstratified Bijection\n(Total = Cal + Wave)", fontsize=7.2, color="#1E40AF", fontweight="bold")

    # Two compact counterfactual boxes
    b_st = mpatches.FancyBboxPatch((0.3, 2.35), 4.4, 2.45, boxstyle="round,pad=0.1", fc="#E0F2FE", ec=COL_DES_ST_SC, lw=1.5)
    b_in = mpatches.FancyBboxPatch((5.3, 2.35), 4.4, 2.45, boxstyle="round,pad=0.1", fc="#EFF6FF", ec=COL_DES_IN_SC, lw=1.5)
    ax0.add_patch(b_st)
    ax0.add_patch(b_in)
    ax0.text(2.5, 3.58, "Layer 1: Desync-Strat\n(R = 30 Matched)\nPreserves WD/WE Rhythm\nBreaks Same-Day Waves",
             ha="center", va="center", fontsize=7.6, color="#0F172A", fontweight="bold")
    ax0.text(7.5, 3.58, "Layer 2: Desync-Indep\n(R = 30 Matched)\nBreaks Calendar Rhythm\n& Same-Day Waves",
             ha="center", va="center", fontsize=7.6, color="#0F172A", fontweight="bold")

    ax0.text(5.0, 0.95, "Exact Conservation (Prop. 1): 100% single-truck (E, W) & slot-mean load\n"
                        "preserved ($W_1 = 0$, max mean diff $< 10^{-13}$ kWh) on BOTH layers",
             ha="center", va="center", fontsize=7.7, bbox=dict(boxstyle="round,pad=0.42", fc="#F1F5F9", ec="#2B5B84"))

    # Panel B: Real Empirical High-Stress Top-Decile Day from Fleet 1 @ 150 kW
    ax1 = fig.add_subplot(gs[0, 1])
    kp = "c150_f1"
    p_uc = np.sum(rep_traces[f"{kp}_p_uc"], axis=0)
    p_sc = np.sum(rep_traces[f"{kp}_p_sc"], axis=0)
    meta_r = rep_traces[f"{kp}_meta"]
    g_uc_r, g_sc_r, g_lb_r, t1_r, t2_r = meta_r[2], meta_r[3], meta_r[5], int(meta_r[6]), int(meta_r[7])
    t0_h = s01_meta["panel_summary"]["1"]["t0_hour"]
    t_hrs = np.arange(len(p_uc)) * 0.25
    win_h = (t2_r - t1_r + 1) * 0.25

    ax1.step(t_hrs, p_uc, where="post", color=COL_SYNC_UC, lw=1.9, label=f"Unmanaged UC (Peak = {g_uc_r:.0f} kW)")
    ax1.fill_between(t_hrs, p_sc, p_uc, step="post", where=(p_uc > p_sc), color="#FCA5A5", alpha=0.35, label="Minutes-for-MW Shaving")
    ax1.step(t_hrs, p_sc, where="post", color=COL_SYNC_SC, lw=2.2, label=f"Periodic SC MILP (Cap = {g_sc_r:.0f} kW)")
    ax1.axhline(g_lb_r, color=COL_CWEPT, ls="--", lw=1.6, label=f"Periodic CWEPT Bound ({g_lb_r:.0f} kW)")
    draw_cwept_span(ax1, t1_r, t2_r, label=f"Critical Window $I^*$ ({win_h:.1f} h)")

    ax1.set_title(f"(B) Real F1 Peak Day (150 kW): Tightness = {100*g_lb_r/max(1,g_sc_r):.0f}%")
    ax1.set_xlabel(f"Hours since Operational Day Anchor (t0 = {t0_h:02d}:00)")
    ax1.set_ylabel("Depot Aggregate Power (kW)")
    ax1.set_xlim(0, 24)
    ax1.set_ylim(0, max(g_uc_r, g_sc_r) * 1.28)
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=7.4)

    # Panel C: 2x2 Matrix & Grid Planning Outputs
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis("off")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.set_title("(C) 2x2 Control-Sync Matrix & Grid Outputs", pad=8)

    boxes = [
        (0.3, 7.25, 4.4, 1.95, "#FEE2E2", COL_SYNC_UC, "Sync × UC\nWorst-Case Spike\n$G_{\\varepsilon}^{\\mathrm{sync,UC}}$"),
        (5.3, 7.25, 4.4, 1.95, "#FFEDD5", COL_DES_ST_UC, "Desync × UC\nStrat / Indep Baseline\n$G_{\\varepsilon}^{\\mathrm{des,UC}}$"),
        (0.3, 4.15, 4.4, 1.95, "#DBEAFE", COL_SYNC_SC, "Sync × SC (+ OC)\nPeriodic Smart Depot\n$G_{\\varepsilon}^{\\mathrm{sync,SC}}$"),
        (5.3, 4.15, 4.4, 1.95, "#E0F2FE", COL_DES_ST_SC, "Desync × SC\nStrat / Indep Baseline\n$G_{\\varepsilon}^{\\mathrm{des,SC}}$"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", fc=fc, ec=ec, lw=1.5)
        ax2.add_patch(rect)
        ax2.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F172A")

    ax2.annotate("", xy=(5.2, 8.2), xytext=(4.8, 8.2), arrowprops=dict(arrowstyle="<->", lw=1.6, color=COL_SYNC_UC))
    ax2.text(5.0, 9.5, "$\\Delta G^{\\mathrm{sync,UC}}$ (Cal + Wave)", ha="center", fontsize=7.9, color=COL_SYNC_UC, fontweight="bold")
    ax2.annotate("", xy=(2.5, 6.22), xytext=(2.5, 7.12), arrowprops=dict(arrowstyle="->", lw=1.8, color=COL_CWEPT))
    ax2.text(0.15, 6.68, "$\\Delta G^{\\mathrm{flex}}$\n(Min$\\to$MW)", fontsize=7.4, color=COL_CWEPT, fontweight="bold")
    ax2.annotate("", xy=(5.2, 5.1), xytext=(4.8, 5.1), arrowprops=dict(arrowstyle="<->", lw=1.6, color=COL_SYNC_SC))
    ax2.text(5.0, 3.68, "Residual $\\Delta G^{\\mathrm{sync,SC}}$ $\\Rightarrow$ Absorption $\\Phi_{\\varepsilon}$", ha="center", fontsize=7.8, color=COL_SYNC_SC, fontweight="bold")

    out_box = mpatches.FancyBboxPatch((0.3, 0.35), 9.4, 2.8, boxstyle="round,pad=0.12", fc="#F1F5F9", ec="#1B365D", lw=1.5)
    ax2.add_patch(out_box)
    ax2.text(5.0, 1.75,
             "Dual-Regime (150 kW & 50 kW) Grid Planning Outputs\n"
             "• Exact Periodic (1-ε) Quantile (G, N) Pareto Frontier\n"
             "• Coincidence Factor CF($n_v$) & Load Factor LF\n"
             "• Tightened Periodic CWEPT Power-Wall vs. Port-Wall\n"
             "• IEC MV Transformer Tiers & Cost-Ratio $\\gamma$ Optimum",
             ha="center", va="center", fontsize=7.8, color="#1E293B")

    fig.suptitle("Fig. 2. End-to-End Methodology: Dual-Layer Counterfactuals, Periodic Charging Control & Tightened CWEPT Bounds", y=1.01)
    save_fig(fig, out_fig_dir, "Fig2_Methodology_Framework")


def make_fig3(s02_diag, plot_cache, npz, primary_fids, out_fig_dir):
    """Fig. 3: Empirical Cross-Vehicle Synchronization (Dual-Layer) & Prop. 1 Exact Conservation (F1-F5)."""
    fig = plt.figure(figsize=(15.4, 8.8))
    gs = GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.28)
    x = np.arange(len(primary_fids))
    w = 0.26

    # Panel A: Fleet Daily Energy P95 (Sync vs Desync-Strat vs Desync-Indep)
    axA = fig.add_subplot(gs[0, 0])
    p95_s = [s02_diag["diagnostics"][str(f)]["fleet_E_p95_sync"] / 1000.0 for f in primary_fids]
    p95_ds = [s02_diag["diagnostics"][str(f)]["fleet_E_p95_desync_strat"] / 1000.0 for f in primary_fids]
    p95_di = [s02_diag["diagnostics"][str(f)]["fleet_E_p95_desync_indep"] / 1000.0 for f in primary_fids]
    vr_in = [s02_diag["diagnostics"][str(f)]["var_ratio_vs_indep"] for f in primary_fids]

    axA.bar(x - w, p95_s, w, color=COL_SYNC_SC, label="Observed Sync")
    axA.bar(x, p95_ds, w, color=COL_DES_ST_SC, label="Desync-Strat")
    axA.bar(x + w, p95_di, w, color=COL_DES_IN_SC, label="Desync-Indep")
    for xi, ys, vr in zip(x, p95_s, vr_in):
        axA.text(xi, max(ys, p95_ds[xi], p95_di[xi]) + 0.12, f"{vr:.1f}x\nvar", ha="center", va="bottom",
                 fontsize=7.4, fontweight="bold", color=COL_SYNC_UC)
    axA.set_xticks(x)
    axA.set_xticklabels([f"F{f}" for f in primary_fids])
    axA.set_ylabel("95th-Pct Fleet Daily Energy (MWh/day)")
    axA.set_title("(A) Fleet Daily Energy Tail & Variance Amplification")
    axA.set_ylim(0, max(p95_s) * 1.40)
    axA.grid(True, axis="y")
    axA.legend(loc="upper right", fontsize=7.4, frameon=True)

    # Panel B: 30-min Rolling Depot Return Waves
    axB = fig.add_subplot(gs[0, 1])
    c_s = [s02_diag["diagnostics"][str(f)]["C_30m_p95_sync"] for f in primary_fids]
    c_ds = [s02_diag["diagnostics"][str(f)]["C_30m_p95_desync_strat"] for f in primary_fids]
    c_di = [s02_diag["diagnostics"][str(f)]["C_30m_p95_desync_indep"] for f in primary_fids]
    axB.bar(x - w, c_s, w, color=COL_SYNC_UC, label="Observed Sync")
    axB.bar(x, c_ds, w, color=COL_DES_ST_UC, label="Desync-Strat")
    axB.bar(x + w, c_di, w, color=COL_DES_IN_UC, label="Desync-Indep")
    axB.set_xticks(x)
    axB.set_xticklabels([f"F{f}" for f in primary_fids])
    axB.set_ylabel("95th-Pct Arrivals per 30 min (trucks)")
    axB.set_title("(B) Synchronized 30-min Depot Return Waves")
    axB.set_ylim(0, max(c_s) * 1.38)
    axB.grid(True, axis="y")
    axB.legend(loc="upper right", fontsize=7.4, frameon=True)

    # Panel C: Joint High-Stress Co-Occurrence & Pairwise Daily Correlation
    axC = fig.add_subplot(gs[0, 2])
    pr_s = [s02_diag["diagnostics"][str(f)]["Pr_K_ge_2_sync"] * 100.0 for f in primary_fids]
    pr_ds = [s02_diag["diagnostics"][str(f)]["Pr_K_ge_2_desync_strat"] * 100.0 for f in primary_fids]
    pr_di = [s02_diag["diagnostics"][str(f)]["Pr_K_ge_2_desync_indep"] * 100.0 for f in primary_fids]
    pcorr = [s02_diag["diagnostics"][str(f)]["mean_pairwise_daily_E_corr"] for f in primary_fids]

    axC.bar(x - w, pr_s, w, color=COL_SYNC_OC, label="Sync Pr(K ≥ 2)")
    axC.bar(x, pr_ds, w, color="#A78BFA", label="Desync-Strat")
    axC.bar(x + w, pr_di, w, color="#DDD6FE", edgecolor=COL_SYNC_OC, lw=0.7, label="Desync-Indep")
    for xi, ys, yds, ydi, rc in zip(x, pr_s, pr_ds, pr_di, pcorr):
        axC.text(xi, max(ys, yds, ydi) + 1.2, f"r={rc:+.2f}", ha="center", fontsize=7.4, fontweight="bold", color="#1E293B")
    axC.set_xticks(x)
    axC.set_xticklabels([f"F{f}" for f in primary_fids])
    axC.set_ylabel("Days with ≥2 High-Stress Trucks (%)")
    axC.set_title("(C) High-Stress Co-Occurrence & Pairwise Corr.")
    axC.set_ylim(0, max(max(pr_s), max(pr_ds), 15) * 1.38)
    axC.grid(True, axis="y")
    axC.legend(loc="upper right", fontsize=7.4, frameon=True)

    # Bottom Row: Proposition 1 Exact Conservation Proof
    axD = fig.add_subplot(gs[1, 0])
    t_h = np.arange(96) * 0.25
    for fid, col in [(1, COL_SYNC_SC), (4, "#D35400"), (5, COL_SYNC_OC)]:
        E_ten = npz[f"E150_f{fid}"]
        perm_s = npz[f"perm_strat_f{fid}"]
        sync_prof = np.mean(np.sum(E_ten, axis=0), axis=0) / 0.25
        des_sum = np.zeros_like(E_ten[0])
        for i in range(E_ten.shape[0]):
            des_sum += E_ten[i, perm_s[0, i], :]
        des_prof = np.mean(des_sum, axis=0) / 0.25
        axD.plot(t_h, sync_prof, color=col, lw=2.2, label=f"F{fid} Sync")
        axD.plot(t_h, des_prof, color="#FACC15", lw=1.1, ls=":")
    axD.set_title("(D) Prop. 1 Check: Identical Diurnal Mean Load")
    axD.set_xlabel("Operational Day Hour (h)")
    axD.set_ylabel("Mean Fleet Driving Power (kW)")
    axD.set_ylim(0, axD.get_ylim()[1] * 1.25)
    axD.text(0.03, 0.85, "Solid = Sync | Dotted = Desync\nMax diff < 1e-13 kWh (Both Layers)", transform=axD.transAxes,
             fontsize=7.3, bbox=dict(boxstyle="round,pad=0.3", fc="#EEF4FA", ec="#2B5B84"))
    axD.grid(True)
    axD.legend(loc="upper right", fontsize=7.4)

    axE = fig.add_subplot(gs[1, 1])
    for fid, col in [(1, COL_SYNC_SC), (4, "#D35400")]:
        E_ten = npz[f"E150_f{fid}"]
        perm_i = npz[f"perm_indep_f{fid}"]
        e_sync = np.sort(np.sum(E_ten, axis=2).ravel())
        e_des = np.sort(np.concatenate([np.sum(E_ten[i, perm_i[0, i], :], axis=1) for i in range(E_ten.shape[0])]))
        y_ecdf = np.linspace(0, 1, len(e_sync))
        axE.plot(e_sync, y_ecdf, color=col, lw=2.4, label=f"F{fid} Sync Single-Truck")
        axE.plot(e_des, y_ecdf, color="#FACC15", lw=1.2, ls="--", label=f"F{fid} Desync ($W_1=0$)")
    axE.set_title("(E) Prop. 1 Check: Exact Single-Truck Marginal Match")
    axE.set_xlabel("Single-Truck Daily Depot Energy (kWh)")
    axE.set_ylabel("Empirical CDF")
    axE.grid(True)
    axE.legend(loc="lower right", fontsize=7.4)

    axF = fig.add_subplot(gs[1, 2])
    for fid, col in [(1, COL_SYNC_SC), (4, "#D35400")]:
        es = np.sort(plot_cache[f"f{fid}_E_fleet_sync"]) / 1000.0
        eds = np.sort(plot_cache[f"f{fid}_E_fleet_desync_strat"]) / 1000.0
        edi = np.sort(plot_cache[f"f{fid}_E_fleet_desync_indep"]) / 1000.0
        axF.plot(es, np.linspace(0, 1, len(es)), color=col, lw=2.2, label=f"F{fid} Sync")
        axF.plot(eds, np.linspace(0, 1, len(eds)), color=col, lw=1.4, ls="--", alpha=0.80, label=f"F{fid} Strat")
        axF.plot(edi, np.linspace(0, 1, len(edi)), color=col, lw=1.3, ls=":", alpha=0.80, label=f"F{fid} Indep")
    axF.axhline(0.95, color="#475569", ls=":", lw=1.0)
    axF.text(0.03, 0.90, "95% Tail", transform=axF.transAxes, fontsize=7.5, color="#334155")
    axF.set_title("(F) Fleet-Aggregate Tail Divergence (Same Mean)")
    axF.set_xlabel("Fleet Daily Depot Energy (MWh/day)")
    axF.set_ylabel("Empirical CDF")
    axF.set_xlim(0, max(plot_cache["f1_E_fleet_sync"].max(), plot_cache["f4_E_fleet_sync"].max()) / 1000.0 * 1.12)
    axF.grid(True)
    axF.legend(loc="lower right", ncol=2, fontsize=6.9, frameon=True)

    fig.suptitle("Fig. 3. Empirical Cross-Vehicle Synchronization (RQ1) & Dual-Layer Conservation Proof (Prop. 1, F1-F5)", y=1.00)
    save_fig(fig, out_fig_dir, "Fig3_Sync_and_Marginal_Match")


def make_fig4(frontier_df, primary_fids, out_fig_dir):
    """Fig. 4: Dual-Regime (150 kW & 50 kW) 2x2 Reliability Frontiers & Dual-Layer Sync Decomposition (RQ2)."""
    fig = plt.figure(figsize=(15.6, 10.8))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.0, 1.0, 1.08], hspace=0.45, wspace=0.26)

    # Top 2 rows (6 panels): F1..F5 @ 150 kW + Panel 6 = F1 @ 50 kW
    panel_specs = [(fid, 150.0, f"({chr(65+idx)}) F{fid} @ 150 kW (M={{M}})") for idx, fid in enumerate(primary_fids)]
    panel_specs.append((1, 50.0, "(F) F1 @ 50 kW Overnight (M={M})"))

    shared_handles, shared_labels = None, None
    for idx, (fid, chg, title_tpl) in enumerate(panel_specs):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        sub = frontier_df[(frontier_df["charger_kw"] == chg) & (frontier_df["fleet_id"] == fid) & (frontier_df["eps"] == 0.05)].sort_values("N")
        M_f = int(sub["M_f"].iloc[0])
        N = sub["N"].values

        for col_name, lbl, col, ls, mk in [
            ("G_sync_UC", "Sync × UC", COL_SYNC_UC, "-", "s"),
            ("G_desync_indep_UC", "Desync-Indep × UC", COL_DES_ST_UC, "--", "s"),
            ("G_sync_OC", "Sync × OC (Online)", COL_SYNC_OC, "-.", "^"),
            ("G_sync_SC", "Sync × SC (Smart)", COL_SYNC_SC, "-", "o"),
            ("G_desync_strat_SC", "Desync-Strat × SC", COL_DES_ST_SC, "--", "o"),
            ("G_desync_indep_SC", "Desync-Indep × SC", COL_DES_IN_SC, ":", "d"),
        ]:
            y = sub[col_name].values
            m = np.isfinite(y)
            if np.any(m):
                ax.plot(N[m], y[m], color=col, ls=ls, marker=mk, ms=3.5, lw=1.75, label=lbl)

        m_sh = np.isfinite(sub["G_sync_SC"].values) & np.isfinite(sub["G_desync_indep_SC"].values)
        if np.any(m_sh):
            ax.fill_between(N[m_sh], sub["G_desync_indep_SC"].values[m_sh], sub["G_sync_SC"].values[m_sh],
                            color="#93C5FD", alpha=0.35)

        if idx == 0:
            shared_handles, shared_labels = ax.get_legend_handles_labels()

        ax.set_title(title_tpl.format(M=M_f), fontsize=9.4)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.set_xlabel("Shared Charging Ports N")
        if idx % 3 == 0:
            ax.set_ylabel("95% Reliable Grid Power G (kW)")
        ax.grid(True)

    fig.legend(shared_handles, shared_labels, loc="upper center", ncol=6, frameon=True,
               bbox_to_anchor=(0.5, 0.968), fontsize=8.1)

    # Bottom Row: Cross-Fleet Synthesis (F1-F5) with ZERO legend overlaps!
    axG = fig.add_subplot(gs[2, 0])
    axH = fig.add_subplot(gs[2, 1])
    axI = fig.add_subplot(gs[2, 2])
    y_pos = np.arange(len(primary_fids))

    rows150, rows50 = [], []
    for fid in primary_fids:
        s150 = frontier_df[(frontier_df["charger_kw"] == 150.0) & (frontier_df["fleet_id"] == fid) & (frontier_df["eps"] == 0.05)]
        s50 = frontier_df[(frontier_df["charger_kw"] == 50.0) & (frontier_df["fleet_id"] == fid) & (frontier_df["eps"] == 0.05)]
        M_f = int(s150["M_f"].iloc[0])
        rows150.append(s150[s150["N"] == M_f].iloc[0])
        rows50.append(s50[s50["N"] == M_f].iloc[0])
    d150 = pd.DataFrame(rows150)
    d50 = pd.DataFrame(rows50)

    # Panel G: Total Sync Premium ΔG_sync (vs Desync-Indep, 150 kW, 95% CI) UC vs SC
    for off, cv, clo, chi, col, lbl in [
        (+0.16, "DeltaG_indep_UC", "ci_dg_indep_uc_lo", "ci_dg_indep_uc_hi", COL_SYNC_UC, "UC Sync Premium (150 kW)"),
        (-0.16, "DeltaG_indep_SC", "ci_dg_indep_sc_lo", "ci_dg_indep_sc_hi", COL_SYNC_SC, "SC Residual Premium (150 kW)"),
    ]:
        vals = d150[cv].values
        lo = np.maximum(0.0, vals - d150[clo].values)
        hi = np.maximum(0.0, d150[chi].values - vals)
        axG.errorbar(vals, y_pos + off, xerr=[lo, hi], fmt="o", color=col, capsize=3, lw=1.6, ms=5.2, label=lbl)
    axG.axvline(0, color="#334155", ls="--", lw=1.0)
    axG.set_yticks(y_pos)
    axG.set_yticklabels([f"F{f}" for f in primary_fids])
    axG.set_xlabel("Total Sync Capacity Premium ΔG (kW, 95% CI)")
    axG.set_title("(G) Sync Premium vs. Desync-Indep (150 kW)", pad=26)
    axG.grid(True, axis="x")
    axG.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.0, frameon=False)

    # Panel H: Dual-Regime Residual Smart Sync Premium (%) — 150 kW vs 50 kW (Strat vs Indep!)
    bw = 0.25
    axH.barh(y_pos + bw, d150["Pi_indep_SC_pct"].values, bw, color=COL_SYNC_SC, label="150 kW Total (vs Indep)")
    axH.barh(y_pos, d50["Pi_indep_SC_pct"].values, bw, color=COL_CWEPT, label="50 kW Total (vs Indep)")
    axH.barh(y_pos - bw, d50["Pi_strat_SC_pct"].values, bw, color="#A7F3D0", edgecolor=COL_CWEPT, lw=0.7, label="50 kW Wave (vs Strat)")
    for yp, v1, v2 in zip(y_pos, d150["Pi_indep_SC_pct"].values, d50["Pi_indep_SC_pct"].values):
        if np.isfinite(v1):
            v1c = 0.0 if abs(v1) < 1e-4 else v1
            axH.text(max(v1c, 0) + 0.6, yp + bw, f"{v1c:+.1f}%", va="center", fontsize=7.2, color=COL_SYNC_SC, fontweight="bold")
        if np.isfinite(v2):
            v2c = 0.0 if abs(v2) < 1e-4 else v2
            axH.text(max(v2c, 0) + 0.6, yp, f"{v2c:+.1f}%", va="center", fontsize=7.2, color=COL_CWEPT, fontweight="bold")
    axH.axvline(0, color="#334155", ls="--", lw=0.9)
    axH.set_yticks(y_pos)
    axH.set_yticklabels([f"F{f}" for f in primary_fids])
    axH.set_xlabel("Residual Smart Sync Premium Π (%)")
    axH.set_xlim(min(-6, np.nanmin(d50["Pi_strat_SC_pct"]) - 4), max(26, np.nanmax(d150["Pi_indep_SC_pct"]) + 7))
    axH.set_title("(H) Residual SC Sync: Fast (150 kW) vs. Slow (50 kW)", pad=26)
    axH.grid(True, axis="x")
    axH.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6.6, frameon=False)

    # Panel I: Smart Peak Shaving (Flex %) & Online Capture (Ψ %) @ 150 kW & 50 kW
    bw2 = 0.25
    fl150 = d150["Flex_saving_pct"].values
    fl50 = d50["Flex_saving_pct"].values
    psi150 = np.clip(d150["Psi_online"].values, 0, 1.05) * 100.0
    axI.barh(y_pos + bw2, fl150, bw2, color=COL_CWEPT, label="Flex Saving (150 kW)")
    axI.barh(y_pos, fl50, bw2, color="#6EE7B7", edgecolor=COL_CWEPT, lw=0.7, label="Flex Saving (50 kW)")
    axI.barh(y_pos - bw2, psi150, bw2, color=COL_SYNC_OC, label="Online Capture Ψ (150 kW)")
    for yp, a1, a3 in zip(y_pos, fl150, psi150):
        if np.isfinite(a1):
            axI.text(a1 + 1.2, yp + bw2, f"{a1:.0f}%", va="center", fontsize=7.2, color=COL_CWEPT, fontweight="bold")
        if np.isfinite(a3):
            axI.text(a3 + 1.2, yp - bw2, f"{a3:.0f}%", va="center", fontsize=7.2, color=COL_SYNC_OC, fontweight="bold")
    axI.axvline(100, color="#94A3B8", ls=":", lw=1.0)
    axI.set_yticks(y_pos)
    axI.set_yticklabels([f"F{f}" for f in primary_fids])
    axI.set_xlabel("Percentage (%)")
    axI.set_xlim(0, 118)
    axI.set_title("(I) Minutes-for-MW Shaving & Online Capture Ψ", pad=26)
    axI.grid(True, axis="x")
    axI.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6.6, frameon=False)

    fig.suptitle("Fig. 4. Dual-Regime (150 kW & 50 kW) 2x2 Reliable (G–N) Frontiers & Cross-Fleet Synchrony Decomposition (RQ2)", y=1.00)
    save_fig(fig, out_fig_dir, "Fig4_2x2_Frontiers_and_Forest")


def make_fig5(cf_df, rep_traces, s01_meta, out_fig_dir):
    """Fig. 5: Flagship F1 (M=15) Coincidence Factor Scaling & Tightened Periodic CWEPT Bottleneck Anatomy."""
    fig = plt.figure(figsize=(15.4, 8.8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.25)

    # Panel A: Flagship F1 (M=15) Coincidence Factor CF(n_v) at 150 kW (Sync vs Strat vs Indep, UC & SC)
    axA = fig.add_subplot(gs[0, 0])
    sub1 = cf_df[(cf_df["charger_kw"] == 150.0) & (cf_df["fleet_id"] == 1)]
    if len(sub1) > 0:
        agg = sub1.groupby("n_v").mean(numeric_only=True)
        axA.plot(agg.index, agg["CF_sync_UC"], "-o", color=COL_SYNC_UC, lw=2.2, ms=4.8, label="F1 Sync × UC")
        axA.plot(agg.index, agg["CF_desync_strat_UC"], "--o", color=COL_DES_ST_UC, lw=1.6, ms=3.8, label="F1 Desync-Strat × UC")
        axA.plot(agg.index, agg["CF_desync_indep_UC"], ":o", color=COL_DES_IN_UC, lw=1.7, ms=3.8, label="F1 Desync-Indep × UC")
        axA.plot(agg.index, agg["CF_sync_SC"], "-s", color=COL_SYNC_SC, lw=2.2, ms=4.8, label="F1 Sync × SC")
        axA.plot(agg.index, agg["CF_desync_indep_SC"], "--s", color=COL_DES_IN_SC, lw=1.7, ms=4.0, label="F1 Desync-Indep × SC")
    axA.set_title("(A) Flagship F1 (M=15) Coincidence Factor CF($n_v$) Scaling @ 150 kW")
    axA.set_xlabel("Sub-Fleet Size $n_v$ (trucks)")
    axA.set_ylabel("Coincidence Factor CF (95% Reliability)")
    axA.set_ylim(0, 1.08)
    axA.grid(True)
    axA.legend(ncol=2, fontsize=7.4, loc="lower left")

    # Panel B: Per-Truck Reliable Smart Capacity g_bar(n_v) across F1, F4, F3 (150 kW & 50 kW)
    axB = fig.add_subplot(gs[1, 0])
    style_map = [
        (1, 150.0, COL_SYNC_SC, "o", "F1 @ 150 kW"),
        (4, 150.0, "#D35400", "s", "F4 @ 150 kW"),
        (3, 150.0, COL_CWEPT, "^", "F3 @ 150 kW"),
        (1, 50.0, COL_SYNC_OC, "d", "F1 @ 50 kW"),
    ]
    for fid, chg, col, mk, lbl in style_map:
        sub = cf_df[(cf_df["charger_kw"] == chg) & (cf_df["fleet_id"] == fid)]
        if len(sub) == 0:
            continue
        agg = sub.groupby("n_v")[["g_per_veh_sync_SC", "g_per_veh_desync_indep_SC"]].mean()
        axB.plot(agg.index, agg["g_per_veh_sync_SC"], f"-{mk}", color=col, lw=2.0, ms=4.4, label=f"{lbl} (Sync)")
        axB.plot(agg.index, agg["g_per_veh_desync_indep_SC"], "--", color=col, lw=1.3, alpha=0.72)
    axB.set_title("(B) Per-Truck Smart Capacity $\\bar{g}(n_v)$ (Solid=Sync, Dash=Indep)")
    axB.set_xlabel("Sub-Fleet Size $n_v$ (trucks)")
    axB.set_ylabel("Reliable Grid Power per Truck (kW/truck)")
    axB.grid(True)
    axB.legend(ncol=2, fontsize=7.4, loc="upper right")

    # Right Column: Real Fleet 1 Top-Decile Peak Day Anatomy @ 150 kW
    kp = "c150_f1"
    alpha_r = rep_traces[f"{kp}_alpha"]
    u_sc = rep_traces[f"{kp}_u_sc"]
    p_uc = np.sum(rep_traces[f"{kp}_p_uc"], axis=0)
    p_sc = np.sum(rep_traces[f"{kp}_p_sc"], axis=0)
    p_sc_h = np.sum(rep_traces[f"{kp}_p_sc_half"], axis=0) if f"{kp}_p_sc_half" in rep_traces else p_sc
    meta_r = rep_traces[f"{kp}_meta"]
    g_uc_r, g_sc_r, g_sc_h, g_lb_r, t1_r, t2_r, M_r, Nh_r = (
        meta_r[2], meta_r[3], meta_r[4], meta_r[5], int(meta_r[6]), int(meta_r[7]), int(meta_r[8]), int(meta_r[9])
    )
    t0_h = s01_meta["panel_summary"]["1"]["t0_hour"]
    t_h = np.arange(alpha_r.shape[1]) * 0.25

    axC = fig.add_subplot(gs[0, 1])
    gantt = np.zeros_like(alpha_r)
    gantt[alpha_r > 1e-9] = 1
    gantt[u_sc > 0] = 2
    cmap_g = matplotlib.colors.ListedColormap(["#F8FAFC", "#CBD5E1", "#1B4F72"])
    axC.imshow(gantt, aspect="auto", cmap=cmap_g, vmin=0, vmax=2, extent=[0, 24, M_r + 0.5, 0.5], interpolation="nearest")
    draw_cwept_span(axC, t1_r, t2_r)
    axC.set_title("(C) F1 Top-Decile Peak Day: Dwell Windows & Smart Gantt")
    axC.set_ylabel("Truck Index")
    axC.set_xlabel(f"Hours from Operational Day Start (t0={t0_h:02d}:00)")
    p_leg = [
        mpatches.Patch(color="#CBD5E1", label="Parked Available (Idle)"),
        mpatches.Patch(color="#1B4F72", label="Active Smart Charging"),
        mpatches.Patch(color="#10B981", alpha=0.30, label=f"CWEPT Critical Window $I^*$"),
    ]
    axC.legend(handles=p_leg, loc="lower right", fontsize=7.4)

    axD = fig.add_subplot(gs[1, 1])
    axD.step(t_h, p_uc, where="post", color=COL_SYNC_UC, lw=1.8, alpha=0.88, label=f"UC Peak = {g_uc_r:.0f} kW")
    axD.step(t_h, p_sc_h, where="post", color=COL_AMBER, lw=1.7, ls="-.", label=f"SC Shared N={Nh_r} ({g_sc_h:.0f} kW)")
    axD.step(t_h, p_sc, where="post", color=COL_SYNC_SC, lw=2.2, label=f"SC Full N={M_r} ({g_sc_r:.0f} kW)")
    axD.axhline(g_lb_r, color=COL_CWEPT, ls="--", lw=1.6, label=f"Periodic CWEPT $G_s^{{LB}}$ ({g_lb_r:.0f} kW)")
    draw_cwept_span(axD, t1_r, t2_r, alpha=0.16)
    axD.set_title(f"(D) F1 Power-Wall vs. Port-Wall Anatomy (Tightness = {100*g_lb_r/max(1,g_sc_r):.0f}%)")
    axD.set_xlabel(f"Hours from Operational Day Start (t0={t0_h:02d}:00)")
    axD.set_ylabel("Aggregate Depot Charging Power (kW)")
    axD.set_xlim(0, 24)
    axD.set_ylim(0, max(g_uc_r, g_sc_h, g_sc_r) * 1.25)
    axD.grid(True)
    axD.legend(loc="upper right", fontsize=7.4)

    fig.suptitle("Fig. 5. Fleet-Size Coincidence Factor Scaling & Tightened Periodic CWEPT Bottleneck Anatomy (RQ3)", y=1.00)
    save_fig(fig, out_fig_dir, "Fig5_Coincidence_Scaling_and_CWEPT_Day")


def make_fig6(frontier_df, cost_df, s02_diag, primary_fids, out_fig_dir):
    """Fig. 6: 3-Panel Grid Planning Decision Map — Applicability Boundary, Cost-Ratio Optima & IEC Transformer Tiers."""
    fig = plt.figure(figsize=(16.8, 5.8))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.08, 1.05], wspace=0.28)

    # Panel A: 2D Engineering Applicability Boundary (F1-F5 @ 150 kW & 50 kW paired) with zero label overlap
    axA = fig.add_subplot(gs[0, 0])
    offsets_150 = {1: (12, 8), 2: (14, -22), 3: (16, 8), 4: (-76, 10), 5: (10, -4)}
    xs150, ys150, sz150, cs150 = [], [], [], []
    xs50, ys50, cs50 = [], [], []
    for fid in primary_fids:
        vr = s02_diag["diagnostics"][str(fid)]["var_ratio_vs_indep"]
        r150 = frontier_df[(frontier_df["charger_kw"] == 150.0) & (frontier_df["fleet_id"] == fid) & (frontier_df["eps"] == 0.05)]
        M_f = int(r150["M_f"].iloc[0])
        r150 = r150[r150["N"] == M_f].iloc[0]
        r50 = frontier_df[(frontier_df["charger_kw"] == 50.0) & (frontier_df["fleet_id"] == fid) & (frontier_df["eps"] == 0.05) & (frontier_df["N"] == M_f)].iloc[0]

        p150 = 0.0 if abs(r150["Pi_indep_SC_pct"]) < 1e-4 else r150["Pi_indep_SC_pct"]
        p50 = 0.0 if abs(r50["Pi_indep_SC_pct"]) < 1e-4 else r50["Pi_indep_SC_pct"]
        xs150.append(vr); ys150.append(r150["LF_sync_SC"] * 100.0); sz150.append(max(95, M_f * 26)); cs150.append(p150)
        xs50.append(vr); ys50.append(r50["LF_sync_SC"] * 100.0); cs50.append(p50)

        axA.annotate("", xy=(vr, r50["LF_sync_SC"] * 100.0), xytext=(vr, r150["LF_sync_SC"] * 100.0),
                     arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.2, ls=":"))
        dx, dy = offsets_150[fid]
        lbl = f"F{fid} (M={M_f})\n150kW: {p150:+.1f}%\n50kW: {p50:+.1f}%"
        axA.annotate(lbl, (vr, r150["LF_sync_SC"] * 100.0), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.0, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", alpha=0.94),
                     arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7))

    sc1 = axA.scatter(xs150, ys150, s=sz150, c=cs150, cmap="RdYlBu_r", marker="o", edgecolors="#0F172A", lw=1.4, vmin=-5, vmax=22, zorder=6, label="150 kW Fast Depot")
    axA.scatter(xs50, ys50, s=[s * 0.72 for s in sz150], c=cs50, cmap="RdYlBu_r", marker="D", edgecolors="#0F172A", lw=1.2, vmin=-5, vmax=22, zorder=6, label="50 kW Slow Depot")
    cbar = fig.colorbar(sc1, ax=axA, pad=0.02)
    cbar.set_label("Residual SC Sync Premium $\\Pi_{\\mathrm{indep}}^{\\mathrm{SC}}$ (%)", fontsize=8.0)
    axA.axvline(2.0, color="#64748B", ls="--", lw=1.0)
    axA.set_title("(A) Applicability Boundary (Circles: 150 kW, Diamonds: 50 kW)")
    axA.set_xlabel("Sync Intensity (Fleet Energy Variance Ratio vs. Indep)")
    axA.set_ylabel("Smart Depot Load Factor LF (%)")
    axA.set_xlim(0.75, max(xs150) * 1.34)
    axA.set_ylim(min(ys150) * 0.65, min(100, max(ys50) * 1.18))
    axA.grid(True)
    axA.legend(loc="lower right", fontsize=7.3)

    # Panel B: Cost-Ratio γ=(c_N/c_G) Optimal G*(γ) & Smart IEC Cliffs (4 distinct non-overlapping curves!)
    axB = fig.add_subplot(gs[0, 1])
    for fid, chg, col, mk, lbl in [
        (1, 150.0, COL_SYNC_SC, "o", "F1 @ 150 kW"),
        (4, 150.0, "#D35400", "s", "F4 @ 150 kW"),
        (4, 50.0, COL_SYNC_OC, "^", "F4 @ 50 kW"),
        (1, 50.0, COL_CWEPT, "d", "F1 @ 50 kW"),
    ]:
        sub = cost_df[(cost_df["charger_kw"] == chg) & (cost_df["fleet_id"] == fid)].sort_values("gamma_kw_per_port")
        axB.plot(sub["gamma_kw_per_port"], sub["G_opt_sync_SC"], f"-{mk}", color=col, lw=2.0, ms=4.4, label=f"{lbl} (Sync)")
        axB.plot(sub["gamma_kw_per_port"], sub["G_opt_desync_indep_SC"], "--", color=col, lw=1.35, alpha=0.78)
        r_end = sub[sub["gamma_kw_per_port"] == 25]
        if len(r_end) > 0:
            axB.annotate(f"N*={int(r_end['N_opt_sync_SC'].iloc[0])}",
                         (25, r_end["G_opt_sync_SC"].iloc[0]), xytext=(4, 5), textcoords="offset points",
                         fontsize=7.3, color=col, fontweight="bold")

    y_top = max(cost_df["G_opt_sync_SC"].max() * 1.25, 440.0)
    for tier in [400, 630]:
        kw_lim = tier * 0.95
        if kw_lim <= y_top * 1.05:
            axB.axhline(kw_lim, color="#DC2626" if tier == 400 else "#475569", ls=":", lw=1.3)
            axB.text(30.2, kw_lim + 6, f"IEC {tier} kVA ({kw_lim:.0f} kW)", ha="right", fontsize=7.4,
                     color="#B91C1C" if tier == 400 else "#334155", fontweight="bold")

    axB.set_title("(B) Cost-Optimal $G^*(\\gamma)$ (Solid=Sync, Dash=Indep)")
    axB.set_xlabel("Port-to-Power Cost Ratio $\\gamma = c_N / c_G$ (kW-eq./port)")
    axB.set_ylabel("Cost-Optimal Smart Grid Capacity $G^*$ (kW)")
    axB.set_xlim(-0.5, 31)
    axB.set_ylim(0, y_top)
    axB.grid(True)
    axB.legend(loc="lower right", ncol=2, fontsize=7.1)

    # Panel C: IEC MV Transformer Sizing Comparison (UC Sync vs UC Indep vs SC Sync vs SC Indep @ 150 kW)
    axC = fig.add_subplot(gs[0, 2])
    x = np.arange(len(primary_fids))
    bw = 0.20
    s_uc_s, s_uc_d, s_sc_s, s_sc_d = [], [], [], []
    for fid in primary_fids:
        sub = frontier_df[(frontier_df["charger_kw"] == 150.0) & (frontier_df["fleet_id"] == fid) & (frontier_df["eps"] == 0.05)]
        rf = sub[sub["N"] == int(sub["M_f"].iloc[0])].iloc[0]
        s_uc_s.append(rf["S_tr_sync_UC_kva"])
        s_uc_d.append(rf["S_tr_desync_indep_UC_kva"])
        s_sc_s.append(rf["S_tr_sync_SC_kva"])
        s_sc_d.append(rf["S_tr_desync_indep_SC_kva"])

    axC.bar(x - 1.5 * bw, s_uc_s, bw, color=COL_SYNC_UC, label="Sync × UC")
    axC.bar(x - 0.5 * bw, s_uc_d, bw, color=COL_DES_ST_UC, label="Desync-Indep × UC")
    axC.bar(x + 0.5 * bw, s_sc_s, bw, color=COL_SYNC_SC, label="Sync × SC")
    axC.bar(x + 1.5 * bw, s_sc_d, bw, color=COL_DES_IN_SC, label="Desync-Indep × SC")
    for xi, su, du, ss in zip(x, s_uc_s, s_uc_d, s_sc_s):
        if su > du:
            axC.text(xi - bw, su + 25, "+1 tier\n(Sync)", ha="center", va="bottom", fontsize=6.9, color="#B91C1C", fontweight="bold")
        if su > ss:
            axC.text(xi + bw, ss + 25, f"-{int(su-ss)}\nkVA", ha="center", va="bottom", fontsize=6.9, color=COL_SYNC_SC, fontweight="bold")
    for tier in [400, 630, 1000, 1600, 2500]:
        if tier <= max(s_uc_s) * 1.15:
            axC.axhline(tier, color="#CBD5E1", ls=":", lw=0.8, zorder=0)
    axC.set_xticks(x)
    axC.set_xticklabels([f"F{f}" for f in primary_fids])
    axC.set_ylabel("Required IEC MV Transformer Rating (kVA)")
    axC.set_title("(C) IEC MV Transformer Tiers @ 150 kW (95% Rel.)")
    axC.set_ylim(0, max(s_uc_s) * 1.32)
    axC.grid(True, axis="y")
    axC.legend(loc="upper right", fontsize=7.2, ncol=2)

    fig.suptitle("Fig. 6. Grid Planning Decision Map: Synchrony Boundaries, Cost-Ratio Optima & IEC MV Transformer Tiers", y=1.02)
    save_fig(fig, out_fig_dir, "Fig6_Grid_Planning_Decision_Map")


def make_graphical_abstract(frontier_df, cf_df, rep_traces, primary_fids, out_fig_dir):
    """Elsevier Energy Graphical Abstract grounded 100% in verified V13 primary fleets F1-F5."""
    fig = plt.figure(figsize=(14.8, 4.9))
    gs = GridSpec(1, 3, figure=fig, wspace=0.26)

    # Panel 1: 2x2 Reliable Capacity on F1, F3, F4, F5 @ 150 kW
    ax1 = fig.add_subplot(gs[0, 0])
    fids_ga = [1, 3, 4, 5]
    x = np.arange(len(fids_ga))
    w = 0.20
    vals = {k: [] for k in ["G_sync_UC", "G_desync_indep_UC", "G_sync_SC", "G_desync_indep_SC"]}
    for fid in fids_ga:
        sf = frontier_df[(frontier_df["charger_kw"] == 150.0) & (frontier_df["fleet_id"] == fid) & (frontier_df["eps"] == 0.05)]
        rf = sf[sf["N"] == int(sf["M_f"].iloc[0])].iloc[0]
        for k in vals:
            vals[k].append(rf[k] / 1000.0)
    ax1.bar(x - 1.5 * w, vals["G_sync_UC"], w, color=COL_SYNC_UC, label="Sync × UC")
    ax1.bar(x - 0.5 * w, vals["G_desync_indep_UC"], w, color=COL_DES_ST_UC, label="Desync-Indep × UC")
    ax1.bar(x + 0.5 * w, vals["G_sync_SC"], w, color=COL_SYNC_SC, label="Sync × SC")
    ax1.bar(x + 1.5 * w, vals["G_desync_indep_SC"], w, color=COL_DES_IN_SC, label="Desync-Indep × SC")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"F{f}" for f in fids_ga])
    ax1.set_ylabel("95% Reliable Grid Capacity (MW)")
    ax1.set_ylim(0, max(vals["G_sync_UC"]) * 1.28)
    ax1.set_title("1. Synchrony Penalty vs. Smart Shaving")
    ax1.grid(True, axis="y")
    ax1.legend(fontsize=7.2, loc="upper right", ncol=2)

    # Panel 2: Real F1 Peak-Stress Day Minutes-for-MW Shaving
    ax2 = fig.add_subplot(gs[0, 1])
    kp = "c150_f1"
    p_uc = np.sum(rep_traces[f"{kp}_p_uc"], axis=0)
    p_sc = np.sum(rep_traces[f"{kp}_p_sc"], axis=0)
    meta_r = rep_traces[f"{kp}_meta"]
    t_h = np.arange(len(p_uc)) * 0.25
    ax2.step(t_h, p_uc, where="post", color=COL_SYNC_UC, lw=1.9, label=f"Unmanaged ({meta_r[2]:.0f} kW)")
    ax2.fill_between(t_h, p_sc, p_uc, step="post", where=(p_uc > p_sc), color="#FCA5A5", alpha=0.38)
    ax2.step(t_h, p_sc, where="post", color=COL_SYNC_SC, lw=2.1, label=f"Smart SC ({meta_r[3]:.0f} kW)")
    ax2.axhline(meta_r[5], color=COL_CWEPT, ls="--", lw=1.5, label=f"CWEPT ({meta_r[5]:.0f} kW)")
    draw_cwept_span(ax2, int(meta_r[6]), int(meta_r[7]), alpha=0.20)
    ax2.set_xlim(0, 24)
    ax2.set_ylim(0, max(meta_r[2], meta_r[3]) * 1.25)
    ax2.set_xlabel("Operational Day Hour (h)")
    ax2.set_ylabel("Depot Power (kW)")
    ax2.set_title("2. Trading Dwell Minutes for Megawatts")
    ax2.grid(True)
    ax2.legend(fontsize=7.3, loc="upper right")

    # Panel 3: Flagship F1 (M=15) Coincidence Factor Scaling
    ax3 = fig.add_subplot(gs[0, 2])
    sub1 = cf_df[(cf_df["charger_kw"] == 150.0) & (cf_df["fleet_id"] == 1)]
    if len(sub1) > 0:
        agg1 = sub1.groupby("n_v")[["CF_sync_UC", "CF_desync_indep_UC", "CF_sync_SC", "CF_desync_indep_SC"]].mean()
        ax3.plot(agg1.index, agg1["CF_sync_UC"], "-o", color=COL_SYNC_UC, lw=2.0, ms=4, label="Sync × UC")
        ax3.plot(agg1.index, agg1["CF_desync_indep_UC"], "--o", color=COL_DES_ST_UC, lw=1.5, ms=3.5, label="Indep × UC")
        ax3.plot(agg1.index, agg1["CF_sync_SC"], "-s", color=COL_SYNC_SC, lw=2.0, ms=4, label="Sync × SC")
        ax3.plot(agg1.index, agg1["CF_desync_indep_SC"], "--s", color=COL_DES_IN_SC, lw=1.5, ms=3.5, label="Indep × SC")
    ax3.set_xlabel("Sub-Fleet Size $n_v$ (F1 trucks)")
    ax3.set_ylabel("Coincidence Factor CF")
    ax3.set_ylim(0, 1.08)
    ax3.set_title("3. Sync Floor in Grid Coincidence Factor")
    ax3.grid(True)
    ax3.legend(fontsize=7.3, loc="lower left")

    fig.suptitle("Graphical Abstract: Trading Dwell Minutes for Megawatts in Electric Truck Depot Grid Sizing", y=1.02, fontsize=11.4)
    save_fig(fig, out_fig_dir, "Graphical_Abstract")


def generate_markdown_tables_v13(s01_meta, s02_diag, frontier_df, sens_df, oddeven_df, cwept_df, cost_df, primary_fids, out_tbl_dir):
    """Generates formatted publication-ready Markdown + CSV tables for V13."""
    t1_rows = [
        {"Study (Journal)": "Borlaug et al. (2021), Nature Energy", "Empirical Truck GPS": "Yes (US fleets)", "Isolates Cross-Veh Sync": "No", "UC/OC/SC Coupling": "Partial (UC/delay)", "Reliable (G,N) Frontier": "No (G only)", "Analytical Bounds": "No", "CF / Transformer / Cost": "Yes (feeder)"},
        {"Study (Journal)": "Einolander & Lahdelma (2022), Energy", "Empirical Truck GPS": "No (passenger EV)", "Isolates Cross-Veh Sync": "Partial (Copula)", "UC/OC/SC Coupling": "No", "Reliable (G,N) Frontier": "No", "Analytical Bounds": "No", "CF / Transformer / Cost": "No"},
        {"Study (Journal)": "Shoman et al. (2023), Transp. Res. D", "Empirical Truck GPS": "Partial (EU routes)", "Isolates Cross-Veh Sync": "No", "UC/OC/SC Coupling": "No (demand only)", "Reliable (G,N) Frontier": "No", "Analytical Bounds": "No", "CF / Transformer / Cost": "Partial (public MW)"},
        {"Study (Journal)": "Klein & Schiffer (2023), Transp. Sci.", "Empirical Truck GPS": "No (synthetic)", "Isolates Cross-Veh Sync": "No", "UC/OC/SC Coupling": "Yes (smart opt.)", "Reliable (G,N) Frontier": "No", "Analytical Bounds": "No", "CF / Transformer / Cost": "No"},
        {"Study (Journal)": "Tuviala et al. (2025), Energy", "Empirical Truck GPS": "Partial (Nordic)", "Isolates Cross-Veh Sync": "No", "UC/OC/SC Coupling": "Yes (depot/en-route)", "Reliable (G,N) Frontier": "No", "Analytical Bounds": "No", "CF / Transformer / Cost": "Yes (TCO)"},
        {"Study (Journal)": "Paper et al. (2026), eTransportation", "Empirical Truck GPS": "Yes (DT-CARGO ext.)", "Isolates Cross-Veh Sync": "No", "UC/OC/SC Coupling": "Partial (fixed P)", "Reliable (G,N) Frontier": "No", "Analytical Bounds": "No", "CF / Transformer / Cost": "Partial (peak MW)"},
        {"Study (Journal)": "This Study (V13, target: Energy)", "Empirical Truck GPS": "Yes (DT-CARGO v2)", "Isolates Cross-Veh Sync": "Yes (Dual-Layer Prop. 1)", "UC/OC/SC Coupling": "Yes (Periodic 2x2+OC)", "Reliable (G,N) Frontier": "Yes (50 & 150 kW)", "Analytical Bounds": "Yes (Periodic CWEPT)", "CF / Transformer / Cost": "Yes (CF + IEC + gamma)"},
    ]
    t1_df = pd.DataFrame(t1_rows)
    t1_df.to_csv(os.path.join(out_tbl_dir, "Table1_Literature_Comparison.csv"), index=False)

    # Table 2: Full 6-Fleet Audit Table (F1-F5 Included + F6 Transparently Excluded)
    t2_rows = []
    for fid_str, pinfo in sorted(s01_meta["panel_summary"].items(), key=lambda kv: int(kv[0])):
        fid = int(fid_str)
        if fid in primary_fids:
            dg = s02_diag["diagnostics"][fid_str]
            cw = cwept_df[(cwept_df["charger_kw"] == 150.0) & (cwept_df["fleet_id"] == fid)].iloc[0]
            t2_rows.append({
                "Fleet": f"F{fid}",
                "Audit Status": "Primary Included",
                "Raw/Core/Bal Veh": f"{pinfo['raw_vehicles']}/{pinfo['core_vehicles']}/{pinfo['M_f']}",
                "Span (Days, Wks)": f"{pinfo['date_min']}..{pinfo['date_max']} ({pinfo['n_common_days']}d, {pinfo['n_common_weeks']}w)",
                "Anchor t0": f"{pinfo['t0_hour']:02d}:00",
                "Depot E Share (150/50kW)": f"{dg['depot_energy_share_150']:.1%} / {dg['depot_energy_share_50']:.1%}",
                "Pure Depot Day (150kW)": f"{dg['pure_depot_day_rate_150']:.1%}",
                "Mean kWh/km": f"{pinfo['mean_kwh_per_km']:.2f}",
                "Med Dwell (h)": f"{pinfo['median_daily_W_h']:.1f}",
                "Pairwise r": f"{dg['mean_pairwise_daily_E_corr']:+.3f}",
                "VarRatio (Strat/Indep)": f"{dg['var_ratio_vs_strat']:.2f}x / {dg['var_ratio_vs_indep']:.2f}x",
                "n_eff (SC/UC)": f"{cw['n_eff_SC']:.1f} / {cw['n_eff_UC']:.1f}",
            })
        else:
            t2_rows.append({
                "Fleet": f"F{fid}",
                "Audit Status": "Excluded (Telemetry Gaps)",
                "Raw/Core/Bal Veh": f"{pinfo['raw_vehicles']}/{pinfo['core_vehicles']}/{pinfo['M_f']}",
                "Span (Days, Wks)": f"{pinfo['date_min']}..{pinfo['date_max']} ({pinfo['n_common_days']}d, {pinfo['n_common_weeks']}w)",
                "Anchor t0": f"{pinfo['t0_hour']:02d}:00",
                "Depot E Share (150/50kW)": "Excluded (35% 15-52 km gaps)",
                "Pure Depot Day (150kW)": f"{pinfo['veh_day_lemma1_feas_600']:.1%}",
                "Mean kWh/km": f"{pinfo['mean_kwh_per_km']:.2f}",
                "Med Dwell (h)": f"{pinfo['median_daily_W_h']:.1f}",
                "Pairwise r": "—",
                "VarRatio (Strat/Indep)": "—",
                "n_eff (SC/UC)": "—",
            })
    t2_df = pd.DataFrame(t2_rows)
    t2_df.to_csv(os.path.join(out_tbl_dir, "Table2_Fleet_Audit_and_Params.csv"), index=False)

    def build_main_table(chg_kw):
        rows = []
        dp_tag = f"{int(chg_kw)}kW"
        for eps in [0.05, 0.10]:
            rel = int(round((1 - eps) * 100))
            for fid in primary_fids:
                sf = frontier_df[(frontier_df["charger_kw"] == chg_kw) & (frontier_df["fleet_id"] == fid) & (frontier_df["eps"] == eps)]
                M_f = int(sf["M_f"].iloc[0])
                N_h = max(1, int(math.ceil(0.5 * M_f)))
                s10 = sens_df[(sens_df["fleet_id"] == fid) & (sens_df["eps"] == eps) & (sens_df["N"] == M_f) & (sens_df["case"] == f"delta_prep_10m_{dp_tag}")]
                s30 = sens_df[(sens_df["fleet_id"] == fid) & (sens_df["eps"] == eps) & (sens_df["N"] == M_f) & (sens_df["case"] == f"delta_prep_30m_{dp_tag}")]
                lam_val = (s30["G_sync_SC"].iloc[0] - s10["G_sync_SC"].iloc[0]) / 20.0 if (len(s10) > 0 and len(s30) > 0) else np.nan
                for N_tag, N_val in [("Full", M_f), ("Half", N_h)]:
                    sub = sf[sf["N"] == N_val]
                    if len(sub) == 0:
                        continue
                    r = sub.iloc[0]
                    def cz(v):
                        return 0.0 if (np.isfinite(v) and abs(v) < 1e-4) else v
                    rows.append({
                        "Rel": f"{rel}%",
                        "Fleet": f"F{fid}",
                        "Ports": f"{N_tag} ({N_val}/{M_f})",
                        "UC S/St/In (kW)": f"{r['G_sync_UC']:.0f}/{r['G_desync_strat_UC']:.0f}/{r['G_desync_indep_UC']:.0f}",
                        "ΔUC_Indep (%)": f"{cz(r['DeltaG_indep_UC']):+.0f} ({cz(r['Pi_indep_UC_pct']):+.1f}%)",
                        "SC S/St/In (kW)": f"{r['G_sync_SC']:.0f}/{r['G_desync_strat_SC']:.0f}/{r['G_desync_indep_SC']:.0f}",
                        "ΔSC_Strat (%)": f"{cz(r['DeltaG_strat_SC']):+.0f} ({cz(r['Pi_strat_SC_pct']):+.1f}%)",
                        "ΔSC_Indep (%)": f"{cz(r['DeltaG_indep_SC']):+.0f} ({cz(r['Pi_indep_SC_pct']):+.1f}%)",
                        "SC Indep 95%CI": f"[{cz(r['ci_dg_indep_sc_lo']):+.0f},{cz(r['ci_dg_indep_sc_hi']):+.0f}]" if np.isfinite(r["ci_dg_indep_sc_lo"]) else "n/a",
                        "OC (kW)": f"{r['G_sync_OC']:.0f}",
                        "Flex (%)": f"{r['DeltaG_flex']:.0f} ({r['Flex_saving_pct']:.1f}%)",
                        "Φ_in / Ψ": f"{r['Phi_indep']:.2f} / {r['Psi_online']:.2f}",
                        "LF (UC→SC)": f"{r['LF_sync_UC']:.2f}→{r['LF_sync_SC']:.2f}",
                        "Λ (kW/min)": f"{cz(lam_val):+.2f}" if (N_val == M_f and np.isfinite(lam_val)) else "—",
                        "IEC (UC→SC kVA)": f"{r['S_tr_sync_UC_kva']:.0f}→{r['S_tr_sync_SC_kva']:.0f}",
                    })
        return pd.DataFrame(rows)

    t3a_df = build_main_table(150.0)
    t3b_df = build_main_table(50.0)
    t3a_df.to_csv(os.path.join(out_tbl_dir, "Table3A_Main_150kW.csv"), index=False)
    t3b_df.to_csv(os.path.join(out_tbl_dir, "Table3B_Main_50kW.csv"), index=False)

    # Sensitivity Summary Table (95% Rel, N=M_f)
    t3c_rows = []
    cases_order = [
        "delta_prep_10m_150kW", "delta_prep_30m_150kW",
        "delta_prep_10m_50kW", "delta_prep_30m_50kW",
        "kappa_0.85", "kappa_1.15", "Bcap_450", "Bcap_750",
        "Pport_100", "Pport_300", "dwell_med_conf", "dt_30min",
        "weekly_7d_soc_150kW", "weekly_7d_soc_50kW",
    ]
    for cname in cases_order:
        cs = sens_df[(sens_df["case"] == cname) & (sens_df["eps"] == 0.05)]
        cs = cs[cs["N"] == cs["M_f"]]
        if len(cs) == 0:
            continue
        row_d = {"Sensitivity Case": cname}
        for fid in primary_fids:
            sub_f = cs[cs["fleet_id"] == fid]
            if len(sub_f) > 0:
                rf = sub_f.iloc[0]
                row_d[f"F{fid} G_SC (ΔIndep%)"] = f"{rf['G_sync_SC']:.0f} ({rf['Pi_indep_SC_pct']:+.1f}%)" if np.isfinite(rf["G_sync_SC"]) else "n/a"
            else:
                row_d[f"F{fid} G_SC (ΔIndep%)"] = "—"
        t3c_rows.append(row_d)
    t3c_df = pd.DataFrame(t3c_rows)
    t3c_df.to_csv(os.path.join(out_tbl_dir, "Table3C_Sensitivity_Matrix.csv"), index=False)

    md_lines = [
        "# V13 Real-Data Empirical Tables Summary (DT-CARGO v2, Periodic Hybrid + Dual-Layer Counterfactuals)\n",
        "## Table 1: Literature Comparison Matrix\n",
        t1_df.to_markdown(index=False),
        "\n\n## Table 2: Six-Fleet Telemetry Audit (F1-F5 Primary Included, F6 Excluded) & Synchronization Diagnostics\n",
        t2_df.to_markdown(index=False),
        "\n\n## Table 3A: Primary Fast/Multi-Shift Regime (P_port = 150 kW) — 2x2 & Dual-Layer Results\n",
        t3a_df.to_markdown(index=False),
        "\n\n## Table 3B: Overnight Slow-Charging Regime (P_port = 50 kW) — 2x2 & Dual-Layer Results\n",
        t3b_df.to_markdown(index=False),
        "\n\n## Table 3C: Full Sensitivity & 7-Day Periodic Weekly-SOC Robustness Matrix (95% Rel., N=M)\n",
        t3c_df.to_markdown(index=False),
        "\n\n## Table 3D: Odd/Even-Week Out-of-Sample Reliability Cross-Validation (150 kW & 50 kW)\n",
        oddeven_df.to_markdown(index=False),
        "\n\n## Table 3E: Tightened Periodic CWEPT Power-Wall vs. Port-Wall Bottleneck Summary\n",
        cwept_df.to_markdown(index=False),
    ]
    with open(os.path.join(out_tbl_dir, "ALL_TABLES_V13.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print("[s06-V13] Saved Table 1, Table 2, Table 3A-3E & ALL_TABLES_V13.md!")


def run_s06(cfg_path):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proj_root = resolve_project_root(cfg)
    proc_dir = os.path.join(proj_root, "data_processed")
    out_tbl_dir = os.path.join(proj_root, "outputs", "tables")
    out_fig_dir = os.path.join(proj_root, "outputs", "figures")
    os.makedirs(out_fig_dir, exist_ok=True)
    primary_fids = cfg["primary_fleets"]

    blocks_df = pd.read_parquet(os.path.join(proc_dir, "op_day_blocks.parquet"))
    panel_days_df = pd.read_parquet(os.path.join(proc_dir, "common_panel_days.parquet"))
    with open(os.path.join(proc_dir, "s01_audit_meta.json"), "r", encoding="utf-8") as f:
        s01_meta = json.load(f)
    with open(os.path.join(proc_dir, "s02_sync_diagnostics.json"), "r", encoding="utf-8") as f:
        s02_diag = json.load(f)

    npz = np.load(os.path.join(proc_dir, "s02_tensors_and_perms.npz"))
    plot_cache = np.load(os.path.join(proc_dir, "s02_plot_cache.npz"))
    rep_traces = np.load(os.path.join(proc_dir, "s05_rep_day_traces.npz"))

    frontier_df = pd.read_csv(os.path.join(out_tbl_dir, "frontier_summary.csv"))
    sens_df = pd.read_csv(os.path.join(out_tbl_dir, "sensitivity_summary.csv"))
    oddeven_df = pd.read_csv(os.path.join(out_tbl_dir, "oddeven_cv_summary.csv"))
    cwept_df = pd.read_csv(os.path.join(out_tbl_dir, "cwept_bottleneck_summary.csv"))
    cost_df = pd.read_csv(os.path.join(out_tbl_dir, "cost_ratio_transformer.csv"))
    cf_df = pd.read_csv(os.path.join(out_tbl_dir, "coincidence_scaling.csv"))

    make_fig1(blocks_df, panel_days_df, s01_meta, npz, primary_fids, out_fig_dir)
    make_fig2(rep_traces, s01_meta, out_fig_dir)
    make_fig3(s02_diag, plot_cache, npz, primary_fids, out_fig_dir)
    make_fig4(frontier_df, primary_fids, out_fig_dir)
    make_fig5(cf_df, rep_traces, s01_meta, out_fig_dir)
    make_fig6(frontier_df, cost_df, s02_diag, primary_fids, out_fig_dir)
    make_graphical_abstract(frontier_df, cf_df, rep_traces, primary_fids, out_fig_dir)
    generate_markdown_tables_v13(s01_meta, s02_diag, frontier_df, sens_df, oddeven_df, cwept_df, cost_df, primary_fids, out_tbl_dir)
    print("[s06-V13] ALL 6 FIGURES + GRAPHICAL ABSTRACT + ALL TABLES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    cfg_p = DEFAULT_CFG_PATH
    run_s06(cfg_p)
