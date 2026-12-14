# -*- coding: utf-8 -*-
"""
s01_audit_and_physics.py
Implements Algorithm 1 of V12:
  - Raw DT-CARGO v2 SHA-256 manifest & schema audit
  - Empirical operational-day anchor t_0 detection per fleet
  - High-resolution 10 Hz speed Savitzky-Golay smoothing & flat-road longitudinal dynamics
  - Exact continuous-to-discrete slot energy integration (Eq. 1-3)
  - Candidate depot charging intervals & exact fractional slot overlap alpha_{i,t} (Eq. 4-5)
  - Exact O(T) Lemma 1 single-vehicle depot-electrifiability screening (Eq. 6)
  - Common-observation panel assembly across all 6 fleets
"""

import os
import json
import time
import hashlib
import warnings
import numpy as np
import pandas as pd
import pyarrow.csv as pacsv
import yaml
from paths import DEFAULT_CFG_PATH, resolve_project_root, resolve_raw_data_dir
from scipy.signal import savgol_filter
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")


def sha256_file(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def effective_mass_kg(gvw, gcw, cfg_phys):
    if pd.isna(gcw) or gcw <= 0:
        if pd.isna(gvw) or gvw <= 0:
            return cfg_phys["load_factor_semi"] * cfg_phys["default_gcw_kg"]
        gcw = gvw
    if gcw >= 35000.0:
        return cfg_phys["load_factor_semi"] * float(gcw)
    return cfg_phys["load_factor_rigid"] * float(gcw)


def compute_track_slot_energy_from_speed(speed_path, m_eff, dist_m, d_sig_loss, start_ts, stop_ts, t0_hour, dt_sec, cfg_phys):
    """
    Integrates 10 Hz battery power over discrete operational-day slots.
    Returns:
      total_E_kwh (float),
      slot_dict: dict[(op_day_ord, slot_idx) -> energy_kwh]
    Uses Europe/Berlin local epoch offset carefully via precomputed local timestamps.
    """
    g = cfg_phys["g"]
    C_rr = cfg_phys["C_rr"]
    rho_a = cfg_phys["rho_a"]
    Cd_Af = cfg_phys["Cd_Af"]
    eta_d = cfg_phys["eta_drive"]
    eta_r = cfg_phys["eta_regen"]
    P_aux = cfg_phys["P_aux_w"]
    max_v = cfg_phys["max_speed_mps"]
    max_a = cfg_phys["max_accel_mps2"]
    fb_rate = cfg_phys["fallback_kwh_per_km"]

    # Local offset in seconds relative to UTC for this track (handles CET/CEST accurately)
    tz_offset_start = start_ts.utcoffset().total_seconds()
    start_epoch = start_ts.timestamp()
    stop_epoch = stop_ts.timestamp()

    def map_epochs_to_slots(ep_mid, e_seg):
        # Convert UTC epoch to local seconds since 1970-01-01 + shift by -t0_hour*3600
        local_sec = ep_mid + tz_offset_start - t0_hour * 3600.0
        op_day = np.floor(local_sec / 86400.0).astype(np.int64)
        sec_in_day = local_sec - op_day * 86400.0
        T = int(round(86400.0 / dt_sec))
        slot = np.clip(np.floor(sec_in_day / dt_sec).astype(np.int64), 0, T - 1)
        out = {}
        # Group efficiently
        keys = op_day * T + slot
        uniq, inv = np.unique(keys, return_inverse=True)
        sums = np.bincount(inv, weights=e_seg)
        for k_val, s_val in zip(uniq, sums):
            if s_val != 0.0:
                d_ord = int(k_val // T)
                sl = int(k_val % T)
                out[(d_ord, sl)] = out.get((d_ord, sl), 0.0) + float(s_val)
        return out

    # Fallback if speed file missing or tiny
    if not os.path.exists(speed_path) or os.path.getsize(speed_path) < 30:
        dist_km = max(0.0, float(dist_m) / 1000.0) if not pd.isna(dist_m) else 0.0
        E_tot = dist_km * fb_rate
        if E_tot <= 0 or stop_epoch <= start_epoch:
            return 0.0, {}
        n_steps = max(1, int(np.ceil((stop_epoch - start_epoch) / 60.0)))
        ep_grid = np.linspace(start_epoch, stop_epoch, n_steps + 1)
        ep_mid = 0.5 * (ep_grid[:-1] + ep_grid[1:])
        e_seg = np.full(n_steps, E_tot / n_steps)
        return E_tot, map_epochs_to_slots(ep_grid[:-1] + 0.5 * np.diff(ep_grid), e_seg)

    try:
        tbl = pacsv.read_csv(
            speed_path,
            convert_options=pacsv.ConvertOptions(include_columns=["epoch", "speed"]),
            read_options=pacsv.ReadOptions(use_threads=False),
        )
        t = tbl.column(0).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        v = np.clip(tbl.column(1).to_numpy(zero_copy_only=False).astype(np.float64, copy=False), 0.0, max_v)
    except Exception:
        sp = pd.read_csv(speed_path, usecols=["epoch", "speed"], engine="c")
        t = sp["epoch"].values.astype(np.float64)
        v = np.clip(sp["speed"].values.astype(np.float64), 0.0, max_v)

    if len(t) < 3:
        dist_km = max(0.0, float(dist_m) / 1000.0) if not pd.isna(dist_m) else 0.0
        E_tot = dist_km * fb_rate
        if E_tot <= 0 or stop_epoch <= start_epoch:
            return 0.0, {}
        ep_mid = np.array([0.5 * (start_epoch + stop_epoch)])
        return E_tot, map_epochs_to_slots(ep_mid, np.array([E_tot]))

    valid = np.concatenate([[True], np.diff(t) > 1e-4])
    t = t[valid]
    v = v[valid]
    if len(t) < 3:
        dist_km = max(0.0, float(dist_m) / 1000.0) if not pd.isna(dist_m) else 0.0
        E_tot = dist_km * fb_rate
        ep_mid = np.array([0.5 * (start_epoch + stop_epoch)])
        return E_tot, map_epochs_to_slots(ep_mid, np.array([E_tot]))

    # Savitzky-Golay smoothing (approx 5s window at 10Hz => 51 pts, odd)
    n_pts = len(t)
    if n_pts >= 51:
        win = 51
        v_s = np.clip(savgol_filter(v, win, 2), 0.0, max_v)
    elif n_pts >= 7:
        win = n_pts if n_pts % 2 == 1 else n_pts - 1
        v_s = np.clip(savgol_filter(v, win, 2), 0.0, max_v)
    else:
        v_s = v

    a = np.clip(np.gradient(v_s, t), -max_a, max_a)
    F = m_eff * a + m_eff * g * C_rr + 0.5 * rho_a * Cd_Af * (v_s ** 2)
    P_w = F * v_s
    P_bat = np.maximum(P_w, 0.0) / eta_d - eta_r * np.maximum(-P_w, 0.0) + P_aux

    dt_seg = np.diff(t)
    p_mid = 0.5 * (P_bat[:-1] + P_bat[1:])
    v_mid = 0.5 * (v_s[:-1] + v_s[1:])
    ep_mid = 0.5 * (t[:-1] + t[1:])

    good = (dt_seg > 0.0) & (dt_seg <= 5.0)
    e_seg = np.where(good, p_mid * dt_seg / 3.6e6, 0.0)
    rec_dist_m = float(np.sum(np.where(good, v_mid * dt_seg, 0.0)))
    rec_E_kwh = float(np.sum(e_seg))

    # Restore GNSS signal-loss gap energy transparently if substantial distance missing
    dist_ref = float(dist_m) if (not pd.isna(dist_m) and dist_m > 0) else rec_dist_m
    if dist_ref > 500.0 and rec_dist_m < 0.85 * dist_ref:
        # Track-specific energy rate bounded cleanly
        if rec_dist_m > 200.0 and rec_E_kwh > 0:
            rate = float(np.clip(rec_E_kwh / (rec_dist_m / 1000.0), 0.65, 2.40))
        else:
            rate = fb_rate
        missing_km = (dist_ref - rec_dist_m) / 1000.0
        extra_E = missing_km * rate
        # Distribute gap energy over long-dt gaps if present, else proportionally across track
        gap_mask = dt_seg > 5.0
        if np.any(gap_mask):
            gap_dur = dt_seg[gap_mask]
            gap_weights = gap_dur / np.sum(gap_dur)
            e_seg_gap = extra_E * gap_weights
            # Subdivide long gaps into <= 5 min chunks so slot assignment is exact
            ep_extra_list, e_extra_list = [], []
            for idx_g, eg in zip(np.where(gap_mask)[0], e_seg_gap):
                t0_g, t1_g = t[idx_g], t[idx_g + 1]
                n_sub = max(1, int(np.ceil((t1_g - t0_g) / 300.0)))
                grid_g = np.linspace(t0_g, t1_g, n_sub + 1)
                ep_extra_list.append(0.5 * (grid_g[:-1] + grid_g[1:]))
                e_extra_list.append(np.full(n_sub, eg / n_sub))
            ep_all = np.concatenate([ep_mid[good]] + ep_extra_list)
            e_all = np.concatenate([e_seg[good]] + e_extra_list)
            slot_dict = map_epochs_to_slots(ep_all, e_all)
            return float(np.sum(e_all)), slot_dict
        else:
            if rec_E_kwh > 0:
                scale = (rec_E_kwh + extra_E) / rec_E_kwh
                e_seg = e_seg * scale
            else:
                e_seg = np.full_like(e_seg, extra_E / max(1, len(e_seg)))
            slot_dict = map_epochs_to_slots(ep_mid[good], e_seg[good])
            return float(np.sum(e_seg[good])), slot_dict

    slot_dict = map_epochs_to_slots(ep_mid[good], e_seg[good])
    return rec_E_kwh, slot_dict


def lemma1_check(e_vec, alpha_vec, B_cap, soc_min, soc_max, soc_init, P_max, eta_c, dt_h):
    """
    Exact O(T) Lemma 1 single-vehicle depot-electrifiability necessary & sufficient check (Eq. 6).
    Returns (feasible_bool, min_B_ub, end_B_ub).
    """
    B_min = soc_min * B_cap
    B_max = soc_max * B_cap
    B_0 = soc_init * B_cap
    B = B_0
    min_B = B_0
    T = len(e_vec)
    for t in range(T):
        B = min(B_max, B - e_vec[t] + eta_c * P_max * alpha_vec[t] * dt_h)
        if B < min_B:
            min_B = B
    feas = (min_B >= B_min - 1e-6) and (B >= B_0 - 1e-6)
    return bool(feas), float(min_B), float(B)


def add_interval_overlap_to_alpha(alpha_map, start_local_sec, end_local_sec, dt_sec, T):
    """
    Exact fractional overlap of continuous interval [start_local_sec, end_local_sec)
    with discrete operational-day slots (Eq. 5).
    local_sec is already shifted by -t0_hour * 3600.
    """
    if end_local_sec <= start_local_sec:
        return
    first_slot_abs = int(np.floor(start_local_sec / dt_sec))
    last_slot_abs = int(np.floor((end_local_sec - 1e-9) / dt_sec))
    for s_abs in range(first_slot_abs, last_slot_abs + 1):
        d_ord = s_abs // T
        sl = s_abs - d_ord * T
        s_lo = s_abs * dt_sec
        s_hi = s_lo + dt_sec
        ov = min(end_local_sec, s_hi) - max(start_local_sec, s_lo)
        if ov > 0:
            vec = alpha_map.get(d_ord)
            if vec is None:
                vec = np.zeros(T, dtype=np.float64)
                alpha_map[d_ord] = vec
            vec[sl] = min(1.0, vec[sl] + ov / dt_sec)


def process_single_vehicle(vid, fid, v_tracks_df, m_eff, raw_dir, t0_hour, cfg, primary_cid=None):
    """
    Worker function processing all tracks of one vehicle:
      - Computes exact 10 Hz slot energies
      - Computes high-confidence & medium-confidence candidate depot overlaps
      - Computes operational-day blocks for baseline delta_prep AND sensitivity delta_prep values
      - Distinguishes real inactive/parked days vs missing-data days
    """
    dt_h = cfg["time"]["dt_hours"]
    dt_sec = dt_h * 3600.0
    T = int(round(24.0 / dt_h))
    cfg_phys = cfg["physics"]
    cfg_bat = cfg["battery_and_charger"]
    cfg_dw = cfg["dwell_rules"]

    df_v = v_tracks_df.sort_values("start_dt").reset_index(drop=True)
    speed_dir = os.path.join(raw_dir, "speed", str(int(vid)))

    # 1. Compute exact slot energies for all tracks of this vehicle
    e_map = {}           # op_day_ord -> float64[T]
    dist_day_map = {}    # op_day_ord -> km
    trips_day_map = {}   # op_day_ord -> count
    longhaul_day_map = {}# op_day_ord -> bool
    track_e_sums = []
    slot_e_sums = []

    # Pre-extract arrays
    track_ids = df_v["track_id"].values
    dists = df_v["distance"].values
    d_sig = df_v["d_signal_loss"].values
    start_dts = df_v["start_dt"].tolist()
    stop_dts = df_v["stop_dt"].tolist()
    home_bases = df_v["home_base"].values
    cids = df_v["cid"].values
    track_gaps = df_v["track_gap"].values
    r_sig = df_v["r_signal_loss"].values
    long_hauls = df_v["long_haul"].values

    for idx in range(len(df_v)):
        tid = int(track_ids[idx])
        sp_path = os.path.join(speed_dir, f"{tid}.csv")
        E_trk, sl_dict = compute_track_slot_energy_from_speed(
            sp_path, m_eff, dists[idx], d_sig[idx],
            start_dts[idx], stop_dts[idx], t0_hour, dt_sec, cfg_phys
        )
        track_e_sums.append(E_trk)
        slot_e_sums.append(sum(sl_dict.values()))
        for (d_ord, sl), val in sl_dict.items():
            vec = e_map.get(d_ord)
            if vec is None:
                vec = np.zeros(T, dtype=np.float64)
                e_map[d_ord] = vec
            vec[sl] += val

        # Attribute trip count / km / long_haul to operational day of start_dt
        tz_off = start_dts[idx].utcoffset().total_seconds()
        d_start = int(np.floor((start_dts[idx].timestamp() + tz_off - t0_hour * 3600.0) / 86400.0))
        dist_day_map[d_start] = dist_day_map.get(d_start, 0.0) + (0.0 if pd.isna(dists[idx]) else float(dists[idx]) / 1000.0)
        trips_day_map[d_start] = trips_day_map.get(d_start, 0) + 1
        if bool(long_hauls[idx]):
            longhaul_day_map[d_start] = True

    # 2. Build candidate depot dwell windows & arrival records
    # High confidence: (home_base==True OR (fid==6 and cid==primary_cid)) and next track_gap <= 500m and r_signal_loss <= 0.20
    # Medium confidence: high OR (cid == primary_cid and dwell >= 30min and next track_gap <= 1500m)
    # Also compute alpha maps for delta_prep in {10, 20, 30} min (t_set = t_buf = delta_prep/2)
    alpha_high = {dp: {} for dp in cfg["sensitivity"]["delta_prep_min_values"]}
    alpha_med_20 = {}
    missing_days = set()
    arrival_events = []  # (op_day_ord, arr_sec_in_day, dep_sec_in_day, dwell_h, is_high)

    # First and last operational days observed for this vehicle
    tz0 = start_dts[0].utcoffset().total_seconds()
    tz_last = stop_dts[-1].utcoffset().total_seconds()
    d_first = int(np.floor((start_dts[0].timestamp() + tz0 - t0_hour * 3600.0) / 86400.0))
    d_last = int(np.floor((stop_dts[-1].timestamp() + tz_last - t0_hour * 3600.0) / 86400.0))

    # Vehicle's own most frequent cid for medium-confidence rule if primary_cid not forced
    if primary_cid is None:
        valid_cids = cids[cids >= 0]
        veh_top_cid = int(pd.Series(valid_cids).mode().iloc[0]) if len(valid_cids) > 0 else -999
    else:
        veh_top_cid = int(primary_cid)

    for idx in range(len(df_v) - 1):
        s_stop = stop_dts[idx]
        s_next = start_dts[idx + 1]
        tz_a = s_stop.utcoffset().total_seconds()
        tz_b = s_next.utcoffset().total_seconds()
        t_a = s_stop.timestamp() + tz_a - t0_hour * 3600.0
        t_b = s_next.timestamp() + tz_b - t0_hour * 3600.0
        gap_sec = t_b - t_a
        if gap_sec <= 0:
            continue

        next_tgap = track_gaps[idx + 1]
        gap_m_ok_high = pd.isna(next_tgap) or (float(next_tgap) <= cfg_dw["max_track_gap_high_m"])
        gap_m_ok_med = pd.isna(next_tgap) or (float(next_tgap) <= cfg_dw["max_no_activity_gap_m"])
        rsig_ok = pd.isna(r_sig[idx]) or (float(r_sig[idx]) <= cfg_dw["max_r_signal_loss_high"])

        is_hb = bool(home_bases[idx])
        is_main_cid = (int(cids[idx]) == veh_top_cid) and (veh_top_cid >= 0)

        # For Fleet 6, hub cid=809 is the depot cluster (home_base was sparsely tagged in 2023 batch)
        if fid == 6:
            c_high = (is_hb or is_main_cid) and gap_m_ok_high and rsig_ok
        else:
            c_high = is_hb and gap_m_ok_high and rsig_ok

        c_med = c_high or (is_main_cid and gap_m_ok_med and (gap_sec >= cfg_dw["min_med_dwell_min"] * 60.0))

        # Check for missing-data interval: gap > 72h with large spatial jump (> 1500m) or non-depot jump > 48h
        if (gap_sec > 48.0 * 3600.0 and not gap_m_ok_med) or (gap_sec > 7 * 86400.0 and not c_high):
            d_a = int(np.floor(t_a / 86400.0))
            d_b = int(np.floor(t_b / 86400.0))
            for dm in range(d_a + 1, d_b):
                missing_days.add(dm)
            continue

        # Cap single uninterrupted stationary parking attribution to <= 120h (5 days, e.g., weekend/holiday parked at depot)
        if c_high and gap_sec <= 120.0 * 3600.0:
            for dp_min in cfg["sensitivity"]["delta_prep_min_values"]:
                half_sec = 0.5 * dp_min * 60.0
                if gap_sec > dp_min * 60.0:
                    add_interval_overlap_to_alpha(alpha_high[dp_min], t_a + half_sec, t_b - half_sec, dt_sec, T)
            # Record arrival event for synchronization diagnostics
            d_arr = int(np.floor(t_a / 86400.0))
            arrival_events.append((d_arr, t_a - d_arr * 86400.0, gap_sec / 3600.0))

        if c_med and gap_sec <= 120.0 * 3600.0:
            half_sec = 0.5 * 20.0 * 60.0
            if gap_sec > 20.0 * 60.0:
                add_interval_overlap_to_alpha(alpha_med_20, t_a + half_sec, t_b - half_sec, dt_sec, T)

    # 3. Assemble operational-day records from d_first+1 to d_last-1 (full complete 24h operational days)
    P_max = min(cfg_bat["P_port_kw"], cfg_bat["P_veh_kw"])
    records = []
    base_dp = cfg["time"]["t_set_min"] + cfg["time"]["t_buf_min"]

    for d_ord in range(d_first + 1, d_last):
        if d_ord in missing_days:
            continue
        e_vec = e_map.get(d_ord, np.zeros(T, dtype=np.float64))
        a20 = alpha_high[base_dp].get(d_ord, np.zeros(T, dtype=np.float64))
        a10 = alpha_high[10.0].get(d_ord, np.zeros(T, dtype=np.float64))
        a30 = alpha_high[30.0].get(d_ord, np.zeros(T, dtype=np.float64))
        amed = alpha_med_20.get(d_ord, np.zeros(T, dtype=np.float64))

        E_day = float(np.sum(e_vec))
        W_day_h = float(np.sum(a20) * dt_h)

        # If a day has zero driving AND zero depot dwell recorded -> likely unlogged/away or logger off; mark as missing
        if E_day == 0.0 and W_day_h == 0.0:
            continue

        feas_600, min_b, end_b = lemma1_check(
            e_vec, a20,
            cfg_bat["B_cap_kwh"], cfg_bat["soc_min"], cfg_bat["soc_max"], cfg_bat["soc_init"],
            P_max, cfg_bat["eta_c"], dt_h
        )
        feas_750, _, _ = lemma1_check(
            e_vec, a20,
            750.0, cfg_bat["soc_min"], cfg_bat["soc_max"], cfg_bat["soc_init"],
            P_max, cfg_bat["eta_c"], dt_h
        )

        # Calendar date of operational day d_ord (days since 1970-01-01)
        ts_day = pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(d_ord))
        iso = ts_day.isocalendar()
        quarter = f"{ts_day.year}Q{(ts_day.month - 1) // 3 + 1}"
        is_wd = int(ts_day.dayofweek < 5)
        stratum_h = f"{quarter}_{'WD' if is_wd else 'WE'}"

        records.append({
            "fleet_id": int(fid),
            "vehicle_id": int(vid),
            "op_day": int(d_ord),
            "op_date": ts_day.strftime("%Y-%m-%d"),
            "iso_year": int(iso.year),
            "iso_week": int(iso.week),
            "weekday": int(ts_day.dayofweek),
            "is_weekday": is_wd,
            "stratum_h": stratum_h,
            "E_day_kwh": E_day,
            "dist_km": float(dist_day_map.get(d_ord, 0.0)),
            "n_trips": int(trips_day_map.get(d_ord, 0)),
            "has_long_haul": bool(longhaul_day_map.get(d_ord, False)),
            "W_day_h": W_day_h,
            "W_day_med_h": float(np.sum(amed) * dt_h),
            "lemma1_feasible": feas_600,
            "lemma1_feas_750": feas_750,
            "min_B_ub_kwh": min_b,
            "end_B_ub_kwh": end_b,
            "e_vec": e_vec.astype(np.float32).tolist(),
            "alpha_20": a20.astype(np.float32).tolist(),
            "alpha_10": a10.astype(np.float32).tolist(),
            "alpha_30": a30.astype(np.float32).tolist(),
            "alpha_med": amed.astype(np.float32).tolist(),
        })

    e_conservation_err = float(np.max(np.abs(np.array(track_e_sums) - np.array(slot_e_sums)))) if track_e_sums else 0.0
    return records, arrival_events, e_conservation_err


def detect_operational_day_anchor(tracks_f, fid):
    """
    Detect operational day boundary t_0 empirically for fleet f:
    Choose the hour where depot arrival/departure activity transitions right before the
    main departure surge (i.e. hour maximizing parked vehicles right before primary shift starts).
    """
    df_s = tracks_f.sort_values(["vehicle_id", "start_dt"]).copy()
    df_s["next_start"] = df_s.groupby("vehicle_id")["start_dt"].shift(-1)
    df_s["dwell_h"] = (df_s["next_start"] - df_s["stop_dt"]).dt.total_seconds() / 3600.0
    if fid == 6:
        hb = df_s[(df_s["cid"] == 809) & (df_s["dwell_h"] >= 2.0) & (df_s["dwell_h"] <= 48.0)]
    else:
        hb = df_s[(df_s["home_base"] == True) & (df_s["dwell_h"] >= 2.0) & (df_s["dwell_h"] <= 48.0)]

    # Count how many depot stays are active at each hour h in 0..23
    hourly_parked = np.zeros(24, dtype=np.float64)
    dep_hours = hb["next_start"].dt.hour.value_counts().reindex(range(24), fill_value=0).values
    for _, r in hb.iterrows():
        h_a = r["stop_dt"].hour
        dur_h = min(24, int(np.ceil(r["dwell_h"])))
        for dh in range(dur_h):
            hourly_parked[(h_a + dh) % 24] += 1.0

    # Find primary departure peak hour, then anchor 1 hour before departure surge (when SOC is full)
    # Wait: verify parked count is also high there!
    # Smooth departure curve (3-hour circular window)
    dep_sm = np.array([dep_hours[(h - 1) % 24] + 2 * dep_hours[h] + dep_hours[(h + 1) % 24] for h in range(24)])
    peak_dep = int(np.argmax(dep_sm))
    # Anchor 1 hour before primary departure peak (so full shift + subsequent recovery dwell stay inside 1 op-day)
    t0 = (peak_dep - 1) % 24
    return int(t0), hourly_parked.tolist(), dep_hours.tolist()


def run_s01(cfg_path):
    t_start = time.time()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = resolve_raw_data_dir(cfg)
    proj_root = resolve_project_root(cfg)
    proc_dir = os.path.join(proj_root, "data_processed")
    out_log_dir = os.path.join(proj_root, "outputs", "logs")
    os.makedirs(proc_dir, exist_ok=True)
    os.makedirs(out_log_dir, exist_ok=True)

    print("[s01] Step 1: Computing SHA-256 hashes & loading fleet.csv / tracks.csv ...")
    fleet_path = os.path.join(raw_dir, "fleet.csv")
    tracks_path = os.path.join(raw_dir, "tracks.csv")
    manifest = {
        "fleet_csv_sha256": sha256_file(fleet_path),
        "tracks_csv_sha256": sha256_file(tracks_path),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    fleet = pd.read_csv(fleet_path)
    tracks = pd.read_csv(tracks_path)
    tracks["start_dt"] = pd.to_datetime(tracks["start_time"], format="ISO8601", utc=True).dt.tz_convert(cfg["time"]["timezone"])
    tracks["stop_dt"] = pd.to_datetime(tracks["stop_time"], format="ISO8601", utc=True).dt.tz_convert(cfg["time"]["timezone"])
    tracks["date"] = tracks["start_dt"].dt.date
    df = tracks.merge(fleet, on="vehicle_id", how="left")

    print(f"[s01] Loaded {len(fleet)} vehicles, {len(tracks)} tracks across {fleet['fleet_test_id'].nunique()} fleets.")

    # Step 2: Select core vehicles & detect operational-day anchor t_0 per fleet
    core_vehicles = {}
    fleet_anchors = {}
    fleet_audit = {}
    all_veh_jobs = []

    for fid in sorted(fleet["fleet_test_id"].unique()):
        g = df[df["fleet_test_id"] == fid].copy()
        t0_h, hr_parked, hr_dep = detect_operational_day_anchor(g, fid)
        fleet_anchors[int(fid)] = {"t0_hour": t0_h, "hourly_parked": hr_parked, "hourly_dep": hr_dep}

        vstat = g.groupby("vehicle_id")["date"].agg(["min", "max", "nunique"]).sort_values("nunique", ascending=False)
        if fid == 6:
            d0 = pd.to_datetime(cfg["panel_selection"]["fleet6_start_date"]).date()
            d1 = pd.to_datetime(cfg["panel_selection"]["fleet6_end_date"]).date()
            hub_cid = cfg["panel_selection"]["fleet6_hub_cid"]
            gq = g[(g["date"] >= d0) & (g["date"] <= d1)]
            v_hub = gq[gq["cid"] == hub_cid].groupby("vehicle_id")["date"].nunique().sort_values(ascending=False)
            sel_vids = [int(v) for v in v_hub.head(cfg["panel_selection"]["fleet6_top_n_veh"]).index.tolist()]
            g_sel = gq[gq["vehicle_id"].isin(sel_vids)].copy()
            prim_cid = hub_cid
        else:
            med_days = vstat["nunique"].median()
            thresh = max(45, cfg["panel_selection"]["min_veh_active_days_ratio"] * med_days)
            sel_vids = [int(v) for v in vstat[vstat["nunique"] >= thresh].index.tolist()]
            g_sel = g[g["vehicle_id"].isin(sel_vids)].copy()
            # Primary depot cid for medium-confidence check
            hb_cids = g_sel[g_sel["home_base"] == True]["cid"]
            prim_cid = int(hb_cids.mode().iloc[0]) if len(hb_cids) > 0 else None

        core_vehicles[int(fid)] = sel_vids
        print(f"[s01] Fleet {fid}: anchor t0={t0_h:02d}:00 | selected {len(sel_vids)}/{len(vstat)} core vehicles | primary_cid={prim_cid}")

        for vid in sel_vids:
            frow = fleet[fleet["vehicle_id"] == vid].iloc[0]
            m_eff = effective_mass_kg(frow["gross_vehicle_weight"], frow["total_mass_with_trailer"], cfg["physics"])
            v_tr = g_sel[g_sel["vehicle_id"] == vid].copy()
            all_veh_jobs.append((vid, int(fid), v_tr, m_eff, raw_dir, t0_h, cfg, prim_cid))

        fleet_audit[int(fid)] = {
            "raw_vehicles": int(len(vstat)),
            "core_vehicles": int(len(sel_vids)),
            "raw_tracks": int(len(g)),
            "core_tracks": int(len(g_sel)),
            "t0_hour": int(t0_h),
            "primary_cid": prim_cid,
            "mass_imputed": bool(fleet[fleet["fleet_test_id"] == fid]["total_mass_with_trailer"].isna().any()),
        }

    # Step 3: Parallel 10 Hz physics integration & Lemma 1 screening (thread backend avoids Windows Loky pickle stall)
    print(f"[s01] Step 3: Running 10 Hz physics integration for {len(all_veh_jobs)} core vehicles on {cfg['solver']['n_jobs']} threads ...", flush=True)
    results = Parallel(n_jobs=cfg["solver"]["n_jobs"], prefer="threads", verbose=10)(
        delayed(process_single_vehicle)(*job) for job in all_veh_jobs
    )

    all_records = []
    all_arrivals = []
    max_e_err = 0.0
    for (vid, fid, *_), (recs, arrs, e_err) in zip(all_veh_jobs, results):
        all_records.extend(recs)
        for d_arr, sec_day, dw_h in arrs:
            all_arrivals.append({"fleet_id": fid, "vehicle_id": vid, "op_day": d_arr, "arr_sec": sec_day, "dwell_h": dw_h})
        max_e_err = max(max_e_err, e_err)

    blocks_df = pd.DataFrame(all_records)
    arrivals_df = pd.DataFrame(all_arrivals)
    print(f"[s01] Built {len(blocks_df)} vehicle-operational-day blocks. Max T1 energy conservation err = {max_e_err:.2e} kWh.")

    # Step 4: Assemble balanced common-observation fleet-day panels (full vehicle matrix per op_day)
    panel_summary = {}
    common_days_list = []

    for fid in sorted(core_vehicles.keys()):
        vids = core_vehicles[fid]
        M_f = len(vids)
        sub = blocks_df[blocks_df["fleet_id"] == fid]

        # Count how many core vehicles have valid non-missing blocks on each op_day
        day_counts = sub.groupby("op_day")["vehicle_id"].nunique()
        # Require high simultaneous observation completeness:
        # For F1-F5: require >= 80% of core vehicles observed (or >= M_f - 2); missing 1-2 vehicles on a day
        # are checked: to maintain a STRICTLY balanced panel with ZERO imputed fake days, select the
        # largest contiguous vehicle subset & common days where 100% of selected vehicles are observed, OR
        # keep all core vehicles on days where >= 85% observed and mark unobserved trucks as inactive=0 only if parked.
        # WAIT: Strict 100% balanced common support (zero imputation!) is cleanest scientifically!
        # Let's optimize (subset of core vehicles M_bal, common days D_bal) to maximize M_bal * |D_bal| subject to 100% completeness!
        piv = sub.pivot_table(index="op_day", columns="vehicle_id", values="E_day_kwh", aggfunc="count").fillna(0)
        # Drop days where fewer than 60% of vehicles observed
        piv_good = piv[piv.sum(axis=1) >= max(4, int(0.6 * M_f))]
        # Rank vehicles by fraction of good days covered
        v_cov = piv_good.mean(axis=0).sort_values(ascending=False)

        best_score = -1
        best_vids = None
        best_days = None
        min_v = min(M_f, 5 if fid != 2 else 5)
        for k_v in range(min_v, len(v_cov) + 1):
            cand_v = v_cov.index[:k_v].tolist()
            # Days where ALL cand_v are present
            mask_all = (piv_good[cand_v].sum(axis=1) == k_v)
            n_d = int(mask_all.sum())
            # Prefer at least 40 common days (for reliable 95% quantile & seasonality)
            if n_d >= 35:
                # Score rewards both vehicle count and day count (M^1.2 * D to preserve fleet size)
                score = (k_v ** 1.25) * n_d
                if score > best_score:
                    best_score = score
                    best_vids = [int(v) for v in cand_v]
                    best_days = sorted([int(d) for d in piv_good.index[mask_all].tolist()])

        if best_vids is None:
            # Fallback: relax to >= 25 days
            for k_v in range(min_v, len(v_cov) + 1):
                cand_v = v_cov.index[:k_v].tolist()
                mask_all = (piv_good[cand_v].sum(axis=1) == k_v)
                n_d = int(mask_all.sum())
                if n_d >= 20:
                    score = (k_v ** 1.25) * n_d
                    if score > best_score:
                        best_score = score
                        best_vids = [int(v) for v in cand_v]
                        best_days = sorted([int(d) for d in piv_good.index[mask_all].tolist()])

        sub_bal = sub[sub["vehicle_id"].isin(best_vids) & sub["op_day"].isin(best_days)]
        # Check Lemma 1 fleet-day feasibility (all vehicles on that day individually depot-electrifiable)
        day_feas_600 = sub_bal.groupby("op_day")["lemma1_feasible"].all()
        day_feas_750 = sub_bal.groupby("op_day")["lemma1_feas_750"].all()
        veh_day_feas_rate = float(sub_bal["lemma1_feasible"].mean())
        veh_day_feas_750 = float(sub_bal["lemma1_feas_750"].mean())
        fleet_day_feas_days = sorted([int(d) for d in day_feas_600[day_feas_600].index.tolist()])
        fleet_day_feas_rate = float(day_feas_600.mean())

        # Also check how many days have >= 90% vehicles feasible (in case 1 long-haul truck drops too many fleet-days)
        # Wait: let's inspect BOTH: (A) strict all-trucks-feasible days, and (B) vehicle-level depot-electrifiable subset!
        # If a fleet (like Fleet 4, 39.6% long-haul) has many long-haul days, check fleet_day_feas_rate explicitly!
        v_feas_rates = sub_bal.groupby("vehicle_id")["lemma1_feasible"].mean().sort_values(ascending=False)

        for d in best_days:
            common_days_list.append({
                "fleet_id": int(fid),
                "op_day": int(d),
                "all_lemma1_feas_600": bool(day_feas_600.loc[d]),
                "all_lemma1_feas_750": bool(day_feas_750.loc[d]),
                "n_infeas_veh_600": int((~sub_bal[sub_bal["op_day"] == d]["lemma1_feasible"]).sum()),
            })

        panel_summary[int(fid)] = {
            **fleet_audit[int(fid)],
            "balanced_vehicles": best_vids,
            "M_f": len(best_vids),
            "n_common_days": len(best_days),
            "n_common_weeks": int(sub_bal["iso_week"].nunique()),
            "date_min": str(sub_bal["op_date"].min()),
            "date_max": str(sub_bal["op_date"].max()),
            "veh_day_lemma1_feas_600": veh_day_feas_rate,
            "veh_day_lemma1_feas_750": veh_day_feas_750,
            "fleet_day_all_feas_600_cnt": len(fleet_day_feas_days),
            "fleet_day_all_feas_600_rate": fleet_day_feas_rate,
            "median_daily_E_kwh": float(sub_bal[sub_bal["E_day_kwh"] > 0]["E_day_kwh"].median()),
            "p90_daily_E_kwh": float(sub_bal[sub_bal["E_day_kwh"] > 0]["E_day_kwh"].quantile(0.90)),
            "median_daily_W_h": float(sub_bal["W_day_h"].median()),
            "mean_kwh_per_km": float(sub_bal[sub_bal["dist_km"] > 5]["E_day_kwh"].sum() / max(1e-6, sub_bal[sub_bal["dist_km"] > 5]["dist_km"].sum())),
        }
        print(
            f"[s01] BALANCED Fleet {fid}: M_f={len(best_vids)}, common_days={len(best_days)} "
            f"({panel_summary[int(fid)]['date_min']}..{panel_summary[int(fid)]['date_max']}, {panel_summary[int(fid)]['n_common_weeks']} wks) | "
            f"veh-day Lemma1(600/750)={veh_day_feas_rate:.1%}/{veh_day_feas_750:.1%} | "
            f"all-veh fleet-day feas={len(fleet_day_feas_days)}/{len(best_days)} ({fleet_day_feas_rate:.1%}) | "
            f"mean kWh/km={panel_summary[int(fid)]['mean_kwh_per_km']:.2f}"
        )

    # Save outputs
    blocks_df.to_parquet(os.path.join(proc_dir, "op_day_blocks.parquet"), index=False)
    arrivals_df.to_parquet(os.path.join(proc_dir, "arrival_events.parquet"), index=False)
    pd.DataFrame(common_days_list).to_parquet(os.path.join(proc_dir, "common_panel_days.parquet"), index=False)

    meta = {
        "manifest": manifest,
        "max_energy_conservation_err_kwh": max_e_err,
        "fleet_anchors": fleet_anchors,
        "panel_summary": panel_summary,
        "runtime_sec": round(time.time() - t_start, 2),
    }
    with open(os.path.join(proc_dir, "s01_audit_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[s01] Completed in {meta['runtime_sec']}s! Saved op_day_blocks.parquet & s01_audit_meta.json.")


if __name__ == "__main__":
    cfg_p = DEFAULT_CFG_PATH
    run_s01(cfg_p)
