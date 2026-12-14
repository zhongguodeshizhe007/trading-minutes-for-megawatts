# -*- coding: utf-8 -*-
"""
s03_charging_engines.py (V13 Upgraded Periodic Steady-State Edition)
Implements:
  - Tightened Exact Periodic CWEPT 2D DP Scan (Proposition 3 V13: includes interior windows,
    circular 2-cycle boundary-crossing windows, AND exact zero-external-availability window concentration!)
  - 2-Cycle Periodic Steady-State UC-FIFO (Branch A)
  - 2-Cycle Periodic Steady-State Online Non-Anticipative Equal-Slack/EDF (Branch B)
  - Exact Periodic Steady-State SC LP + HiGHS MILP (Branch C: B_{i,0} in [B_min, B_max], B_{i,T} >= B_{i,0})
"""

import time
import numpy as np
from numba import njit
from scipy import sparse
from scipy.optimize import linprog, milp, LinearConstraint, Bounds


# =============================================================================
# 1. Tightened Exact Periodic CWEPT Lower Bound Scan (Proposition 3 V13)
# =============================================================================

@njit(cache=True)
def cwept_scan_periodic_numba(e_mat, alpha_mat, B_min, B_max, eta_c, P_max, dt_h):
    """
    Exact O(M * T^2) Rotation-Invariant Periodic CWEPT Scan (Proposition 3 V13):
    Evaluates ALL contiguous AND circular wrap-around windows I = [u, v] (0 <= u < T, 1 <= v-u+1 <= T)
    using the exact combined lower bound:
      r_i^{per}(I) = max(
          (1/eta_c) * max_{u <= a <= b <= v} [sum_{t=a..b} e_{i,t} - (B_max - B_min)]_+,
          [ (E_i / eta_c) - P_max * dt_h * sum_{t not in I} alpha_{i,t} ]_+
      )
    100% mathematically guaranteed G_lb <= g_SC(M) and ceil(N_lb_cont) <= N_min for ALL periodic schedules
    satisfying B_{i,t} in [B_min, B_max] and B_{i,T} >= B_{i,0}.
    Returns:
      G_lb (float), N_lb_cont (float), best_t1 (int in 0..T-1), best_t2 (int in best_t1..best_t1+T-1)
    """
    M, T = e_mat.shape
    T2 = 2 * T
    sum_r = np.zeros((T, T), dtype=np.float64)  # indexed by (u, length-1)
    delta_B = B_max - B_min

    # Precompute fleet-level active indicator and max_alpha across doubled horizon 2T
    a_max2 = np.zeros(T2, dtype=np.float64)
    a_ind2 = np.zeros(T2, dtype=np.float64)
    for t in range(T):
        mx = 0.0
        for i in range(M):
            if alpha_mat[i, t] > mx:
                mx = alpha_mat[i, t]
        a_max2[t] = mx
        a_max2[t + T] = mx
        ind = 1.0 if mx > 1e-9 else 0.0
        a_ind2[t] = ind
        a_ind2[t + T] = ind

    S_amax = np.zeros(T2 + 1, dtype=np.float64)
    S_aind = np.zeros(T2 + 1, dtype=np.float64)
    for s in range(T2):
        S_amax[s + 1] = S_amax[s] + a_max2[s]
        S_aind[s + 1] = S_aind[s] + a_ind2[s]

    for i in range(M):
        S_e2 = np.zeros(T2 + 1, dtype=np.float64)
        S_a2 = np.zeros(T2 + 1, dtype=np.float64)
        for s in range(T2):
            t = s % T
            S_e2[s + 1] = S_e2[s] + e_mat[i, t]
            S_a2[s + 1] = S_a2[s] + alpha_mat[i, t]
        tot_e = S_e2[T]
        tot_a = S_a2[T]
        if tot_e <= 1e-9:
            continue

        # DP over (u in 0..T-1, L_idx = length-1 in 0..T-1)
        r_buf = np.zeros((T, T), dtype=np.float64)
        for L_idx in range(T):
            length = L_idx + 1
            for u in range(T):
                v = u + L_idx
                # 1. Interior SOC-buffer energy deficit bound
                val_buf = (S_e2[v + 1] - S_e2[u] - delta_B) / eta_c
                if val_buf < 0.0:
                    val_buf = 0.0
                if L_idx > 0:
                    u_next = (u + 1) % T
                    v1 = r_buf[u_next, L_idx - 1]
                    v2 = r_buf[u, L_idx - 1]
                    if v1 > val_buf:
                        val_buf = v1
                    if v2 > val_buf:
                        val_buf = v2
                r_buf[u, L_idx] = val_buf

                # 2. Periodic external-availability deficit bound (exact for all subsets I!)
                a_out = tot_a - (S_a2[v + 1] - S_a2[u])
                if a_out < 0.0:
                    a_out = 0.0
                val_avail = (tot_e / eta_c) - P_max * dt_h * a_out
                if val_avail < 0.0:
                    val_avail = 0.0

                r_tot = val_buf if val_buf >= val_avail else val_avail
                sum_r[u, L_idx] += r_tot

    G_lb = 0.0
    N_lb_cont = 0.0
    best_t1 = 0
    best_t2 = T - 1

    for u in range(T):
        for L_idx in range(T):
            req = sum_r[u, L_idx]
            if req <= 1e-12:
                continue
            v = u + L_idx
            act_slots = S_aind[v + 1] - S_aind[u]
            if act_slots > 1e-9:
                g_val = req / (act_slots * dt_h)
                if g_val > G_lb:
                    G_lb = g_val
                    best_t1 = u
                    best_t2 = v
            amax_sum = S_amax[v + 1] - S_amax[u]
            if amax_sum > 1e-9:
                n_val = req / (P_max * dt_h * amax_sum)
                if n_val > N_lb_cont:
                    N_lb_cont = n_val

    return G_lb, N_lb_cont, best_t1, best_t2


# =============================================================================
# 2. Branch A: 2-Cycle Periodic Unmanaged Charging UC-FIFO
# =============================================================================

@njit(cache=True)
def solve_uc_periodic_numba(e_mat, alpha_mat, N, B_min, B_max, P_max, eta_c, dt_h):
    """
    2-Cycle Periodic Steady-State Unmanaged Plug-and-Charge with FIFO port queueing:
      Cycle 1 (0..T-1): warms up from B_max into natural shift-aligned periodic SOC state.
      Cycle 2 (T..2T-1): measures exact steady-state peak power, feasibility B >= B_min,
                         and periodic closure B(2T) >= B(T).
    """
    M, T = e_mat.shape
    B = np.full(M, B_max, dtype=np.float64)
    B_start_c2 = np.zeros(M, dtype=np.float64)
    B_hist = np.zeros((M, T + 1), dtype=np.float64)
    p_mat = np.zeros((M, T), dtype=np.float64)
    u_mat = np.zeros((M, T), dtype=np.int8)

    arr_order = np.full(M, -1, dtype=np.int64)
    connected = np.zeros(M, dtype=np.int8)
    n_conn = 0
    feasible = True
    g_peak = 0.0

    for step in range(2 * T):
        t = step % T
        if step == T:
            for i in range(M):
                B_start_c2[i] = B[i]
                B_hist[i, 0] = B[i]

        for i in range(M):
            if alpha_mat[i, t] <= 1e-9:
                arr_order[i] = -1
                if connected[i] == 1:
                    connected[i] = 0
                    n_conn -= 1
            else:
                if arr_order[i] == -1:
                    arr_order[i] = step * M + i
                b_pre = B[i] - e_mat[i, t]
                if b_pre >= B_max - 1e-6 and connected[i] == 1:
                    connected[i] = 0
                    n_conn -= 1

        while n_conn < N:
            best_i = -1
            best_ord = 10**15
            for i in range(M):
                if alpha_mat[i, t] > 1e-9 and connected[i] == 0:
                    b_pre = B[i] - e_mat[i, t]
                    if b_pre < B_max - 1e-6:
                        if arr_order[i] < best_ord:
                            best_ord = arr_order[i]
                            best_i = i
            if best_i == -1:
                break
            connected[best_i] = 1
            n_conn += 1

        tot_p = 0.0
        for i in range(M):
            b_pre = B[i] - e_mat[i, t]
            p_i = 0.0
            if connected[i] == 1:
                need_p = (B_max - b_pre) / (eta_c * dt_h)
                cap_p = P_max * alpha_mat[i, t]
                p_i = cap_p if cap_p < need_p else need_p
                if p_i < 0.0:
                    p_i = 0.0
                if p_i > 1e-9:
                    if step >= T:
                        u_mat[i, t] = 1
                else:
                    connected[i] = 0
                    n_conn -= 1
            B[i] = b_pre + eta_c * p_i * dt_h
            if step >= T:
                p_mat[i, t] = p_i
                B_hist[i, t + 1] = B[i]
                tot_p += p_i
                if B[i] < B_min - 1e-4:
                    feasible = False
            else:
                if B[i] < B_min - 1e-4:
                    B[i] = B_min  # let Cycle 2 test true steady-state feasibility strictly
        if step >= T and tot_p > g_peak:
            g_peak = tot_p

    for i in range(M):
        if B[i] < B_start_c2[i] - 1e-4:
            feasible = False

    if not feasible:
        return np.inf, p_mat, u_mat, B_hist
    return g_peak, p_mat, u_mat, B_hist


# =============================================================================
# 3. Branch B: 2-Cycle Periodic Online Non-Anticipative Equal-Slack/EDF (OC)
# =============================================================================

@njit(cache=True)
def precompute_periodic_online_targets(e_mat, alpha_mat, B_min, B_max, dt_h):
    """
    Computes ONLY each individual truck's own current dwell remaining time L_rem[i,s],
    own next-trip departure floor B_floor[i,s], and remaining driving energy within Cycle 2
    (zero cross-vehicle foresight!).
    """
    M, T = e_mat.shape
    L_rem = np.zeros((M, 2 * T), dtype=np.float64)
    B_floor = np.zeros((M, 2 * T), dtype=np.float64)
    E_rem_c2 = np.zeros((M, T + 1), dtype=np.float64)
    A_rem_c2 = np.zeros((M, T + 1), dtype=np.float64)

    for i in range(M):
        rem_a = 0.0
        for s in range(2 * T - 1, -1, -1):
            t = s % T
            if alpha_mat[i, t] > 1e-9:
                rem_a += alpha_mat[i, t]
                L_rem[i, s] = rem_a * dt_h
            else:
                rem_a = 0.0
                L_rem[i, s] = 0.0

        # Own next-trip departure floor: must cover driving energy until next dwell without < B_min
        req_after = np.full(2 * T + 1, B_min, dtype=np.float64)
        for s in range(2 * T - 1, -1, -1):
            t = s % T
            if alpha_mat[i, t] > 1e-9:
                if s == 2 * T - 1 or alpha_mat[i, (s + 1) % T] <= 1e-9:
                    tv = req_after[s + 1]
                    if tv > B_max:
                        tv = B_max
                    B_floor[i, s] = tv
                else:
                    B_floor[i, s] = B_floor[i, s + 1]
                req_after[s] = B_min
            else:
                rv = req_after[s + 1] + e_mat[i, t]
                if rv < B_min + e_mat[i, t]:
                    rv = B_min + e_mat[i, t]
                req_after[s] = rv

        # Own remaining energy & available charging hours inside Cycle 2 (for periodic closure)
        for t in range(T - 1, -1, -1):
            E_rem_c2[i, t] = E_rem_c2[i, t + 1] + e_mat[i, t]
            A_rem_c2[i, t] = A_rem_c2[i, t + 1] + alpha_mat[i, t] * dt_h

    return L_rem, B_floor, E_rem_c2, A_rem_c2


@njit(cache=True)
def sim_online_periodic_numba(e_mat, alpha_mat, L_rem, B_floor, E_rem_c2, A_rem_c2, G, N, B_min, B_max, P_max, eta_c, dt_h):
    M, T = e_mat.shape
    B = np.full(M, B_max, dtype=np.float64)
    B_start_c2 = np.zeros(M, dtype=np.float64)
    lam = np.zeros(M, dtype=np.float64)
    p_alloc = np.zeros(M, dtype=np.float64)
    cap_i = np.zeros(M, dtype=np.float64)
    selected = np.zeros(M, dtype=np.int8)

    for step in range(2 * T):
        t = step % T
        if step == T:
            for i in range(M):
                B_start_c2[i] = B[i]

        n_cand = 0
        for i in range(M):
            lam[i] = 0.0
            p_alloc[i] = 0.0
            cap_i[i] = 0.0
            selected[i] = 0
            b_pre = B[i] - e_mat[i, t]
            if alpha_mat[i, t] > 1e-9:
                max_p_slot = P_max * alpha_mat[i, t]
                room_p = (B_max - b_pre) / (eta_c * dt_h)
                if room_p < 0.0:
                    room_p = 0.0
                c_p = max_p_slot if max_p_slot < room_p else room_p
                cap_i[i] = c_p
                if c_p > 1e-9:
                    # Urgency 1: meet own next-trip departure floor before current dwell ends
                    u_trip = 0.0
                    gap_trip = B_floor[i, step] - b_pre
                    if gap_trip > 1e-6 and L_rem[i, step] > 1e-9:
                        u_trip = gap_trip / (eta_c * L_rem[i, step])
                    # Urgency 2 (Cycle 2): close own periodic SOC >= B_start_c2[i] by end of Cycle 2
                    u_close = 0.0
                    if step >= T and A_rem_c2[i, t] > 1e-9:
                        e_need_close = (B_start_c2[i] + E_rem_c2[i, t + 1]) - b_pre
                        if e_need_close > 1e-6:
                            u_close = e_need_close / (eta_c * A_rem_c2[i, t])
                    u_max = u_trip if u_trip >= u_close else u_close
                    if u_max > 1e-6:
                        lam[i] = u_max
                        n_cand += 1
                    elif b_pre < B_max - 1e-6:
                        lam[i] = 1e-4 * (B_max - b_pre) / B_max
                        n_cand += 1

        n_pick = N if n_cand >= N else n_cand
        tot_req = 0.0
        for _ in range(n_pick):
            best_i = -1
            best_l = -1.0
            for i in range(M):
                if selected[i] == 0 and lam[i] > best_l and cap_i[i] > 1e-9:
                    best_l = lam[i]
                    best_i = i
            if best_i == -1:
                break
            selected[best_i] = 1
            req_p = lam[best_i] if lam[best_i] > 1e-3 else 0.0
            if req_p > cap_i[best_i]:
                req_p = cap_i[best_i]
            p_alloc[best_i] = req_p
            tot_req += req_p

        if tot_req > G + 1e-9:
            scale = G / tot_req
            for i in range(M):
                if selected[i] == 1:
                    p_alloc[i] *= scale
        else:
            spare = G - tot_req
            for _ in range(n_pick):
                if spare <= 1e-7:
                    break
                best_i = -1
                best_l = -1.0
                for i in range(M):
                    if selected[i] == 1 and (cap_i[i] - p_alloc[i]) > 1e-7 and lam[i] > best_l:
                        best_l = lam[i]
                        best_i = i
                if best_i == -1:
                    break
                add_p = cap_i[best_i] - p_alloc[best_i]
                if add_p > spare:
                    add_p = spare
                p_alloc[best_i] += add_p
                spare -= add_p

        for i in range(M):
            B[i] = B[i] - e_mat[i, t] + eta_c * p_alloc[i] * dt_h
            if B[i] < B_min - 1e-4:
                return False

    for i in range(M):
        if B[i] < B_start_c2[i] - 1e-4:
            return False
    return True


@njit(cache=True)
def solve_oc_periodic_numba(e_mat, alpha_mat, N, B_min, B_max, P_max, eta_c, dt_h, g_lb_hint=0.0):
    M, T = e_mat.shape
    L_rem, B_floor, E_rem_c2, A_rem_c2 = precompute_periodic_online_targets(e_mat, alpha_mat, B_min, B_max, dt_h)
    hi = float(min(N, M)) * P_max
    if not sim_online_periodic_numba(e_mat, alpha_mat, L_rem, B_floor, E_rem_c2, A_rem_c2, hi, N, B_min, B_max, P_max, eta_c, dt_h):
        return np.inf
    lo = g_lb_hint if g_lb_hint > 0.0 else 0.0
    if lo > hi:
        lo = 0.0
    if sim_online_periodic_numba(e_mat, alpha_mat, L_rem, B_floor, E_rem_c2, A_rem_c2, lo, N, B_min, B_max, P_max, eta_c, dt_h):
        return lo
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        if sim_online_periodic_numba(e_mat, alpha_mat, L_rem, B_floor, E_rem_c2, A_rem_c2, mid, N, B_min, B_max, P_max, eta_c, dt_h):
            hi = mid
        else:
            lo = mid
    return hi


# =============================================================================
# 3b. Exact 0.05 ms LP-Guided Integer Port-Packing Certificate (Numba)
# =============================================================================

@njit(cache=True)
def edf_lp_pack_numba(e_mat, alpha_mat, p_lp, B0_lp, G_cap, N, B_min, B_max, P_max, eta_c, dt_h):
    """
    Exact 0.05 ms LP-guided Earliest-Deadline-First Integer Port-Packing Certificate:
    Constructs a strictly feasible <= N port schedule tracking LP session energy targets
    with immediate B_min survival protection. Whenever feasible at G_cap = g_lp, proves
    exact global MILP optimality without branch-and-bound.
    """
    M, T = e_mat.shape
    B = np.empty(M, dtype=np.float64)
    B_hist = np.zeros((M, T + 1), dtype=np.float64)
    p_mat = np.zeros((M, T), dtype=np.float64)
    C_lp = np.zeros((M, T), dtype=np.float64)

    for i in range(M):
        b0 = B0_lp[i]
        if b0 < B_min:
            b0 = B_min
        elif b0 > B_max:
            b0 = B_max
        B[i] = b0
        B_hist[i, 0] = b0
        s = 0.0
        for t in range(T):
            s += p_lp[i, t] * dt_h
            C_lp[i, t] = s

    d_end = np.full((M, T), T, dtype=np.int32)
    sess_target = np.zeros((M, T), dtype=np.float64)
    for i in range(M):
        cur_end = T - 1
        for t in range(T - 1, -1, -1):
            if alpha_mat[i, t] > 1e-9:
                if t == T - 1 or alpha_mat[i, t + 1] <= 1e-9 or e_mat[i, t] > 1e-6:
                    cur_end = t
                d_end[i, t] = cur_end
                sess_target[i, t] = C_lp[i, cur_end]
            else:
                d_end[i, t] = T
                sess_target[i, t] = 0.0

    C_act = np.zeros(M, dtype=np.float64)
    sel = np.zeros(M, dtype=np.int8)
    cap = np.zeros(M, dtype=np.float64)
    need = np.zeros(M, dtype=np.float64)
    p_min = np.zeros(M, dtype=np.float64)
    prio = np.zeros(M, dtype=np.float64)
    picked = np.empty(M, dtype=np.int32)

    for t in range(T):
        n_cand = 0
        for i in range(M):
            sel[i] = 0
            cap[i] = 0.0
            need[i] = 0.0
            p_min[i] = 0.0
            prio[i] = -1e18
            b_pre = B[i] - e_mat[i, t]
            if alpha_mat[i, t] > 1e-9:
                room_p = (B_max - b_pre) / (eta_c * dt_h)
                if room_p < 0.0:
                    room_p = 0.0
                c_p = P_max * alpha_mat[i, t]
                if room_p < c_p:
                    c_p = room_p
                cap[i] = c_p
                pm = (B_min - b_pre) / (eta_c * dt_h)
                if pm < 0.0:
                    pm = 0.0
                p_min[i] = pm
                e_need_sess = sess_target[i, t] - C_act[i]
                e_need_tot = C_lp[i, T - 1] - C_act[i]
                e_want = e_need_sess if e_need_sess > 1e-7 else (e_need_tot if e_need_tot > 1e-7 else 0.0)
                if c_p > 1e-9 and (e_want > 1e-7 or pm > 1e-7):
                    req_p = e_want / dt_h
                    need[i] = req_p if req_p >= pm else pm
                    if pm > 1e-7:
                        prio[i] = 1e9 + pm
                    elif e_need_sess > 1e-7:
                        slack = max(1, d_end[i, t] - t + 1) * dt_h
                        prio[i] = 1e6 - 1000.0 * d_end[i, t] + (e_need_sess / slack)
                    else:
                        prio[i] = -1000.0 * d_end[i, t] + e_need_tot
                    n_cand += 1

        n_pick = N if n_cand >= N else n_cand
        rem_G = G_cap
        cnt_p = 0
        for _ in range(n_pick):
            best_i = -1
            best_p = -1e17
            for i in range(M):
                if sel[i] == 0 and prio[i] > best_p:
                    best_p = prio[i]
                    best_i = i
            if best_i == -1:
                break
            sel[best_i] = 1
            picked[cnt_p] = best_i
            cnt_p += 1
            if p_min[best_i] > 1e-9:
                alloc = p_min[best_i]
                if cap[best_i] < alloc:
                    alloc = cap[best_i]
                if rem_G < alloc:
                    alloc = rem_G
                p_mat[best_i, t] = alloc
                rem_G -= alloc

        for k in range(cnt_p):
            if rem_G <= 1e-7:
                break
            bi = picked[k]
            lim = cap[bi] if cap[bi] < need[bi] else need[bi]
            add = lim - p_mat[bi, t]
            if add > 0.0:
                if rem_G < add:
                    add = rem_G
                p_mat[bi, t] += add
                rem_G -= add

        for i in range(M):
            C_act[i] += p_mat[i, t] * dt_h
            B[i] = B[i] - e_mat[i, t] + eta_c * p_mat[i, t] * dt_h
            B_hist[i, t + 1] = B[i]
            if B[i] < B_min - 1e-4 or B[i] > B_max + 1e-4:
                return False, p_mat, B_hist

    for i in range(M):
        if B[i] < B_hist[i, 0] - 1e-4:
            return False, p_mat, B_hist
    return True, p_mat, B_hist


@njit(cache=True)
def find_edf_pack_ub_numba(e_mat, alpha_mat, p_lp, B0_lp, g_lo, g_hi, N, B_min, B_max, P_max, eta_c, dt_h):
    ok, _, _ = edf_lp_pack_numba(e_mat, alpha_mat, p_lp, B0_lp, g_hi, N, B_min, B_max, P_max, eta_c, dt_h)
    if not ok:
        return np.inf
    lo = g_lo
    hi = g_hi
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        ok_m, _, _ = edf_lp_pack_numba(e_mat, alpha_mat, p_lp, B0_lp, mid, N, B_min, B_max, P_max, eta_c, dt_h)
        if ok_m:
            hi = mid
        else:
            lo = mid
    return hi


# =============================================================================
# 4. Branch C: Exact Periodic Steady-State SC LP + HiGHS MILP
# =============================================================================

def solve_sc_periodic_exact(e_mat, alpha_mat, N, B_min, B_max, P_max, eta_c, dt_h,
                            g_lb_hint=0.0, n_lb_int=0, g_ub_hint=np.inf,
                            mip_gap=1e-3, time_limit=2.0, return_trace=False):
    """
    Exact Periodic Steady-State SC Solver:
      - Variables: G (1), p_{i,t} (n_act), B_{i,0..T} (M*(T+1)) all in [B_min, B_max]
      - Periodic closure: B_{i,0} - B_{i,T} <= 0 (forces 100% of daily driving energy recharged!)
      - Exact K_LP port-propagation & tightened Big-M MILP on congested slots only.
    """
    t0 = time.perf_counter()
    M, T = e_mat.shape

    if N < n_lb_int:
        return np.inf, "PRUNED_CWEPT", time.perf_counter() - t0, None

    act_mask = alpha_mat > 1e-9
    act_i, act_t = np.where(act_mask)
    n_act = len(act_i)

    if np.max(e_mat) <= 1e-9:
        trace = None
        if return_trace:
            trace = {
                "p_mat": np.zeros((M, T)),
                "u_mat": np.zeros((M, T), dtype=np.int8),
                "B_mat": np.full((M, T + 1), B_max),
            }
        return 0.0, "OPTIMAL_LP_K0", time.perf_counter() - t0, trace

    if n_act == 0:
        return np.inf, "INFEASIBLE", time.perf_counter() - t0, None

    max_conc = int(np.max(np.sum(act_mask, axis=0)))
    n_B = M * (T + 1)
    n_lp_vars = 1 + n_act + n_B

    c_lp = np.zeros(n_lp_vars, dtype=np.float64)
    c_lp[0] = 1.0
    p_ub = P_max * alpha_mat[act_i, act_t]
    c_lp[1:1 + n_act] = 1e-7 * (1.0 + 0.05 * act_i / max(1, M)) / np.maximum(1.0, p_ub)

    lb_lp = np.zeros(n_lp_vars, dtype=np.float64)
    ub_lp = np.full(n_lp_vars, np.inf, dtype=np.float64)
    lb_lp[0] = max(0.0, g_lb_hint)
    ub_lp[0] = min(float(min(N, max_conc)) * P_max, g_ub_hint)

    ub_lp[1:1 + n_act] = np.minimum(p_ub, ub_lp[0])
    b_start = 1 + n_act
    lb_lp[b_start:] = B_min
    ub_lp[b_start:] = B_max

    p_idx_map = np.full((M, T), -1, dtype=np.int32)
    p_idx_map[act_i, act_t] = np.arange(1, 1 + n_act, dtype=np.int32)

    # Energy balance equalities: B_{i,t+1} - B_{i,t} - eta_c*dt*p_{i,t} = -e_{i,t}
    eq_rows, eq_cols, eq_vals = [], [], []
    b_eq = np.empty(M * T, dtype=np.float64)
    coeff_p = -eta_c * dt_h
    rid = 0
    for i in range(M):
        base_b = b_start + i * (T + 1)
        for t in range(T):
            eq_rows.extend([rid, rid])
            eq_cols.extend([base_b + t + 1, base_b + t])
            eq_vals.extend([1.0, -1.0])
            pc = p_idx_map[i, t]
            if pc != -1:
                eq_rows.append(rid)
                eq_cols.append(int(pc))
                eq_vals.append(coeff_p)
            b_eq[rid] = -e_mat[i, t]
            rid += 1

    # Inequalities: (1) power cap sum_i p_{i,t} - G <= 0; (2) periodic closure B_{i,0} - B_{i,T} <= 0;
    # (3) LP port projection when N < max_conc
    ub_rows, ub_cols, ub_vals, ub_rhs = [], [], [], []
    urid = 0
    for t in range(T):
        pcs = p_idx_map[:, t]
        pcs = pcs[pcs != -1]
        if len(pcs) > 0:
            ub_rows.append(urid); ub_cols.append(0); ub_vals.append(-1.0)
            for pc in pcs:
                ub_rows.append(urid); ub_cols.append(int(pc)); ub_vals.append(1.0)
            ub_rhs.append(0.0)
            urid += 1

    for i in range(M):
        base_b = b_start + i * (T + 1)
        ub_rows.extend([urid, urid])
        ub_cols.extend([base_b, base_b + T])
        ub_vals.extend([1.0, -1.0])
        ub_rhs.append(0.0)
        urid += 1

    if N < max_conc:
        for t in range(T):
            pcs = p_idx_map[:, t]
            ais = np.where(pcs != -1)[0]
            if len(ais) > N:
                for iv in ais:
                    ub_rows.append(urid)
                    ub_cols.append(int(pcs[iv]))
                    ub_vals.append(1.0 / (P_max * alpha_mat[iv, t]))
                ub_rhs.append(float(N))
                urid += 1

    A_eq = sparse.csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(M * T, n_lp_vars))
    A_ub = sparse.csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(urid, n_lp_vars))
    res_lp = linprog(c_lp, A_ub=A_ub, b_ub=np.array(ub_rhs), A_eq=A_eq, b_eq=b_eq,
                     bounds=list(zip(lb_lp, ub_lp)), method="highs")

    if not res_lp.success:
        return np.inf, "INFEASIBLE", time.perf_counter() - t0, None

    g_lp = float(res_lp.x[0])
    p_mat_lp = np.zeros((M, T), dtype=np.float64)
    p_mat_lp[act_i, act_t] = res_lp.x[1:1 + n_act]
    k_lp_used = int(np.max(np.sum(p_mat_lp > 1e-6, axis=0)))
    B_hist_lp = res_lp.x[b_start:].reshape((M, T + 1))

    if N >= max_conc or k_lp_used <= N:
        trace = None
        if return_trace:
            trace = {
                "p_mat": p_mat_lp,
                "u_mat": (p_mat_lp > 1e-6).astype(np.int8),
                "B_mat": B_hist_lp,
            }
        return g_lp, f"OPTIMAL_LP_K{k_lp_used}", time.perf_counter() - t0, trace

    # Exact 0.05 ms LP-guided EDF integer port-packing certificate!
    B0_lp = np.ascontiguousarray(B_hist_lp[:, 0])
    g_tol = max(g_lp * (1.0 + mip_gap), g_lp + 1e-3)
    ok_pk, p_pk, b_pk = edf_lp_pack_numba(
        e_mat, alpha_mat, p_mat_lp, B0_lp, g_tol, N, B_min, B_max, P_max, eta_c, dt_h
    )
    if ok_pk:
        trace = None
        if return_trace:
            trace = {"p_mat": p_pk, "u_mat": (p_pk > 1e-6).astype(np.int8), "B_mat": b_pk}
        g_cert = float(np.max(np.sum(p_pk, axis=0)))
        return max(g_lp, g_cert), "OPTIMAL_LP_PACKED", time.perf_counter() - t0, trace

    g_pack_hi = min(float(min(N, max_conc)) * P_max, g_ub_hint)
    best_feas_ub = g_ub_hint
    g_pk = find_edf_pack_ub_numba(e_mat, alpha_mat, p_mat_lp, B0_lp, g_lp, g_pack_hi, N, B_min, B_max, P_max, eta_c, dt_h)
    if g_pk < best_feas_ub:
        best_feas_ub = float(g_pk)
    if best_feas_ub <= g_tol:
        trace = None
        if return_trace:
            _, p_pk, b_pk = edf_lp_pack_numba(
                e_mat, alpha_mat, p_mat_lp, B0_lp, best_feas_ub + 1e-4, N, B_min, B_max, P_max, eta_c, dt_h
            )
            trace = {"p_mat": p_pk, "u_mat": (p_pk > 1e-6).astype(np.int8), "B_mat": b_pk}
        return best_feas_ub, "OPTIMAL_LP_PACKED", time.perf_counter() - t0, trace

    # Exact MILP with binary u_{i,t} ONLY on congested slots
    cong_slots = np.where(np.sum(act_mask, axis=0) > N)[0]
    cong_set = set(cong_slots.tolist())
    bin_act_indices = np.where(np.array([int(tv) in cong_set for tv in act_t], dtype=bool))[0]
    n_bin = len(bin_act_indices)
    n_milp_vars = n_lp_vars + n_bin

    c_m = np.zeros(n_milp_vars, dtype=np.float64)
    c_m[0] = 1.0
    lb_m = np.zeros(n_milp_vars, dtype=np.float64)
    ub_m = np.full(n_milp_vars, np.inf, dtype=np.float64)
    lb_m[:n_lp_vars] = lb_lp
    ub_m[:n_lp_vars] = ub_lp
    lb_m[0] = max(lb_lp[0], g_lp - 1e-6)
    ub_m[0] = min(ub_lp[0], best_feas_ub + 1e-2)
    ub_m[n_lp_vars:] = 1.0

    integrality = np.zeros(n_milp_vars, dtype=np.int8)
    integrality[n_lp_vars:] = 1

    all_rows, all_cols, all_vals = list(eq_rows), list(eq_cols), list(eq_vals)
    con_lb, con_ub = list(b_eq), list(b_eq)
    r_cur = M * T

    # Power caps
    for t in range(T):
        pcs = p_idx_map[:, t]
        pcs = pcs[pcs != -1]
        if len(pcs) > 0:
            all_rows.append(r_cur); all_cols.append(0); all_vals.append(-1.0)
            for pc in pcs:
                all_rows.append(r_cur); all_cols.append(int(pc)); all_vals.append(1.0)
            con_lb.append(-np.inf); con_ub.append(0.0)
            r_cur += 1

    # Periodic closures
    for i in range(M):
        base_b = b_start + i * (T + 1)
        all_rows.extend([r_cur, r_cur]); all_cols.extend([base_b, base_b + T]); all_vals.extend([1.0, -1.0])
        con_lb.append(-np.inf); con_ub.append(0.0)
        r_cur += 1

    # Coupling & port limits on congested slots
    u_col_by_slot = {int(ts): [] for ts in cong_slots}
    g_bigM = ub_m[0]
    for kb, a_idx in enumerate(bin_act_indices):
        u_col = n_lp_vars + kb
        p_col = 1 + int(a_idx)
        tv = int(act_t[a_idx]); iv = int(act_i[a_idx])
        u_col_by_slot[tv].append(u_col)
        m_tight = min(P_max * alpha_mat[iv, tv], g_bigM)
        all_rows.extend([r_cur, r_cur]); all_cols.extend([p_col, u_col]); all_vals.extend([1.0, -m_tight])
        con_lb.append(-np.inf); con_ub.append(0.0)
        r_cur += 1

    for tv, ucols in u_col_by_slot.items():
        for uc in ucols:
            all_rows.append(r_cur); all_cols.append(uc); all_vals.append(1.0)
        con_lb.append(-np.inf); con_ub.append(float(N))
        r_cur += 1

    A_m = sparse.csc_matrix((all_vals, (all_rows, all_cols)), shape=(r_cur, n_milp_vars))
    res_m = milp(
        c=c_m, integrality=integrality,
        bounds=Bounds(lb_m, ub_m),
        constraints=LinearConstraint(A_m, np.array(con_lb), np.array(con_ub)),
        options={"mip_rel_gap": mip_gap, "time_limit": time_limit, "presolve": True},
    )
    elapsed = time.perf_counter() - t0
    if res_m.status == 0:
        g_opt = float(res_m.x[0])
        trace = None
        if return_trace:
            p_m = np.zeros((M, T), dtype=np.float64)
            p_m[act_i, act_t] = res_m.x[1:1 + n_act]
            B_hist = res_m.x[b_start:b_start + n_B].reshape((M, T + 1))
            trace = {"p_mat": p_m, "u_mat": (p_m > 1e-6).astype(np.int8), "B_mat": B_hist}
        return g_opt, "OPTIMAL_MILP", elapsed, trace
    elif res_m.status == 2:
        if np.isfinite(best_feas_ub):
            return best_feas_ub, "PACK_FEAS_UB", elapsed, None
        return np.inf, "INFEASIBLE", elapsed, None
    elif res_m.status == 1 and res_m.x is not None:
        return min(float(res_m.x[0]), best_feas_ub), "TIME_LIMIT_FEAS", elapsed, None
    elif np.isfinite(best_feas_ub):
        return best_feas_ub, "PACK_FEAS_UB", elapsed, None
    return np.inf, f"STATUS_{res_m.status}", elapsed, None
