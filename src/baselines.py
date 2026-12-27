"""Classical / non-learned baselines for the ego motion-planning task.

All baselines operate on the same preprocessed ego-centric samples as PI-NMP
and output trajectories (B, K, 3) = (x, y, psi) at the 30 query times.

  1. CV      : constant velocity (straight line at current speed)
  2. CTRV    : constant turn-rate & velocity (using the observed yaw rate)
  3. Centerline : follow the route centreline at current speed/profile
  4. SRP     : sampling-based kinematic rollout planner (classic optimisation)
"""
from __future__ import annotations

import numpy as np

from physics import (A_LAT_MAX, A_MAX, A_MIN, CAR_HALF_LEN, CAR_RADIUS,
                     COLL_MARGIN, COLL_MARGIN_RATE, DELTA_MAX, JERK_MAX,
                     V_MAX, V_MIN, WHEELBASE)
from map_utils import (BEV_X_MAX, BEV_X_MIN, BEV_Y_MAX, BEV_Y_MIN,
                       LANE_HALF_WIDTH)

DT = 0.1
T_FUT = np.arange(1, 31) * DT


# --------------------------------------------------------------------------- #
def cv_traj(ego_state):
    """Constant velocity.  ego_state (B,4): v0, a0, delta0, psi_dot0."""
    B = ego_state.shape[0]
    v0 = ego_state[:, 0]
    out = np.zeros((B, len(T_FUT), 3), dtype=np.float32)
    out[:, :, 0] = v0[:, None] * T_FUT[None, :]
    return out


def ctrv_traj(ego_state):
    """Constant turn-rate and velocity using observed yaw rate."""
    B = ego_state.shape[0]
    v0 = ego_state[:, 0].astype(np.float64)
    w = np.clip(ego_state[:, 3].astype(np.float64), -0.6, 0.6)
    out = np.zeros((B, len(T_FUT), 3), dtype=np.float32)
    tt = T_FUT[None, :]
    small = np.abs(w) < 1e-4
    w_safe = np.where(small, 1.0, w)[:, None]
    x = np.where(small[:, None], v0[:, None] * tt, v0[:, None] / w_safe * np.sin(w_safe * tt))
    y = np.where(small[:, None], 0.0, v0[:, None] / w_safe * (1 - np.cos(w_safe * tt)))
    out[:, :, 0] = x
    out[:, :, 1] = y
    out[:, :, 2] = w[:, None] * tt
    return out


def centerline_traj(route, route_mask, ego_state):
    """Follow the route centreline at (nearly) constant speed with accel a0."""
    B = route.shape[0]
    out = np.zeros((B, len(T_FUT), 3), dtype=np.float32)
    for i in range(B):
        r = route[i].astype(np.float64)
        m = route_mask[i] > 0.5
        pts = r[m]
        if len(pts) < 2:
            pts = np.vstack([r[0], r[0] + np.array([1.0, 0.0])])
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = cum[-1]
        tan = np.gradient(pts, axis=0)
        tan /= (np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9)
        v0 = float(ego_state[i, 0])
        v_tt = np.full(len(T_FUT), np.clip(v0, 0.0, V_MAX))
        s = np.cumsum(v_tt * DT)
        s_c = np.minimum(s, total)
        x = np.interp(s_c, cum, pts[:, 0])
        y = np.interp(s_c, cum, pts[:, 1])
        # straight extrapolation beyond the end of the route
        extra = np.maximum(s - total, 0.0)
        x = x + extra * tan[-1, 0]
        y = y + extra * tan[-1, 1]
        psi = np.interp(s_c, cum, tan[:, 0])  # placeholder overwritten below
        hx = np.interp(s_c, cum, tan[:, 0])
        hy = np.interp(s_c, cum, tan[:, 1])
        psi = np.arctan2(hy, hx)
        out[i, :, 0] = x; out[i, :, 1] = y; out[i, :, 2] = psi
    return out


# --------------------------------------------------------------------------- #
def _bilinear_sample(grid, xy):
    """Bilinear sample of 2-D grid (H, W) at ego-frame points xy (..., 2)."""
    H, W = grid.shape
    u = (xy[..., 0] - BEV_X_MIN) / (BEV_X_MAX - BEV_X_MIN) * W - 0.5
    v = (xy[..., 1] - BEV_Y_MIN) / (BEV_Y_MAX - BEV_Y_MIN) * H - 0.5
    inside = (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    u = np.clip(u, 0, W - 1); v = np.clip(v, 0, H - 1)
    x0 = np.floor(u).astype(np.int64); y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, W - 1); y1 = np.minimum(y0 + 1, H - 1)
    fx = u - x0; fy = v - y0
    val = ((1 - fx) * (1 - fy) * grid[y0, x0] + fx * (1 - fy) * grid[y0, x1] +
           (1 - fx) * fy * grid[y1, x0] + fx * fy * grid[y1, x1])
    return np.where(inside, val, -4.0)


def _rollout_candidates(v0):
    """Integrate a grid of kinematic-bicycle rollouts (C, K, 4: x,y,psi,v)."""
    a_grid = np.array([-3.0, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0])
    k_grid = np.linspace(-0.10, 0.10, 9)          # curvature 1/m
    a2_grid = np.array([1.0, 0.5, 0.0])           # stage-2 accel multiplier
    k2_frac = np.array([1.0, 0.5, 0.0])           # stage-2 curvature fraction
    cands = []
    for a1 in a_grid:
        for k1 in k_grid:
            for af in a2_grid:
                for kf in k2_frac:
                    cands.append((a1, k1, a1 * af, k1 * kf))
    cands = np.asarray(cands, dtype=np.float64)   # (C, 4)
    C = len(cands)
    K = len(T_FUT)
    x = np.zeros((C, K)); y = np.zeros((C, K)); psi = np.zeros((C, K)); v = np.zeros((C, K))
    px = np.zeros(C); py = np.zeros(C); ppsi = np.zeros(C); pv = np.full(C, float(v0))
    for k in range(K):
        a = np.where(k < K // 2, cands[:, 0], cands[:, 2])
        kap = np.where(k < K // 2, cands[:, 1], cands[:, 3])
        px = px + pv * np.cos(ppsi) * DT
        py = py + pv * np.sin(ppsi) * DT
        ppsi = ppsi + pv * kap * DT
        pv = np.clip(pv + a * DT, 0.0, V_MAX)
        x[:, k] = px; y[:, k] = py; psi[:, k] = ppsi; v[:, k] = pv
    acc = np.where(np.arange(K) < K // 2, cands[:, 0:1], cands[:, 2:3])
    kap_t = np.where(np.arange(K) < K // 2, cands[:, 1:2], cands[:, 3:4])
    return x, y, psi, v, acc, kap_t


def srp_traj_batch(batch, w_dev=0.05, w_off=2.0, w_coll=5.0, w_prog=0.06,
                   w_acc=0.02, w_ref=0.3):
    """Sampling-based kinematic rollout planner over a batch.

    batch: dict of numpy arrays for B scenarios (bev, route, route_mask,
    ego_state, neigh_cv, neigh_state, neigh_mask).
    """
    B = batch["bev"].shape[0]
    out = np.zeros((B, len(T_FUT), 3), dtype=np.float32)
    for i in range(B):
        bev = batch["bev"][i].astype(np.float32)  # float in [0, 1]
        sdf_grid = (bev[5] - 0.5) * 8.0
        v0 = float(batch["ego_state"][i, 0])
        x, y, psi, v, acc, kap = _rollout_candidates(v0)
        C, K = x.shape
        xy = np.stack([x, y], axis=-1)
        sdf = _bilinear_sample(sdf_grid, xy)                    # (C, K)
        dev = LANE_HALF_WIDTH - sdf
        cost = w_dev * (dev ** 2).mean(axis=1)
        cost += w_off * (np.maximum(-sdf, 0.0) ** 2).mean(axis=1)
        cost += w_acc * (acc ** 2).mean(axis=1)
        cost += w_ref * ((v - v0) ** 2).mean(axis=1)            # prefer current speed
        alat = v ** 2 * kap
        cost += 0.5 * (np.maximum(np.abs(alat) - A_LAT_MAX, 0.0) ** 2).mean(axis=1)
        cost += 0.5 * (np.maximum(np.abs(acc) - A_MAX, 0.0) ** 2).mean(axis=1)
        cost += 0.05 * (np.maximum(v - V_MAX, 0.0) ** 2).mean(axis=1)
        progress = np.hypot(x, y)
        cost -= w_prog * progress.mean(axis=1)
        # collision with CV-predicted neighbours
        A = int(batch["neigh_mask"][i].sum())
        if A > 0:
            nb_cv = batch["neigh_cv"][i, :A].astype(np.float64)       # (A,K,2)
            nb_hd = batch["neigh_state"][i, :A, 4].astype(np.float64)
            # ego capsule centres (C,K,2,2)
            ecx = np.stack([x + CAR_HALF_LEN * np.cos(psi),
                            x - CAR_HALF_LEN * np.cos(psi)], axis=-1)  # (C,K,2)
            ecy = np.stack([y + CAR_HALF_LEN * np.sin(psi),
                            y - CAR_HALF_LEN * np.sin(psi)], axis=-1)
            ncx = np.stack([nb_cv[..., 0] + CAR_HALF_LEN * np.cos(nb_hd)[:, None],
                            nb_cv[..., 0] - CAR_HALF_LEN * np.cos(nb_hd)[:, None]], axis=-1)
            ncy = np.stack([nb_cv[..., 1] + CAR_HALF_LEN * np.sin(nb_hd)[:, None],
                            nb_cv[..., 1] - CAR_HALF_LEN * np.sin(nb_hd)[:, None]], axis=-1)
            # distances (C, A, K, 2, 2)
            dx = ecx[:, None, :, :, None] - ncx[None, :, :, None, :]
            dy = ecy[:, None, :, :, None] - ncy[None, :, :, None, :]
            dmin = np.sqrt(dx ** 2 + dy ** 2).min(axis=(-1, -2))       # (C, A, K)
            margin = 2.0 * CAR_RADIUS + COLL_MARGIN + COLL_MARGIN_RATE * T_FUT[None, None, :]
            pen = np.maximum(margin - dmin, 0.0) ** 2                  # (C, A, K)
            cost += w_coll * pen.mean(axis=(1, 2))
        best = int(np.argmin(cost))
        out[i, :, 0] = x[best]; out[i, :, 1] = y[best]; out[i, :, 2] = psi[best]
    return out
