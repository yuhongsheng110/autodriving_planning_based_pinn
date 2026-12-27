"""Parse Argoverse 1.1 forecasting CSV scenarios.

CSV columns: TIMESTAMP, TRACK_ID, OBJECT_TYPE, X, Y, CITY_NAME
Each scenario has 50 timestamps at 10 Hz: 2 s observation (20 steps) followed
by a 3 s forecasting horizon (30 steps).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OBS_LEN = 20
FUT_LEN = 30
SEQ_LEN = OBS_LEN + FUT_LEN
DT = 0.1


def load_scenario_csv(path):
    """Return dict(times=(50,), city=str, tracks={track_id: (type, pos(50,2))})."""
    df = pd.read_csv(path)
    times = np.sort(df["TIMESTAMP"].unique())
    t_idx = np.searchsorted(times, df["TIMESTAMP"].to_numpy())
    city = str(df["CITY_NAME"].iloc[0])
    tracks = {}
    for track_id, grp in df.groupby("TRACK_ID", sort=False):
        pos = np.full((SEQ_LEN, 2), np.nan, dtype=np.float64)
        gi = t_idx[grp.index.to_numpy()]
        pos[gi] = grp[["X", "Y"]].to_numpy()
        tracks[str(track_id)] = (str(grp["OBJECT_TYPE"].iloc[0]), pos)
    return dict(times=times, city=city, tracks=tracks)


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _fill_nearest(arr, valid):
    """Replace invalid rows (NaN) by the nearest valid row (in time)."""
    n = arr.shape[0]
    if not valid.any():
        return np.zeros_like(arr)
    vi = np.flatnonzero(valid)
    nearest = vi[np.abs(np.arange(n)[:, None] - vi[None, :]).argmin(axis=1)]
    return arr[nearest]


def scenario_to_sample(scen, map_index, K=16, neighbor_radius=60.0, wheelbase=2.7):
    """Convert a parsed scenario into ego-centric learning tensors.

    Ego = the AV track.  Ego frame at t = end of observation window:
    position of the AV at t=1.9 s, x axis along its velocity direction.

    Returns None when the scenario is unusable (missing AV data, route cannot
    be map-matched, ...).
    """
    av_pos = None
    others = []
    for tid, (otype, pos) in scen["tracks"].items():
        if otype == "AV":
            av_pos = pos
        else:
            others.append((tid, otype, pos))
    if av_pos is None or not np.isfinite(av_pos).all():
        return None

    # ---------------- ego state at t = t[19] ----------------
    p0 = av_pos[OBS_LEN - 1]
    vel19 = (av_pos[OBS_LEN - 1] - av_pos[OBS_LEN - 2]) / DT
    speed19 = float(np.linalg.norm(vel19))
    psi0 = float(np.arctan2(vel19[1], vel19[0]))
    if speed19 < 0.5:  # fall back to a longer baseline if nearly stopped
        dv = av_pos[OBS_LEN - 1] - av_pos[OBS_LEN - 4]
        if np.linalg.norm(dv) > 1e-3:
            psi0 = float(np.arctan2(dv[1], dv[0]))
    c, s = np.cos(psi0), np.sin(psi0)

    def to_ego(p):
        rel = p - p0[None, :]
        out = np.empty_like(rel)
        out[:, 0] = c * rel[:, 0] + s * rel[:, 1]
        out[:, 1] = -s * rel[:, 0] + c * rel[:, 1]
        return out

    av_e = to_ego(av_pos)                       # (50, 2) ego frame
    vel_e = np.gradient(av_e, DT, axis=0)       # (50, 2)
    speed_e = np.linalg.norm(vel_e, axis=1)

    ego_hist = np.concatenate([av_e[:OBS_LEN], vel_e[:OBS_LEN]], axis=1).astype(np.float32)  # (20,4)
    v0 = float(speed_e[OBS_LEN - 1])
    a0 = float((speed_e[OBS_LEN - 1] - speed_e[OBS_LEN - 3]) / (2 * DT))
    psi_dot0 = float(_wrap(np.arctan2(vel_e[OBS_LEN - 1, 1], vel_e[OBS_LEN - 1, 0]) -
                           np.arctan2(vel_e[OBS_LEN - 3, 1], vel_e[OBS_LEN - 3, 0])) / (2 * DT))
    delta0 = float(np.clip(np.arctan(wheelbase * psi_dot0 / max(v0, 0.5)), -0.7, 0.7))
    ego_state = np.array([v0, a0, delta0, psi_dot0], dtype=np.float32)

    gt = av_e[OBS_LEN:].astype(np.float32)      # (30, 2) future in ego frame

    # ---------------- route via map matching ----------------
    fut_global = av_pos[OBS_LEN:]
    route = map_index.extract_route(p0, fut_global)
    if route is None:
        return None
    route_pts_g = route["route_pts"]
    route_pts_e = to_ego(route_pts_g).astype(np.float32)
    route_mask = route["route_mask"].astype(np.uint8)
    route_lane_ids = set(route["lane_seq"])

    # ---------------- neighbours ----------------
    neigh_feats, neigh_state, neigh_cv, neigh_gt, neigh_gt_mask = [], [], [], [], []
    cand = []
    for tid, otype, pos in others:
        if not np.isfinite(pos[OBS_LEN - 1]).all():
            continue
        rel = pos[OBS_LEN - 1] - p0
        dist = float(np.hypot(rel[0], rel[1]))
        if dist > neighbor_radius:
            continue
        cand.append((dist, tid, otype, pos))
    cand.sort(key=lambda x: x[0])
    cand = cand[:K]

    t_fut = (np.arange(FUT_LEN) + 1) * DT        # 0.1 .. 3.0 s
    for _, tid, otype, pos in cand:
        pe = to_ego(pos)                         # (50,2) ego frame (nan for invalid)
        valid = np.isfinite(pe[:, 0])
        # fill invalid with nearest valid position for feature continuity
        pef = _fill_nearest(pe, valid)
        vel = np.gradient(pef, DT, axis=0)
        hist = np.concatenate([pef[:OBS_LEN], vel[:OBS_LEN],
                               valid[:OBS_LEN, None].astype(np.float64)], axis=1)
        neigh_feats.append(hist.astype(np.float32))

        # state at t = t[19]
        x, y = pef[OBS_LEN - 1]
        vx, vy = vel[OBS_LEN - 1]
        spd = float(np.hypot(vx, vy))
        heading = float(np.arctan2(vy, vx)) if spd > 0.5 else 0.0
        neigh_state.append([x, y, vx, vy, heading])
        neigh_cv.append(np.stack([x + vx * t_fut, y + vy * t_fut], axis=1))
        fut = pe[OBS_LEN:].copy()
        fmask = np.isfinite(fut[:, 0])
        fut_f = _fill_nearest(fut, fmask)
        neigh_gt.append(fut_f)
        neigh_gt_mask.append(fmask)

    n_nb = len(cand)
    if n_nb > 0:
        neigh_feats = np.stack(neigh_feats).astype(np.float32)
        neigh_state = np.array(neigh_state, dtype=np.float32)
        neigh_cv = np.stack(neigh_cv).astype(np.float32)
        neigh_gt = np.stack(neigh_gt).astype(np.float32)
        neigh_gt_mask = np.stack(neigh_gt_mask).astype(np.uint8)
    else:
        neigh_feats = np.zeros((0, OBS_LEN, 5), dtype=np.float32)
        neigh_state = np.zeros((0, 5), dtype=np.float32)
        neigh_cv = np.zeros((0, FUT_LEN, 2), dtype=np.float32)
        neigh_gt = np.zeros((0, FUT_LEN, 2), dtype=np.float32)
        neigh_gt_mask = np.zeros((0, FUT_LEN), dtype=np.uint8)

    # ---------------- BEV features ----------------
    from map_utils import build_bev_features
    boxes_now = neigh_state[:, [0, 1, 4]] if n_nb else np.zeros((0, 3))
    cv_times = np.array([1.0, 1.5, 2.0, 2.5, 3.0])
    if n_nb:
        boxes_cv = np.concatenate([
            np.stack([neigh_state[:, 0] + neigh_state[:, 2] * tt,
                      neigh_state[:, 1] + neigh_state[:, 3] * tt,
                      neigh_state[:, 4]], axis=1) for tt in cv_times], axis=0)
    else:
        boxes_cv = np.zeros((0, 3))
    bev = build_bev_features(map_index, p0, psi0, route_pts_e,
                             route_lane_ids, boxes_now, boxes_cv)

    sample = dict(
        bev=bev,
        ego_hist=ego_hist,
        ego_state=ego_state,
        gt=gt,
        route=route_pts_e,
        route_mask=route_mask,
        neigh=neigh_feats,
        neigh_state=neigh_state,
        neigh_cv=neigh_cv,
        neigh_gt=neigh_gt,
        neigh_gt_mask=neigh_gt_mask,
        n_neigh=np.array(n_nb, dtype=np.int32),
        match_frac=np.array(route["match_frac"], dtype=np.float32),
        route_len=np.array(route["route_len"], dtype=np.float32),
        city=scen["city"],
    )
    return sample
