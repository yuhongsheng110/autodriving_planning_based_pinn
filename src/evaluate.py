"""Evaluation metrics for PI-NMP: imitation accuracy, safety, comfort, physics."""
from __future__ import annotations

import torch

from dataset import query_times, to_device
from model import HORIZON
from physics import (A_LAT_MAX, A_MAX, A_MIN, CAR_HALF_LEN, CAR_RADIUS,
                     DELTA_MAX, JERK_MAX, V_MAX, V_MIN, capsule_centers,
                     drivable_sdf_from_bev, kinematics_terms, sample_grid_channel,
                     time_derivatives)


def displacement_metrics(pred_xy, gt_xy):
    """pred_xy / gt_xy: (B, K, 2). Returns ade (B,), fde (B,), miss (B,)."""
    err = torch.linalg.norm(pred_xy - gt_xy, dim=-1)      # (B, K)
    ade = err.mean(dim=1)
    fde = err[:, -1]
    return ade, fde, (fde > 2.0).float()


def offroad_metrics(pred_xy, bev, thresh=-0.05):
    sdf_grid = drivable_sdf_from_bev(bev)
    sdf = sample_grid_channel(sdf_grid, pred_xy, pad_value=-4.0)   # (B, K)
    min_sdf = sdf.min(dim=1).values
    return min_sdf, (min_sdf < thresh).float()


def _neighbor_gt_heading(batch):
    """Heading of neighbours along their ground-truth future, (B, A, K)."""
    ngt = batch["neigh_gt"]                        # (B, A, K, 2)
    cur = batch["neigh_state"][..., :2]            # (B, A, 2)
    d = torch.zeros_like(ngt)
    d[:, :, 1:] = ngt[:, :, 1:] - ngt[:, :, :-1]
    d[:, :, 0] = ngt[:, :, 0] - cur
    hd = torch.atan2(d[..., 1], d[..., 0])
    small = d.pow(2).sum(-1) < 1e-4
    obs_hd = batch["neigh_state"][..., 4:5].expand_as(hd)
    return torch.where(small, obs_hd, hd)


def collision_metrics(pred_traj, batch, margin=0.0):
    """Min capsule distance to ground-truth neighbour futures.

    Returns d_min (B,), coll (B,), near (B,) flags. A collision is declared
    when the 2-circle capsule distance falls below 2 * CAR_RADIUS + margin at
    any valid time step.
    """
    xy, psi = pred_traj[..., :2], pred_traj[..., 2]
    B, K = xy.shape[:2]
    ego_c = capsule_centers(xy, psi)                              # (B, K, 2, 2)
    nb_xy = batch["neigh_gt"]                                     # (B, A, K, 2)
    nb_hd = _neighbor_gt_heading(batch)
    nb_c = capsule_centers(nb_xy, nb_hd)                          # (B, A, K, 2, 2)
    diff = ego_c[:, None, :, :, None, :] - nb_c[:, :, :, None, :, :]
    dist = torch.linalg.norm(diff, dim=-1)                        # (B,A,K,2,2)
    d_min = dist.amin(dim=(-1, -2))                               # (B, A, K)
    valid = batch["neigh_mask"][:, :, None] & (batch["neigh_gt_mask"] > 0.5)
    d_min = torch.where(valid, d_min, torch.full_like(d_min, 1e3))
    d_mean = d_min.amin(dim=1)                                    # (B, K)
    d_sc = d_mean.min(dim=1).values                               # (B,)
    coll = (d_sc < 2.0 * CAR_RADIUS + margin).float()
    return d_sc, coll


def derivative_metrics(traj, derivs):
    dx, dy, dpsi, dv, da = derivs
    psi, v, a, delta = traj[..., 2], traj[..., 3], traj[..., 4], traj[..., 5]
    delta_c = delta.clamp(-1.2, 1.2)
    r_x = dx - v * torch.cos(psi)
    r_y = dy - v * torch.sin(psi)
    r_psi = dpsi - v * torch.tan(delta_c) / 2.7
    r_v = dv - a
    kin = torch.sqrt(r_x.pow(2) + r_y.pow(2) + r_psi.pow(2) + r_v.pow(2))
    a_lat = v.pow(2) * torch.tan(delta_c) / 2.7
    return dict(
        kin_rms_step=kin.mean(dim=1),                 # (B,)
        jerk_mean=da.abs().mean(dim=1),
        jerk_viol=(da.abs() > JERK_MAX).float().mean(dim=1),
        alat_abs=a_lat.abs(),
        alat_viol=(a_lat.abs() > A_LAT_MAX).float().mean(dim=1),
        acc_viol=((a > A_MAX) | (a < A_MIN)).float().mean(dim=1),
        vel_viol=((v > V_MAX) | (v < V_MIN)).float().mean(dim=1),
        delta_viol=(delta.abs() > DELTA_MAX).float().mean(dim=1),
    )


@torch.no_grad()
def _encode_predict(model, batch, tq, device):
    B = batch["bev"].shape[0]
    ctx = model.encode(batch)
    traj = model.field(ctx, tq[None].expand(B, -1).to(device), batch["ego_state"])
    return traj


def evaluate_model(model, data, indices, device, batch_size=64,
                   with_derivs=True, return_arrays=False):
    """Evaluate PI-NMP over ``indices``. Returns summary dict (+ arrays)."""
    model.eval()
    tq = query_times().to(device)
    keys = ["ade", "fde", "miss", "min_sdf", "offroad", "d_coll", "coll",
            "coll_near", "kin_rms_step", "jerk_mean", "jerk_viol",
            "alat_viol", "alat_p95", "acc_viol", "vel_viol", "delta_viol"]
    acc = {k: [] for k in keys}
    for start in range(0, len(indices), batch_size):
        idx = indices[start:start + batch_size]
        batch = to_device(data.get_batch(idx), device)
        B = len(idx)
        with torch.no_grad():
            traj = _encode_predict(model, batch, tq, device)
        ade, fde, miss = displacement_metrics(traj[..., :2], batch["gt"])
        min_sdf, offroad = offroad_metrics(traj[..., :2], batch["bev"])
        d_sc, coll = collision_metrics(traj, batch)
        _, coll_near = collision_metrics(traj, batch, margin=0.3)
        acc["ade"].append(ade.cpu()); acc["fde"].append(fde.cpu())
        acc["miss"].append(miss.cpu()); acc["min_sdf"].append(min_sdf.cpu())
        acc["offroad"].append(offroad.cpu()); acc["d_coll"].append(d_sc.cpu())
        acc["coll"].append(coll.cpu()); acc["coll_near"].append(coll_near.cpu())
        if with_derivs:
            t = torch.arange(1, traj.shape[1] + 1, dtype=torch.float32,
                             device=device) * 0.1
            t = t[None].expand(B, -1).clone().requires_grad_(True)
            with torch.enable_grad():
                ctx = model.encode(batch).detach()
                traj_g = model.field(ctx, t, batch["ego_state"])
                derivs = time_derivatives(traj_g, t, create_graph=False)
            dm = derivative_metrics(traj_g.detach(), [d.detach() for d in derivs])
            acc["kin_rms_step"].append(dm["kin_rms_step"].cpu())
            acc["jerk_mean"].append(dm["jerk_mean"].cpu())
            acc["jerk_viol"].append(dm["jerk_viol"].cpu())
            acc["alat_viol"].append(dm["alat_viol"].cpu())
            acc["alat_p95"].append(torch.quantile(dm["alat_abs"].flatten(), 0.95).cpu().reshape(1))
            acc["acc_viol"].append(dm["acc_viol"].cpu())
            acc["vel_viol"].append(dm["vel_viol"].cpu())
            acc["delta_viol"].append(dm["delta_viol"].cpu())

    arrs = {k: torch.cat(v).numpy() for k, v in acc.items() if len(v)}
    summary = dict(
        ade=float(arrs["ade"].mean()), fde=float(arrs["fde"].mean()),
        miss_rate=float(arrs["miss"].mean()),
        collision_rate=float(arrs["coll"].mean()),
        near_collision_rate=float(arrs["coll_near"].mean()),
        offroad_rate=float(arrs["offroad"].mean()),
        mean_min_sdf=float(arrs["min_sdf"].mean()),
    )
    if with_derivs:
        summary.update(
            kin_rms=float(arrs["kin_rms_step"].mean()),
            jerk_mean=float(arrs["jerk_mean"].mean()),
            jerk_viol_rate=float(arrs["jerk_viol"].mean()),
            alat_viol_rate=float(arrs["alat_viol"].mean()),
            alat_p95=float(arrs["alat_p95"].mean()),
            acc_viol_rate=float(arrs["acc_viol"].mean()),
            vel_viol_rate=float(arrs["vel_viol"].mean()),
            delta_viol_rate=float(arrs["delta_viol"].mean()),
        )
    if return_arrays:
        return summary, arrs
    return summary


def evaluate_predictions(pred_traj, data, indices, device, batch_size=64,
                         return_arrays=False):
    """Evaluate arbitrary predicted trajectories (dict of arrays via callback).

    ``pred_traj`` is either a callable fn(batch, tq, device) -> (B, K, 6) or a
    precomputed (len(indices), 30, 6) tensor.
    """
    tq = query_times().to(device)
    keys = ["ade", "fde", "miss", "min_sdf", "offroad", "d_coll", "coll", "coll_near"]
    acc = {k: [] for k in keys}
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            idx = indices[start:start + batch_size]
            batch = to_device(data.get_batch(idx), device)
            if callable(pred_traj):
                traj = pred_traj(batch, tq, device)
            else:
                traj = torch.as_tensor(pred_traj[start:start + batch_size], device=device)
            ade, fde, miss = displacement_metrics(traj[..., :2], batch["gt"])
            min_sdf, offroad = offroad_metrics(traj[..., :2], batch["bev"])
            d_sc, coll = collision_metrics(traj, batch)
            _, coll_near = collision_metrics(traj, batch, margin=0.3)
            acc["ade"].append(ade.cpu()); acc["fde"].append(fde.cpu())
            acc["miss"].append(miss.cpu()); acc["min_sdf"].append(min_sdf.cpu())
            acc["offroad"].append(offroad.cpu()); acc["d_coll"].append(d_sc.cpu())
            acc["coll"].append(coll.cpu()); acc["coll_near"].append(coll_near.cpu())
    arrs = {k: torch.cat(v).numpy() for k, v in acc.items()}
    summary = dict(ade=float(arrs["ade"].mean()), fde=float(arrs["fde"].mean()),
                   miss_rate=float(arrs["miss"].mean()),
                   collision_rate=float(arrs["coll"].mean()),
                   near_collision_rate=float(arrs["coll_near"].mean()),
                   offroad_rate=float(arrs["offroad"].mean()),
                   mean_min_sdf=float(arrs["min_sdf"].mean()))
    if return_arrays:
        return summary, arrs
    return summary
