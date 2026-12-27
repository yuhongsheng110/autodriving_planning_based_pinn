"""Physics-informed residual losses and constraint penalties for PI-NMP.

All terms are differentiable and evaluated at the same query times as the
imitation loss.  Constraints:
  * kinematic bicycle model (non-holonomic, no lateral slip)
  * comfort / actuation limits (jerk, acceleration, steering, lateral accel)
  * speed limits
  * drivable-corridor constraint via signed-distance field (SDF) sampling
  * collision avoidance against constant-velocity predictions of neighbours
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from map_utils import BEV_X_MAX, BEV_X_MIN, BEV_Y_MAX, BEV_Y_MIN

# ---------------- vehicle / constraint constants ----------------
WHEELBASE = 2.7
V_MAX = 16.0
V_MIN = -0.5
A_MAX = 3.5
A_MIN = -5.0
DELTA_MAX = 0.6
JERK_MAX = 5.0
A_LAT_MAX = 2.5
SDF_MIN = 0.0
CAR_HALF_LEN = 1.3
CAR_RADIUS = 1.0
COLL_MARGIN = 0.3
COLL_MARGIN_RATE = 0.15


def hinge_sq(z):
    return torch.relu(z).pow(2)


def time_derivatives(traj, t, create_graph=True):
    """Per-sample time derivatives of (x, y, psi, v, a) via autograd.

    ``t`` has shape (B, K) and is a leaf requiring grad: element [b, k] only
    affects output element [b, k], so the returned gradients are the exact
    element-wise derivatives d traj[b,k] / d t[b,k].
    """
    outs = [traj[..., 0], traj[..., 1], traj[..., 2], traj[..., 3], traj[..., 4]]
    grads = [torch.autograd.grad(o, t, grad_outputs=torch.ones_like(o),
                                 create_graph=create_graph, retain_graph=True)[0]
             for o in outs]
    return tuple(grads)  # dx, dy, dpsi, dv, da


def kinematics_terms(traj, derivs):
    dx, dy, dpsi, dv, da = derivs
    x, y, psi, v, a, delta = [traj[..., i] for i in range(6)]
    delta_c = delta.clamp(-1.2, 1.2)
    r_x = dx - v * torch.cos(psi)
    r_y = dy - v * torch.sin(psi)
    r_psi = dpsi - v * torch.tan(delta_c) / WHEELBASE
    r_v = dv - a
    return dict(
        kin_xy=(r_x.pow(2) + r_y.pow(2)).mean(),
        kin_psi=(r_psi.pow(2)).mean(),
        kin_v=(r_v.pow(2)).mean(),
    )


def comfort_terms(traj, derivs):
    _, _, _, _, da = derivs
    x, y, psi, v, a, delta = [traj[..., i] for i in range(6)]
    delta_c = delta.clamp(-1.2, 1.2)
    a_lat = v.pow(2) * torch.tan(delta_c) / WHEELBASE
    return dict(
        jerk_smooth=da.pow(2).mean(),
        jerk_hinge=hinge_sq(da.abs() - JERK_MAX).mean(),
        alat_smooth=(a_lat.pow(2)).mean() * 0.1,
        alat_hinge=hinge_sq(a_lat.abs() - A_LAT_MAX).mean(),
        lim_a=(hinge_sq(a - A_MAX) + hinge_sq(A_MIN - a)).mean(),
        lim_v=(hinge_sq(v - V_MAX) + hinge_sq(V_MIN - v)).mean(),
        lim_delta=hinge_sq(delta.abs() - DELTA_MAX).mean(),
    )


def sample_grid_channel(img, xy, pad_value=-4.0):
    """Bilinear sampling of an image channel (B, H, W) at ego-frame points xy (B, K, 2)."""
    B, K = xy.shape[:2]
    u = (xy[..., 0] - BEV_X_MIN) / (BEV_X_MAX - BEV_X_MIN) * 2.0 - 1.0
    v = (xy[..., 1] - BEV_Y_MIN) / (BEV_Y_MAX - BEV_Y_MIN) * 2.0 - 1.0
    inside = (u.abs() <= 1.0) & (v.abs() <= 1.0)
    grid = torch.stack([u, v], dim=-1).unsqueeze(1)          # (B, 1, K, 2)
    s = F.grid_sample(img.unsqueeze(1), grid, mode="bilinear",
                      padding_mode="border", align_corners=False).squeeze(1).squeeze(1)
    return torch.where(inside, s, torch.full_like(s, pad_value))


def drivable_sdf_from_bev(bev):
    """Decode the quantized route SDF channel (channel 5, in [0, 1]) to meters."""
    return (bev[:, 5] - 0.5) * 8.0


def road_terms(traj, bev):
    sdf_grid = drivable_sdf_from_bev(bev)
    xy = traj[..., :2]
    sdf = sample_grid_channel(sdf_grid, xy, pad_value=-4.0)
    return dict(road_hinge=hinge_sq(SDF_MIN - sdf).mean(),
                road_margin=hinge_sq(0.25 - sdf).mean())


def capsule_centers(xy, heading, half_len=CAR_HALF_LEN):
    """xy (..., 2), heading (...) -> (..., 2, 2) front/rear circle centres."""
    c, s = torch.cos(heading), torch.sin(heading)
    front = torch.stack([xy[..., 0] + half_len * c, xy[..., 1] + half_len * s], dim=-1)
    rear = torch.stack([xy[..., 0] - half_len * c, xy[..., 1] - half_len * s], dim=-1)
    return torch.stack([front, rear], dim=-2)


def collision_terms(traj, nb_cv, nb_mask, nb_heading, t_query):
    """Collision penalty against neighbour constant-velocity future boxes.

    Each vehicle is represented by a 2-circle capsule (front / rear circles at
    +/- CAR_HALF_LEN along its heading, radius CAR_RADIUS).
    traj (B,K,6); nb_cv (B,A,K,2) CV positions at the query times;
    nb_mask (B,A) bool; nb_heading (B,A) rad; t_query (K,) seconds.
    """
    B, K = traj.shape[:2]
    xy, psi = traj[..., :2], traj[..., 2]
    ego_c = capsule_centers(xy, psi)                       # (B, K, 2, 2)
    # neighbour centres: (B, A, K, 2, 2)
    nb_c = capsule_centers(nb_cv, nb_heading[:, :, None].expand(-1, -1, K))
    # pairwise distances: (B, A, K, 2_ego, 2_nb)
    diff = ego_c[:, None, :, :, None, :] - nb_c[:, :, :, None, :, :]
    dist = torch.linalg.norm(diff, dim=-1)
    d_min = dist.amin(dim=(-1, -2))                       # (B, A, K)
    margin = 2.0 * CAR_RADIUS + COLL_MARGIN + COLL_MARGIN_RATE * t_query[None, None, :]
    pen = hinge_sq(margin - d_min)                        # (B, A, K)
    m = nb_mask[:, :, None].expand(-1, -1, K).float()
    loss = (pen * m).sum() / m.sum().clamp_min(1.0)
    # violation rate (for logging): any pair closer than the physical overlap distance
    overlap = (d_min < 2.0 * CAR_RADIUS) & nb_mask[:, :, None]
    viol_rate = overlap.any(dim=1).float().mean()
    return dict(coll=loss), viol_rate
