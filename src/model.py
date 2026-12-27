"""PI-NMP: Physics-Informed Neural Motion Planner.

Multimodal inputs (BEV raster + vector agent histories + route polyline + ego
state) are fused into a context vector c.  A coordinate network ("trajectory
field") g_theta(t, c) outputs a continuous-time trajectory (x, y, psi, v, a,
delta) for any query time t in [0, T].  The initial condition at t=0 is
enforced *by construction* through linear anchoring of the state:
    x(t) = t * dx_raw(t),  y(t) = t * dy_raw(t),  psi(t) = t * dpsi_raw(t),
    v(t) = v0 + t * dv_raw(t),
so that the planner satisfies x(0)=y(0)=psi(0)=0 and v(0)=v0 exactly (hard
PINN initial condition).  The controls a(t), delta(t) are free functions of
time (they have no initial-condition requirement in the planning problem).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

HORIZON = 3.0          # planning horizon (s)
OBS_LEN = 20           # 2 s of history at 10 Hz
FUT_LEN = 30           # 3 s of future at 10 Hz
K_NEIGH = 16
ROUTE_POINTS = 40
BEV_C = 6


class BEVEncoder(nn.Module):
    """Small CNN encoder for the 128x128x6 ego-centric BEV tensor."""

    def __init__(self, in_ch=BEV_C, emb_dim=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 5, stride=2, padding=2), nn.ReLU(inplace=True),  # 64x64
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),     # 32x32
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.ReLU(inplace=True),     # 16x16
            nn.Conv2d(96, 128, 3, stride=2, padding=1), nn.ReLU(inplace=True),    # 8x8
            nn.Conv2d(128, 64, 1), nn.ReLU(inplace=True),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, emb_dim), nn.ReLU(inplace=True),
        )

    def forward(self, bev):
        return self.fc(self.conv(bev))


class NeighborEncoder(nn.Module):
    """Point-wise MLP over agent histories + masked max/mean pooling."""

    def __init__(self, out_dim=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(OBS_LEN * 5, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 32), nn.ReLU(inplace=True),
        )
        self.out = nn.Linear(64, out_dim)

    def forward(self, neigh, neigh_mask):
        # neigh: (B, K, 20, 5), neigh_mask: (B, K) bool
        B, K = neigh.shape[:2]
        h = self.mlp(neigh.reshape(B, K, -1)) * neigh_mask[..., None]
        hmax = h.masked_fill(~neigh_mask[..., None], -1e4).max(dim=1).values
        denom = neigh_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)[..., None]
        hmean = h.sum(dim=1, keepdim=True) / denom
        pooled = torch.cat([hmax, hmean.squeeze(1)], dim=-1)
        return self.out(pooled)


class RouteEncoder(nn.Module):
    def __init__(self, out_dim=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(ROUTE_POINTS * 2, 128), nn.ReLU(inplace=True),
            nn.Linear(128, out_dim), nn.ReLU(inplace=True),
        )

    def forward(self, route, route_mask):
        r = (route * route_mask[..., None]).reshape(route.shape[0], -1)
        return self.mlp(r)


class EgoEncoder(nn.Module):
    def __init__(self, out_dim=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(OBS_LEN * 4 + 3, 64), nn.ReLU(inplace=True),
            nn.Linear(64, out_dim), nn.ReLU(inplace=True),
        )

    def forward(self, ego_hist, ego_state):
        # ego_state: (B, 4) -> use (v0, a0, delta0)
        x = torch.cat([ego_hist.reshape(ego_hist.shape[0], -1), ego_state[:, :3]], dim=-1)
        return self.mlp(x)


class TrajectoryField(nn.Module):
    """Coordinate MLP g_theta(t, c) with hard initial-condition anchoring."""

    def __init__(self, ctx_dim=256, hidden=256, freqs=(1.0, 2.0, 4.0, 8.0, 16.0)):
        super().__init__()
        self.freqs = freqs
        in_dim = ctx_dim + 1 + 2 * len(freqs)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden // 2), nn.ReLU(inplace=True),
            nn.Linear(hidden // 2, 6),
        )
        # small last-layer init so that the initial trajectory is close to rest
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.mlp[-1].bias)

    def time_features(self, t):
        u = (t / HORIZON)[..., None]                       # (..., 1) in [0, 1]
        feats = [u]
        for f in self.freqs:
            ang = 2.0 * math.pi * f * u
            feats.append(torch.sin(ang))
            feats.append(torch.cos(ang))
        return torch.cat(feats, dim=-1)                     # (..., 1+2F)

    def forward(self, ctx, t, ego_state):
        """ctx (B, D), t (B, K) or (K,), ego_state (B, >=3) -> (B, K, 6)."""
        if t.dim() == 1:
            t = t[None, :].expand(ctx.shape[0], -1)
        B, K = t.shape
        tf = self.time_features(t)                          # (B, K, 1+2F)
        c = ctx[:, None, :].expand(-1, K, -1)
        raw = self.mlp(torch.cat([c, tf], dim=-1))          # (B, K, 6)
        v0 = ego_state[:, 0:1]
        # hard initial condition for the state (x, y, psi, v); the controls
        # (acceleration, steering) are unconstrained functions of time
        x = t * raw[..., 0]
        y = t * raw[..., 1]
        psi = t * raw[..., 2]
        v = v0 + t * raw[..., 3]
        a = raw[..., 4]
        delta = raw[..., 5]
        return torch.stack([x, y, psi, v, a, delta], dim=-1)


class PINNPlanner(nn.Module):
    def __init__(self, bev_dim=256, ctx_dim=256):
        super().__init__()
        self.bev_enc = BEVEncoder(emb_dim=bev_dim)
        self.nb_enc = NeighborEncoder(out_dim=64)
        self.route_enc = RouteEncoder(out_dim=64)
        self.ego_enc = EgoEncoder(out_dim=64)
        self.fuse = nn.Sequential(
            nn.Linear(bev_dim + 64 * 3, ctx_dim), nn.ReLU(inplace=True),
            nn.Linear(ctx_dim, ctx_dim), nn.LayerNorm(ctx_dim),
        )
        self.field = TrajectoryField(ctx_dim=ctx_dim)

    def encode(self, batch):
        bev = batch["bev"]
        nb_mask = batch["neigh_mask"]
        z_bev = self.bev_enc(bev)
        z_nb = self.nb_enc(batch["neigh"], nb_mask)
        z_route = self.route_enc(batch["route"], batch["route_mask"])
        z_ego = self.ego_enc(batch["ego_hist"], batch["ego_state"])
        ctx = self.fuse(torch.cat([z_bev, z_nb, z_route, z_ego], dim=-1))
        return ctx

    def forward(self, batch, t):
        ctx = self.encode(batch)
        return self.field(ctx, t, batch["ego_state"])
