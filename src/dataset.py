"""Dataset access helpers for preprocessed PI-NMP data."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from model import FUT_LEN, K_NEIGH

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
SPLIT_FILE = ROOT / "data" / "splits" / "splits.json"


def query_times():
    """Query times t = 0.1, 0.2, ..., 3.0 s (30 steps at 10 Hz)."""
    return torch.arange(1, FUT_LEN + 1, dtype=torch.float32) * 0.1


class PlannerData:
    """In-memory vector data + memmapped BEV tensors with split indices."""

    def __init__(self, proc_dir=PROC, split_file=SPLIT_FILE):
        proc_dir = Path(proc_dir)
        with open(proc_dir / "bev_shape.json") as f:
            info = json.load(f)
        self.N = info["N"]
        self.C = info["C"]
        self.H = info["H"]
        self.W = info["W"]
        self.bev = np.memmap(proc_dir / "bev.bin", dtype=np.uint8, mode="r",
                             shape=(self.N, self.C, self.H, self.W))
        z = np.load(proc_dir / "vectors.npz")
        self.vec = {k: z[k] for k in z.files}
        with open(split_file) as f:
            self.splits = json.load(f)
        self.splits = {k: np.asarray(v, dtype=np.int64) for k, v in self.splits.items()}

    def __len__(self):
        return self.N

    def get_batch(self, idx):
        """Return a dict of tensors for integer indices ``idx`` (array-like)."""
        idx = np.asarray(idx, dtype=np.int64)
        out = {}
        bev = self.bev[idx].astype(np.float32)                 # copy (B, 6, H, W)
        # channels 0-4 are binary masks (0/1); channel 5 is the quantized SDF
        bev[:, 5] /= 255.0
        out["bev"] = torch.from_numpy(bev)                     # (B, 6, H, W)
        for k in ["ego_hist", "ego_state", "gt", "route", "neigh",
                  "neigh_state", "neigh_cv", "neigh_gt"]:
            out[k] = torch.from_numpy(self.vec[k][idx].astype(np.float32))
        out["route_mask"] = torch.from_numpy(self.vec["route_mask"][idx].astype(np.float32))
        out["neigh_gt_mask"] = torch.from_numpy(self.vec["neigh_gt_mask"][idx].astype(np.float32))
        cnt = self.vec["neigh_count"][idx].astype(np.int64)
        out["neigh_count"] = torch.from_numpy(cnt)
        K = out["neigh"].shape[1]
        out["neigh_mask"] = torch.arange(K)[None, :] < torch.from_numpy(cnt)[:, None]
        return out


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}
