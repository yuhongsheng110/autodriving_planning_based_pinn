"""Evaluate classical baselines (CV, CTRV, centreline, sampling rollout) on test split."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from baselines import centerline_traj, ctrv_traj, cv_traj, srp_traj_batch
from dataset import PlannerData
from evaluate import evaluate_predictions

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def make_fn(name):
    def fn(batch, tq, device):
        b = {k: v.detach().cpu().numpy() for k, v in batch.items()}
        if name == "cv":
            traj = cv_traj(b["ego_state"])
        elif name == "ctrv":
            traj = ctrv_traj(b["ego_state"])
        elif name == "centerline":
            traj = centerline_traj(b["route"], b["route_mask"], b["ego_state"])
        elif name == "srp":
            traj = srp_traj_batch(b)
        else:
            raise ValueError(name)
        return torch.from_numpy(traj).to(device)
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=str, default="test")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    data = PlannerData()
    idx = data.splits[args.split]
    if args.limit:
        idx = idx[: args.limit]
    out = {}
    all_arrays = {}
    for name in ["cv", "ctrv", "centerline", "srp"]:
        t0 = time.time()
        res, arrs = evaluate_predictions(make_fn(name), data, idx, device="cpu",
                                         batch_size=128, return_arrays=True)
        dt = time.time() - t0
        res["eval_time_s"] = dt
        res["ms_per_scenario"] = 1000.0 * dt / len(idx)
        out[name] = res
        for k, v in arrs.items():
            all_arrays[f"{name}_{k}"] = v
        print(name, json.dumps(res), flush=True)
    with open(RES / "metrics" / f"baselines_{args.split}.json", "w") as f:
        json.dump(out, f, indent=2)
    np.savez(RES / "metrics" / f"baselines_{args.split}_arrays.npz", **all_arrays)


if __name__ == "__main__":
    main()
