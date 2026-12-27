"""Regenerate the two BEV example figures used in the paper (Fig. 1 and Fig. 2).

The figures show test sample index 8162 (scenario 19332.csv):
  results/figures/bev_channels_example.png : the six ego-centric BEV channels
  results/figures/bev_example.png          : composed BEV view with ego history and expert trajectory
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import PlannerData
from visualize import draw_sample, plot_channel_grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, default=8162, help="dataset sample index (test split)")
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "figures"))
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = PlannerData()

    plot_channel_grid(data, args.idx, out / "bev_channels_example.png")

    fig, ax = plt.subplots(figsize=(6, 6))
    draw_sample(ax, data, args.idx)
    fig.tight_layout()
    fig.savefig(out / "bev_example.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / "bev_channels_example.png", "and", out / "bev_example.png")


if __name__ == "__main__":
    main()
