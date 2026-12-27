"""BEV visualisation helpers for PI-NMP qualitative results."""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from map_utils import (BEV_X_MAX, BEV_X_MIN, BEV_Y_MAX, BEV_Y_MIN, BEV_RES)

# validated categorical palette (light mode)
C_BLUE = "#257de0"
C_ORANGE = "#f47230"
C_AQUA = "#00b894"
C_RED = "#ec4647"
C_VIOLET = "#6a4ce2"
C_GRAY = "#666666"

EXTENT = [BEV_X_MIN, BEV_X_MAX, BEV_Y_MIN, BEV_Y_MAX]


def bev_rgb(bev):
    """Compose an RGB image (H, W, 3) from a model-format BEV tensor.

    ``bev``: float array (C, H, W); channels 0-4 binary in [0, 1], channel 5
    the quantized SDF in [0, 1].
    """
    b = np.asarray(bev, dtype=np.float32)
    rgb = np.ones((bev.shape[1], bev.shape[2], 3), dtype=np.float32)
    # other lanes (light tan)
    lane = b[2][..., None]
    rgb = rgb * (1 - 0.55 * lane) + np.array([0.96, 0.88, 0.78]) * 0.55 * lane
    # route corridor (light blue)
    cor = b[0][..., None]
    rgb = rgb * (1 - 0.70 * cor) + np.array([0.80, 0.90, 0.99]) * 0.70 * cor
    # route centreline (blue)
    cen = (b[1] > 0.5).astype(np.float32)[..., None]
    rgb = rgb * (1 - cen) + np.array([0.145, 0.49, 0.878]) * cen
    # neighbours: current (red) / CV future (salmon)
    fut = b[4][..., None]
    rgb = rgb * (1 - 0.55 * fut) + np.array([0.99, 0.72, 0.70]) * 0.55 * fut
    now = b[3][..., None]
    rgb = rgb * (1 - 0.9 * now) + np.array([0.925, 0.275, 0.278]) * 0.9 * now
    return np.clip(rgb, 0, 1)


def draw_sample(ax, data, idx, pred_xy=None, pred_label="PI-NMP", show_legend=True):
    batch = data.get_batch([idx])
    bev = batch["bev"][0].numpy()
    ax.imshow(bev_rgb(bev), extent=EXTENT, origin="lower", interpolation="nearest")
    hist = batch["ego_hist"][0].numpy()
    gt = batch["gt"][0].numpy()
    ax.plot(hist[:, 0], hist[:, 1], "-", color=C_GRAY, lw=1.5, label="ego history")
    ax.plot(0, 0, "o", color="black", ms=4)
    ax.plot(gt[:, 0], gt[:, 1], "--", color=C_AQUA, lw=2.0, label="expert (GT)")
    if pred_xy is not None:
        ax.plot(pred_xy[:, 0], pred_xy[:, 1], "-", color=C_ORANGE, lw=2.0,
                label=pred_label)
    ax.set_xlim(BEV_X_MIN, BEV_X_MAX); ax.set_ylim(BEV_Y_MIN, BEV_Y_MAX)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m, forward)"); ax.set_ylabel("y (m, left)")
    ax.tick_params(labelsize=7)
    if show_legend:
        ax.legend(fontsize=7, loc="lower left", framealpha=0.85)


def plot_channel_grid(data, idx, path):
    bev = data.get_batch([idx])["bev"][0].numpy()
    names = ["0 drivable corridor", "1 route centreline", "2 other lanes",
             "3 agents now", "4 agents CV-future", "5 drivable SDF"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
    for k, ax in enumerate(axes.flat):
        ch = bev[k]
        im = ax.imshow(ch, extent=EXTENT, origin="lower", cmap="viridis", aspect="auto")
        ax.set_title(names[k], fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle(f"BEV channels — scenario {idx}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
