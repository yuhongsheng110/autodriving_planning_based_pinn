"""Final analysis: tables, figures, latency and stratified metrics for PI-NMP.

Run after train.py (pi_nmp and imitation_only) and run_baselines.py have
produced checkpoints and metric files.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import PlannerData, query_times, to_device
from evaluate import evaluate_model, evaluate_predictions
from model import PINNPlanner
from visualize import bev_rgb, C_AQUA, C_BLUE, C_GRAY, C_ORANGE, C_RED, C_VIOLET, EXTENT

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MET = RES / "metrics"
FIG = RES / "figures"
TAB = RES / "tables"
MET.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

PALETTE = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894",
           "yellow": "#f2a600", "magenta": "#ee7fac", "green": "#008a17",
           "violet": "#6a4ce2", "red": "#ec4647", "gray": "#666666"}


def load_model(name, device):
    model = PINNPlanner().to(device)
    ckpt = RES / "checkpoints" / f"{name}_best.pt"
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    return model


def eval_model_arrays(model, data, idx, device):
    summary, arrs = evaluate_model(model, data, idx, device, batch_size=64,
                                   with_derivs=True, return_arrays=True)
    return summary, arrs


def latency_benchmark(model, data, device, n_gpu=30, n_cpu=10):
    tq = query_times().to(device)
    batch = to_device(data.get_batch(data.splits["test"][:64]), device)
    out = {}
    with torch.no_grad():
        for _ in range(3):
            ctx = model.encode(batch); model.field(ctx, tq[None].expand(64, -1), batch["ego_state"])
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n_gpu):
            ctx = model.encode(batch)
            model.field(ctx, tq[None].expand(64, -1), batch["ego_state"])
        torch.cuda.synchronize()
        out["gpu_ms_per_scenario_b64"] = 1000.0 * (time.time() - t0) / (n_gpu * 64)
    # single-sample GPU and CPU latency
    b1 = to_device(data.get_batch(data.splits["test"][:1]), device)
    with torch.no_grad():
        for _ in range(3):
            ctx = model.encode(b1); model.field(ctx, tq[None].expand(1, -1), b1["ego_state"])
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50):
            ctx = model.encode(b1)
            model.field(ctx, tq[None].expand(1, -1), b1["ego_state"])
        torch.cuda.synchronize()
        out["gpu_ms_per_scenario_b1"] = 1000.0 * (time.time() - t0) / 50
    model_cpu = PINNPlanner()
    model_cpu.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    model_cpu.eval()
    b1c = {k: v.cpu() for k, v in b1.items()}
    tqc = query_times()
    with torch.no_grad():
        for _ in range(2):
            ctx = model_cpu.encode(b1c); model_cpu.field(ctx, tqc[None].expand(1, -1), b1c["ego_state"])
        t0 = time.time()
        for _ in range(n_cpu):
            ctx = model_cpu.encode(b1c)
            model_cpu.field(ctx, tqc[None].expand(1, -1), b1c["ego_state"])
        out["cpu_ms_per_scenario_b1"] = 1000.0 * (time.time() - t0) / n_cpu
    return out


def expert_reference(data, idx, device):
    """Evaluate the expert (ground-truth) trajectory under the same metrics."""
    gt = data.vec["gt"][idx].astype(np.float32)          # (N, 30, 2)
    prev = np.concatenate([np.zeros((len(idx), 1, 2), dtype=np.float32), gt[:, :-1]], axis=1)
    d = gt - prev
    hd = np.arctan2(d[..., 1], d[..., 0])
    small = (d ** 2).sum(-1) < 1e-4
    for k in range(1, hd.shape[1]):
        hd[small[:, k], k] = hd[small[:, k], k - 1]
    hd[small[:, 0], 0] = 0.0
    traj = np.zeros((len(idx), gt.shape[1], 6), dtype=np.float32)
    traj[..., 0:2] = gt
    traj[..., 2] = hd
    return evaluate_predictions(traj, data, idx, device, batch_size=64, return_arrays=True)


def speed_bucket_analysis(data, idx, arrays_dict):
    v0 = data.vec["ego_state"][idx, 0]
    edges = [0.0, 1.0, 4.0, 7.0, 10.0, 13.0, 100.0]
    labels = ["<1", "1-4", "4-7", "7-10", "10-13", ">13"]
    bins = np.digitize(v0, edges[1:-1], right=False)  # 0..5
    out = {}
    for bi, lab in enumerate(labels):
        m = bins == bi
        rec = dict(n=int(m.sum()), frac=float(m.mean())) if m.any() else dict(n=0, frac=0.0)
        for name, arr in arrays_dict.items():
            if m.any():
                rec[f"{name}_ade"] = float(arr["ade"][m].mean())
                if "coll" in arr:
                    rec[f"{name}_coll"] = float(arr["coll"][m].mean())
        out[lab] = rec
    return out


def plot_training_curves():
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    specs = [("pi_nmp", "PI-NMP (physics)", PALETTE["blue"]),
             ("imitation_only", "Imitation-only", PALETTE["orange"])]
    for name, label, col in specs:
        p = RES / "logs" / f"train_{name}_history.json"
        if not p.exists():
            continue
        h = json.load(open(p))
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["val"]["ade"] for r in h], "-o", ms=3, color=col, label=label)
        axes[1].plot(ep, [r["val"]["collision_rate"] * 100 for r in h], "-o", ms=3, color=col, label=label)
        axes[1].plot(ep, [r["val"]["offroad_rate"] * 100 for r in h], "--s", ms=3, color=col,
                     label=label + " off-road")
        axes[2].plot(ep, [r["train_terms"]["pos"] for r in h], "-o", ms=3, color=col, label=label)
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("val ADE (m)"); axes[0].set_title("Validation ADE")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("% scenarios"); axes[1].set_title("Val collision / off-road rate")
    axes[2].set_xlabel("epoch"); axes[2].set_ylabel("train imitation loss"); axes[2].set_title("Training loss")
    for a in axes:
        a.grid(True, alpha=0.3); a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png", dpi=150)
    plt.close(fig)


def plot_comparison_bars(main_table):
    names = list(main_table.keys())
    labels = [main_table[n].get("label", n) for n in names]
    cols = [PALETTE.get(main_table[n].get("color", "blue"), "#257de0") for n in names]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
    panels = [("ade", "ADE (m)"), ("collision_rate", "Collision rate (%)"),
              ("offroad_rate", "Off-road rate (%)"), ("kin_rms", "Kinematic residual")]
    for ax, (key, title) in zip(axes, panels):
        vals = []
        for n in names:
            v = main_table[n].get(key, np.nan)
            if key in ("collision_rate", "offroad_rate") and v is not None and not (isinstance(v, float) and np.isnan(v)):
                v = v * 100.0
            vals.append(v)
        vals = np.asarray([np.nan if v is None else v for v in vals], dtype=float)
        ok = np.isfinite(vals)
        ax.bar(np.arange(len(names))[ok], vals[ok], color=np.array(cols)[ok])
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
        ax.set_title(title, fontsize=9)
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(i, v, f"{v:.2f}" if v < 20 else f"{v:.0f}", ha="center",
                        va="bottom", fontsize=6)
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "comparison_bars.png", dpi=150)
    plt.close(fig)


def plot_speed_buckets(sb):
    labels = [k for k in sb if sb[k]["n"] > 0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    specs = [("cv", "CV", PALETTE["gray"]), ("ctrv", "CTRV", PALETTE["yellow"]),
             ("centerline", "Centerline", PALETTE["aqua"]), ("srp", "SRP", PALETTE["magenta"]),
             ("imitation_only", "Imitation-only", PALETTE["orange"]),
             ("pi_nmp", "PI-NMP", PALETTE["blue"])]
    for name, label, col in specs:
        vals = [sb[l].get(f"{name}_ade", np.nan) for l in labels]
        if all(np.isnan(v) for v in vals):
            continue
        axes[0].plot(range(len(labels)), vals, "-o", ms=4, color=col, label=label)
        vals = [sb[l].get(f"{name}_coll", np.nan) * 100 for l in labels]
        axes[1].plot(range(len(labels)), vals, "-o", ms=4, color=col, label=label)
    axes[0].set_xticks(range(len(labels))); axes[0].set_xticklabels(labels)
    axes[0].set_xlabel("initial ego speed (m/s)"); axes[0].set_ylabel("ADE (m)")
    axes[0].set_title("ADE by speed bucket")
    axes[1].set_xticks(range(len(labels))); axes[1].set_xticklabels(labels)
    axes[1].set_xlabel("initial ego speed (m/s)"); axes[1].set_ylabel("collision rate (%)")
    axes[1].set_title("Collision rate by speed bucket")
    for a in axes:
        a.grid(True, alpha=0.3); a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "speed_buckets.png", dpi=150)
    plt.close(fig)


def plot_qualitative(data, idx, models, device, out_path, info=None):
    """2x2 qualitative BEV panels with expert, PI-NMP and imitation-only trajectories."""
    batch = to_device(data.get_batch(idx), device)
    tq = query_times().to(device)
    preds = {}
    with torch.no_grad():
        for name, model in models.items():
            ctx = model.encode(batch)
            traj = model.field(ctx, tq[None].expand(len(idx), -1), batch["ego_state"])
            preds[name] = traj[..., :2].cpu().numpy()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 11.0))
    for j, (ax, i) in enumerate(zip(axes.flat, range(len(idx)))):
        b = data.get_batch([idx[i]])
        ax.imshow(bev_rgb(b["bev"][0].numpy()), extent=EXTENT, origin="lower",
                  interpolation="nearest")
        hist = b["ego_hist"][0].numpy(); gt = b["gt"][0].numpy()
        # neighbour ground-truth futures (evaluation diagnostic only)
        ng = b["neigh_gt"][0].numpy(); ngm = b["neigh_gt_mask"][0].numpy()
        nmask = b["neigh_count"][0].item()
        first = True
        for a in range(min(nmask, ng.shape[0])):
            m = ngm[a] > 0.5
            if m.sum() < 2:
                continue
            ax.plot(ng[a, m, 0], ng[a, m, 1], ":", color="#b05050", lw=1.2, alpha=0.8,
                    label="neighbour GT" if first else None)
            first = False
        ax.plot(hist[:, 0], hist[:, 1], "-", color=C_GRAY, lw=1.5, label="ego history")
        ax.plot(0, 0, "o", color="black", ms=4)
        ax.plot(gt[:, 0], gt[:, 1], "--", color=C_AQUA, lw=2.2, label="expert")
        ax.plot(preds["imitation_only"][i, :, 0], preds["imitation_only"][i, :, 1],
                "-.", color=C_ORANGE, lw=1.8, label="imitation-only")
        ax.plot(preds["pi_nmp"][i, :, 0], preds["pi_nmp"][i, :, 1],
                "-", color=C_BLUE, lw=2.0, label="PI-NMP")
        ax.set_xlim(-8, 42); ax.set_ylim(-16, 16)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        ax.set_title(f"scenario {int(idx[i])}", fontsize=9)
        if info is not None and int(idx[i]) in info:
            d = info[int(idx[i])]
            txt = (f"ADE  PI {d['pi_ade']:.2f} / imit. {d['im_ade']:.2f} m\n"
                   f"min dist  PI {d['pi_d']:.2f} / imit. {d['im_d']:.2f} m\n"
                   f"min SDF  PI {d['pi_sdf']:.2f} / imit. {d['im_sdf']:.2f} m")
            ax.text(0.985, 0.02, txt, transform=ax.transAxes, fontsize=7,
                    ha="right", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", alpha=0.9))
        if j == 0:
            ax.legend(fontsize=6.5, loc="lower left", framealpha=0.85)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = PlannerData()
    test_idx = data.splits["test"]

    models = {}
    model_summ = {}
    model_arrs = {}
    for name in ["pi_nmp", "imitation_only"]:
        if (RES / "checkpoints" / f"{name}_best.pt").exists():
            models[name] = load_model(name, device)
            summ, arrs = eval_model_arrays(models[name], data, test_idx, device)
            model_summ[name] = summ
            model_arrs[name] = arrs
            np.savez(MET / f"{name}_test_arrays.npz", **arrs)
            with open(MET / f"{name}_test_full.json", "w") as f:
                json.dump(summ, f, indent=2)
            print(name, json.dumps(summ, indent=2))

    base = json.load(open(MET / "baselines_test.json"))
    ba = np.load(MET / "baselines_test_arrays.npz")
    base_arrs = {n: {k: ba[f"{n}_{k}"] for k in
                     ["ade", "fde", "miss", "min_sdf", "offroad", "d_coll", "coll", "coll_near"]}
                 for n in base}
    expert_summ, expert_arrs = expert_reference(data, test_idx, device)
    np.savez(MET / "expert_test_arrays.npz", **expert_arrs)
    print("expert:", json.dumps(expert_summ, indent=2))

    # ---------------- main comparison table ----------------
    rows = []
    label_map = {"cv": "CV", "ctrv": "CTRV", "centerline": "Centerline", "srp": "SRP",
                 "imitation_only": "Imitation-only", "pi_nmp": "PI-NMP (ours)"}
    color_map = {"cv": "gray", "ctrv": "yellow", "centerline": "aqua", "srp": "magenta",
                 "imitation_only": "orange", "pi_nmp": "blue"}
    for n in ["cv", "ctrv", "centerline", "srp"]:
        s = base[n]
        rows.append(dict(key=n, label=label_map[n], color=color_map[n],
                         ade=s["ade"], fde=s["fde"], miss_rate=s["miss_rate"],
                         collision_rate=s["collision_rate"],
                         near_collision_rate=s["near_collision_rate"],
                         offroad_rate=s["offroad_rate"], kin_rms=None,
                         ms_per_scenario=s.get("ms_per_scenario"), params=0))
    lat = {}
    if "pi_nmp" in models:
        lat = latency_benchmark(models["pi_nmp"], data, device)
        print("latency:", lat)
    for n in ["imitation_only", "pi_nmp"]:
        if n not in model_summ:
            continue
        s = model_summ[n]
        rows.append(dict(key=n, label=label_map[n], color=color_map[n],
                         ade=s["ade"], fde=s["fde"], miss_rate=s["miss_rate"],
                         collision_rate=s["collision_rate"],
                         near_collision_rate=s["near_collision_rate"],
                         offroad_rate=s["offroad_rate"], kin_rms=s["kin_rms"],
                         ms_per_scenario=lat.get("gpu_ms_per_scenario_b1"),
                         params=sum(p.numel() for p in models[n].parameters())))
    rows.append(dict(key="expert", label="Expert (GT)", color="gray",
                     ade=expert_summ["ade"], fde=expert_summ["fde"],
                     miss_rate=expert_summ["miss_rate"],
                     collision_rate=expert_summ["collision_rate"],
                     near_collision_rate=expert_summ["near_collision_rate"],
                     offroad_rate=expert_summ["offroad_rate"], kin_rms=None,
                     ms_per_scenario=None, params=0))
    with open(MET / "final_main_table.json", "w") as f:
        json.dump(dict(rows=rows, latency=lat), f, indent=2)
    main_tbl = {r["key"]: r for r in rows}
    plot_comparison_bars({k: v for k, v in main_tbl.items() if k != "expert"})

    # LaTeX main table
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Main results on the held-out test split (6,400 scenarios, 3\,s horizon). "
             r"Kin.\ RMS and latency are only defined for our continuous-time network.}",
             r"\label{tab:main_results}",
             r"\begin{tabular}{lccccccc}", r"\toprule",
             r"Method & ADE$\downarrow$ & FDE$\downarrow$ & MR(\%)$\downarrow$ & Coll.\%$\downarrow$ & Near-coll.\%$\downarrow$ & Off-road\%$\downarrow$ & Kin.\ RMS$\downarrow$ \\",
             r"\midrule"]
    for r in rows:
        def f(v, fmt="{:.3f}"):
            return "--" if v is None else fmt.format(v)
        lines.append(f"{r['label']} & {f(r['ade'])} & {f(r['fde'])} & "
                     f"{f(r['miss_rate']*100, '{:.1f}')} & {f(r['collision_rate']*100, '{:.1f}')} & "
                     f"{f(r['near_collision_rate']*100, '{:.1f}')} & {f(r['offroad_rate']*100, '{:.2f}')} & "
                     f"{f(r['kin_rms'], '{:.3f}')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "main_results.tex").write_text("\n".join(lines) + "\n")

    # ---------------- ablation / constraint table ----------------
    if "pi_nmp" in model_summ and "imitation_only" in model_summ:
        keys = ["ade", "fde", "miss_rate", "collision_rate", "near_collision_rate",
                "offroad_rate", "kin_rms", "jerk_mean", "jerk_viol_rate",
                "alat_viol_rate", "alat_p95", "acc_viol_rate", "vel_viol_rate",
                "delta_viol_rate"]
        with open(MET / "ablation.json", "w") as f:
            json.dump({n: {k: model_summ[n].get(k) for k in keys}
                       for n in ["imitation_only", "pi_nmp"]}, f, indent=2)
        lines = [r"\begin{table}[t]", r"\centering", r"\small",
                 r"\caption{Physics-informed losses as regularisation: imitation-only network vs.\ PI-NMP "
                 r"(same architecture, data and optimisation budget).}",
                 r"\label{tab:ablation}",
                 r"\begin{tabular}{lcccccc}", r"\toprule",
                 r"Method & ADE & FDE & Coll.\% & Off-road\% & Kin.\ RMS & Lat.\ acc.\ viol.\% \\",
                 r"\midrule"]
        for n, lab in [("imitation_only", "Imitation-only"), ("pi_nmp", "PI-NMP")]:
            s = model_summ[n]
            lines.append(f"{lab} & {s['ade']:.3f} & {s['fde']:.3f} & "
                         f"{s['collision_rate']*100:.1f} & {s['offroad_rate']*100:.2f} & "
                         f"{s['kin_rms']:.3f} & {s['alat_viol_rate']*100:.2f} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (TAB / "ablation.tex").write_text("\n".join(lines) + "\n")

    # ---------------- speed buckets ----------------
    arrays_dict = {**base_arrs, "expert": expert_arrs, **model_arrs}
    sb = speed_bucket_analysis(data, test_idx, arrays_dict)
    with open(MET / "speed_buckets.json", "w") as f:
        json.dump(sb, f, indent=2)
    plot_speed_buckets(sb)

    # ---------------- training curves ----------------
    plot_training_curves()

    # ---------------- qualitative examples ----------------
    if "pi_nmp" in models and "imitation_only" in models:
        a_pi = model_arrs["pi_nmp"]; a_im = model_arrs["imitation_only"]
        gt = data.vec["gt"][test_idx]
        lat_end = np.abs(gt[:, -1, 1])
        v0 = data.vec["ego_state"][test_idx, 0]
        picks = []
        # (a) straight cruising with neighbours
        m = (lat_end < 1.0) & (v0 > 8) & (data.vec["neigh_count"][test_idx] >= 6)
        picks.append(int(test_idx[np.flatnonzero(m)[0]]))
        # (b) turning scenario (expert lateral displacement > 3 m)
        m = (lat_end > 3.0)
        if m.any():
            picks.append(int(test_idx[np.flatnonzero(m)[0]]))
        # (c) cases where imitation-only collides but PI-NMP does not (largest margin,
        #     restricted to otherwise well-imitated scenarios so the panel is instructive)
        m = (a_im["coll"] > 0.5) & (a_pi["coll"] < 0.5) & (a_pi["ade"] < 1.0)
        if not m.any():
            m = (a_im["coll"] > 0.5) & (a_pi["coll"] < 0.5)
        if m.any():
            cand = np.flatnonzero(m)
            best = cand[np.argmax(a_pi["d_coll"][cand] - a_im["d_coll"][cand])]
            picks.append(int(test_idx[best]))
        # (d) case where imitation-only leaves the drivable corridor but PI-NMP does not
        m = (a_im["offroad"] > 0.5) & (a_pi["offroad"] < 0.5) & (a_pi["ade"] < 1.2)
        if not m.any():
            m = (a_im["offroad"] > 0.5) & (a_pi["offroad"] < 0.5)
        if m.any():
            cand = np.flatnonzero(m)
            best = cand[np.argmax(a_pi["min_sdf"][cand] - a_im["min_sdf"][cand])]
            picks.append(int(test_idx[best]))
        else:
            m = (a_im["ade"] > a_pi["ade"]) & (lat_end > 2.0)
            if m.any():
                picks.append(int(test_idx[np.flatnonzero(m)[0]]))
        while len(picks) < 4:
            picks.append(int(test_idx[len(picks) * 791 + 17]))
        picks = picks[:4]
        print("qualitative picks:", picks)
        pos = {int(g): k for k, g in enumerate(test_idx)}
        qinfo = {}
        for p in picks:
            k = pos[p]
            qinfo[p] = dict(pi_ade=float(a_pi["ade"][k]), im_ade=float(a_im["ade"][k]),
                            pi_d=float(a_pi["d_coll"][k]), im_d=float(a_im["d_coll"][k]),
                            pi_sdf=float(a_pi["min_sdf"][k]), im_sdf=float(a_im["min_sdf"][k]))
        plot_qualitative(data, picks, models, device, FIG / "qualitative.png", info=qinfo)
        with open(MET / "qualitative_picks.json", "w") as f:
            json.dump(picks, f)

    print("final_analysis done")


if __name__ == "__main__":
    main()
