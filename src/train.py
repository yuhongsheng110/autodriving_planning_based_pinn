"""Train PI-NMP (Physics-Informed Neural Motion Planner) on Argoverse data."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dataset import PlannerData, query_times, to_device
from evaluate import evaluate_model
from model import PINNPlanner
from physics import (collision_terms, comfort_terms, kinematics_terms, road_terms,
                     time_derivatives)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

DEFAULT_WEIGHTS = dict(
    pos=1.0,
    kin_xy=2.0, kin_psi=50.0, kin_v=1.0,
    jerk_smooth=0.01, jerk_hinge=0.2,
    alat_smooth=0.2, alat_hinge=0.5,
    lim_a=0.5, lim_v=1.0, lim_delta=0.5,
    road_hinge=5.0, road_margin=0.5,
    coll=10.0,
)


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", type=str, default="pi_nmp")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-physics", action="store_true",
                    help="ablation: imitation (data) loss only")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--val-eval-n", type=int, default=512)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--weights-json", type=str, default="")
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_dir = RES / "logs"; log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = RES / "checkpoints"; ckpt_dir.mkdir(parents=True, exist_ok=True)

    logf = open(log_dir / f"train_{args.name}.log", "w")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    log(f"args: {vars(args)} device={device}")
    data = PlannerData()
    train_idx = data.splits["train"]
    val_idx = data.splits["val"]
    test_idx = data.splits["test"]
    if args.max_train:
        rng = np.random.default_rng(args.seed)
        train_idx = rng.choice(train_idx, size=min(args.max_train, len(train_idx)), replace=False)
    log(f"dataset: N={data.N}, train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    weights = dict(DEFAULT_WEIGHTS)
    if args.weights_json:
        with open(args.weights_json) as f:
            weights.update(json.load(f))
    if args.no_physics:
        for k in list(weights):
            if k != "pos":
                weights[k] = 0.0
    use_physics = any(v != 0.0 for k, v in weights.items() if k != "pos")
    log(f"weights: {weights}")

    model = PINNPlanner().to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device))
        log(f"resumed from {args.resume}")
    n_params = sum(p.numel() for p in model.parameters())
    log(f"model params: {n_params}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = max(len(train_idx) // args.batch_size, 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps_per_epoch, eta_min=args.lr * 0.05)

    tq = query_times().to(device)
    rng = np.random.default_rng(args.seed)
    val_eval_idx = val_idx[: args.val_eval_n]

    history = []
    best_ade = 1e9
    best_epoch = -1
    bad_epochs = 0

    for epoch in range(args.epochs):
        model.train()
        perm = rng.permutation(train_idx)
        term_sums, n_steps = {}, 0
        t0 = time.time()
        for s in range(steps_per_epoch):
            idx = perm[s * args.batch_size:(s + 1) * args.batch_size]
            if len(idx) < 2:
                continue
            batch = to_device(data.get_batch(idx), device)
            B = len(idx)
            t = tq[None].expand(B, -1).clone().requires_grad_(True)
            ctx = model.encode(batch)
            traj = model.field(ctx, t, batch["ego_state"])

            err = torch.linalg.norm(traj[..., :2] - batch["gt"], dim=-1)
            loss_pos = F.huber_loss(err, torch.zeros_like(err), delta=1.0)
            total = weights["pos"] * loss_pos
            terms = {"pos": float(loss_pos.detach())}
            if use_physics:
                derivs = time_derivatives(traj, t)
                ph = {}
                ph.update(kinematics_terms(traj, derivs))
                ph.update(comfort_terms(traj, derivs))
                ph.update(road_terms(traj, batch["bev"]))
                coll_dict, _ = collision_terms(
                    traj, batch["neigh_cv"], batch["neigh_mask"],
                    batch["neigh_state"][..., 4], tq)
                ph.update(coll_dict)
                for k, v in ph.items():
                    w = weights.get(k, 0.0)
                    terms[k] = float(v.detach())
                    if w != 0.0:
                        total = total + w * v
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            for k, v in terms.items():
                term_sums[k] = term_sums.get(k, 0.0) + v
            n_steps += 1
            if s % 100 == 0:
                msg = " ".join(f"{k}={term_sums[k]/(n_steps):.3e}" for k in sorted(term_sums))
                log(f"epoch {epoch} step {s}/{steps_per_epoch} lr={sched.get_last_lr()[0]:.2e} "
                    f"total={float(total.detach()):.3e} | {msg}")
        train_terms = {k: v / max(n_steps, 1) for k, v in term_sums.items()}
        train_time = time.time() - t0

        val_sum = evaluate_model(model, data, val_eval_idx, device,
                                 batch_size=64, with_derivs=use_physics)
        rec = dict(epoch=epoch, train_terms=train_terms, val=val_sum,
                   train_time_s=train_time, lr=sched.get_last_lr()[0])
        history.append(rec)
        log(f"== epoch {epoch} done in {train_time:.1f}s | train pos={train_terms['pos']:.4f} "
            f"| val ADE={val_sum['ade']:.4f} FDE={val_sum['fde']:.4f} "
            f"coll={val_sum['collision_rate']:.4f} offroad={val_sum['offroad_rate']:.4f} "
            + (f"kin={val_sum.get('kin_rms', float('nan')):.4f}" if use_physics else ""))

        improved = val_sum["ade"] < best_ade * 0.995
        if improved:
            best_ade = val_sum["ade"]; best_epoch = epoch; bad_epochs = 0
            torch.save(model.state_dict(), ckpt_dir / f"{args.name}_best.pt")
        else:
            bad_epochs += 1
        torch.save(model.state_dict(), ckpt_dir / f"{args.name}_last.pt")
        with open(log_dir / f"train_{args.name}_history.json", "w") as f:
            json.dump(history, f, indent=2)
        if bad_epochs >= args.patience:
            log(f"early stop: no val ADE improvement (>0.5%) for {args.patience} epochs")
            break

    # ---------------- final test evaluation ----------------
    best_ckpt = ckpt_dir / f"{args.name}_best.pt"
    if best_ckpt.exists():
        model.load_state_dict(torch.load(best_ckpt, map_location=device))
    log("loading best checkpoint for test evaluation")
    test_sum = evaluate_model(model, data, test_idx, device, batch_size=64,
                              with_derivs=True)
    log(f"TEST: {json.dumps(test_sum, indent=2)}")
    out = dict(name=args.name, args=vars(args), weights=weights,
               n_params=n_params, best_epoch=best_epoch, best_val_ade=best_ade,
               test=test_sum, history=history)
    with open(RES / "metrics" / f"{args.name}_test.json", "w") as f:
        json.dump(out, f, indent=2)
    logf.close()


if __name__ == "__main__":
    main()
