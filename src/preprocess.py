"""Preprocess Argoverse 1.1 forecasting scenarios into ego-centric PINN planner data.

Outputs (in data/processed):
  bev.bin / bev_shape.json : uint8 memmap (N, 6, 128, 128) BEV feature stack
  vectors.npz              : ego_hist, ego_state, gt, route, route_mask,
                             neigh, neigh_state, neigh_cv, neigh_gt, neigh_gt_mask
  meta.json                : per-sample meta info and dataset statistics
  data/splits/splits.json  : train / val / test scenario indices
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from multiprocessing import Pool

import numpy as np

from map_utils import BEV_C, BEV_H, BEV_W, load_map_index
from parse_argoverse import FUT_LEN, OBS_LEN, load_scenario_csv, scenario_to_sample

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"
MAP_DIR = RAW / "hd_maps" / "map_files"
MAP_XML = {
    "PIT": MAP_DIR / "pruned_argoverse_PIT_10314_vector_map.xml",
    "MIA": MAP_DIR / "pruned_argoverse_MIA_10316_vector_map.xml",
}

_G = {}


def _init_worker():
    for city, path in MAP_XML.items():
        _G[city] = load_map_index(path, PROC / f"map_index_{city}.pkl")


def _worker(csv_path):
    try:
        scen = load_scenario_csv(csv_path)
        map_index = _G.get(scen["city"])
        if map_index is None:
            return csv_path.name, None, "unknown_city"
        sample = scenario_to_sample(scen, map_index)
        if sample is None:
            return csv_path.name, None, "route_or_av_failed"
        return csv_path.name, sample, None
    except Exception as e:  # pragma: no cover
        return csv_path.name, None, f"error:{type(e).__name__}"


def find_csv_dir():
    candidates = sorted(RAW.rglob("*.csv"))
    if not candidates:
        raise FileNotFoundError("no CSV files under data/raw")
    # assume all CSVs live in one directory
    return candidates[0].parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="process at most N scenarios (debug)")
    ap.add_argument("--max-total", type=int, default=32000, help="cap accepted scenarios")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    PROC.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)

    csv_dir = find_csv_dir()
    files = sorted(csv_dir.glob("*.csv"))
    if args.limit:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(files), size=min(args.limit, len(files)), replace=False)
        files = [files[i] for i in idx]
    print(f"[preprocess] CSV dir: {csv_dir} ({len(files)} files)", flush=True)

    max_n = len(files)
    bev_path = PROC / "bev.bin"
    bev_mm = np.memmap(bev_path, dtype=np.uint8, mode="w+",
                       shape=(max_n, BEV_C, BEV_H, BEV_W))

    keys = ["ego_hist", "ego_state", "gt", "route", "route_mask",
            "neigh", "neigh_state", "neigh_cv", "neigh_gt", "neigh_gt_mask"]
    vec = {k: [] for k in keys}
    names, cities, match_fracs, route_lens, n_neighs = [], [], [], [], []
    reasons = {}
    t0 = time.time()
    n_acc = 0
    with Pool(processes=args.workers, initializer=_init_worker) as pool:
        for i, (name, sample, reason) in enumerate(
                pool.imap(_worker, files, chunksize=32)):
            if sample is None:
                reasons[reason] = reasons.get(reason, 0) + 1
            else:
                if n_acc < args.max_total:
                    bev_mm[n_acc] = sample["bev"]
                    for k in keys:
                        vec[k].append(sample[k])
                    names.append(name)
                    cities.append(sample["city"])
                    match_fracs.append(float(sample["match_frac"]))
                    route_lens.append(float(sample["route_len"]))
                    n_neighs.append(int(sample["n_neigh"]))
                    n_acc += 1
            if (i + 1) % 2000 == 0:
                print(f"[preprocess] {i+1}/{len(files)} done, accepted {n_acc}, "
                      f"elapsed {time.time()-t0:.1f}s", flush=True)
    bev_mm.flush()
    del bev_mm
    # trim bev.bin to accepted count by copying the used prefix
    if n_acc < max_n:
        tmp_path = PROC / "bev_tmp.bin"
        src = np.memmap(bev_path, dtype=np.uint8, mode="r",
                        shape=(max_n, BEV_C, BEV_H, BEV_W))
        dst = np.memmap(tmp_path, dtype=np.uint8, mode="w+",
                        shape=(n_acc, BEV_C, BEV_H, BEV_W))
        for s in range(0, n_acc, 1024):
            e = min(s + 1024, n_acc)
            dst[s:e] = src[s:e]
        dst.flush(); del dst, src
        tmp_path.replace(bev_path)

    out = {}
    for k in keys:
        arrs = vec[k]
        if k == "neigh" or k == "neigh_state" or k == "neigh_cv" or k == "neigh_gt" or k == "neigh_gt_mask":
            # pad neighbours to K=16 across samples
            K = 16
            shape_rest = arrs[0].shape[1:] if len(arrs) else None
            pad_shape = (n_acc, K) + shape_rest
            out_arr = np.zeros(pad_shape, dtype=np.float32 if k != "neigh_gt_mask" else np.uint8)
            for i, a in enumerate(arrs):
                out_arr[i, :a.shape[0]] = a
            out[k] = out_arr
        else:
            out[k] = np.stack(arrs).astype(
                np.uint8 if k == "route_mask" else np.float32)
    np.savez(PROC / "vectors.npz", neigh_count=np.asarray(n_neighs, dtype=np.int16), **out)

    with open(PROC / "bev_shape.json", "w") as f:
        json.dump(dict(N=n_acc, C=BEV_C, H=BEV_H, W=BEV_W), f)

    meta = dict(n_files=len(files), n_accepted=n_acc, rejected=reasons,
                cities={c: cities.count(c) for c in set(cities)},
                match_frac_mean=float(np.mean(match_fracs)) if match_fracs else None,
                route_len_mean=float(np.mean(route_lens)) if route_lens else None,
                n_neigh_mean=float(np.mean(n_neighs)) if n_neighs else None,
                names=names)
    with open(PROC / "meta.json", "w") as f:
        json.dump(meta, f)

    # stratified-ish random split 70 / 10 / 20
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_acc)
    n_train = int(0.7 * n_acc)
    n_val = int(0.1 * n_acc)
    splits = dict(train=perm[:n_train].tolist(),
                  val=perm[n_train:n_train + n_val].tolist(),
                  test=perm[n_train + n_val:].tolist())
    with open(SPLITS / "splits.json", "w") as f:
        json.dump(splits, f)
    print(f"[preprocess] accepted {n_acc}/{len(files)}; rejected={reasons}; "
          f"splits train/val/test = {len(splits['train'])}/{len(splits['val'])}/{len(splits['test'])}; "
          f"total {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
