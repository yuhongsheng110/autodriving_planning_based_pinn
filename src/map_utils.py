"""Argoverse 1.1 vector map utilities: parsing, lane graph, route extraction, BEV rasterization.

The HD map XML is the OSM-like ``ArgoverseVectorMap`` format where each lane is
a ``<way lane_id="...">`` referencing ``<node>`` coordinates, with tags for
successor/predecessor/lane-neighbour/turn direction/traffic control.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

# --------------------------------------------------------------------------- #
# BEV grid definition (ego-centric: x forward, y left)
# --------------------------------------------------------------------------- #
BEV_X_MIN, BEV_X_MAX = -16.0, 48.0
BEV_Y_MIN, BEV_Y_MAX = -32.0, 32.0
BEV_RES = 0.5
BEV_W = int(round((BEV_X_MAX - BEV_X_MIN) / BEV_RES))   # 128
BEV_H = int(round((BEV_Y_MAX - BEV_Y_MIN) / BEV_RES))   # 128
LANE_HALF_WIDTH = 1.75
ROUTE_SPACING = 1.5
ROUTE_POINTS = 40


def world_to_px(xy):
    """Ego-frame metric coords -> (ix, iy) pixel indices (float)."""
    ix = (np.asarray(xy)[..., 0] - BEV_X_MIN) / BEV_RES - 0.5
    iy = (np.asarray(xy)[..., 1] - BEV_Y_MIN) / BEV_RES - 0.5
    return ix, iy


def px_to_world(ix, iy):
    x = BEV_X_MIN + (ix + 0.5) * BEV_RES
    y = BEV_Y_MIN + (iy + 0.5) * BEV_RES
    return x, y


# --------------------------------------------------------------------------- #
# Vector map parsing
# --------------------------------------------------------------------------- #
def parse_vector_map(xml_path):
    import xml.etree.ElementTree as ET
    root = ET.parse(xml_path).getroot()
    nodes = {}
    for nd in root.findall("node"):
        nodes[int(nd.get("id"))] = (float(nd.get("x")), float(nd.get("y")))
    lanes = {}
    for way in root.findall("way"):
        lane_id = int(way.get("lane_id"))
        refs = [int(n.get("ref")) for n in way.findall("nd")]
        pts = np.array([nodes[r] for r in refs], dtype=np.float64)
        entry = dict(id=lane_id, pts=pts, successors=[], predecessors=[],
                     l_neighbor=None, r_neighbor=None,
                     turn_direction="NONE", is_intersection=False,
                     traffic_control=False)
        for tag in way.findall("tag"):
            k, v = tag.get("k"), tag.get("v")
            if k == "successor":
                entry["successors"].append(int(v))
            elif k == "predecessor":
                entry["predecessors"].append(int(v))
            elif k == "l_neighbor_id":
                entry["l_neighbor"] = None if v == "None" else int(v)
            elif k == "r_neighbor_id":
                entry["r_neighbor"] = None if v == "None" else int(v)
            elif k == "turn_direction":
                entry["turn_direction"] = v
            elif k == "is_intersection":
                entry["is_intersection"] = (v == "True")
            elif k == "has_traffic_control":
                entry["traffic_control"] = (v == "True")
        lanes[lane_id] = entry
    return lanes


def resample_polyline(pts, step=0.5):
    """Resample a polyline with ~constant arc-length spacing; return pts, tangents."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 2:
        return pts.copy(), np.array([[1.0, 0.0]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-6])
    pts = pts[keep]
    if len(pts) < 2:
        return pts.copy(), np.array([[1.0, 0.0]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    n = max(int(np.ceil(total / step)), 1)
    s = np.linspace(0.0, total, n + 1)
    out = np.stack([np.interp(s, cum, pts[:, 0]),
                    np.interp(s, cum, pts[:, 1])], axis=1)
    tang = np.gradient(out, axis=0)
    tang /= (np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9)
    return out, tang


def resample_fixed(pts, spacing=ROUTE_SPACING, n=ROUTE_POINTS):
    """Resample polyline to n points at fixed spacing; returns (pts, mask)."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 2:
        out = np.repeat(pts[:1], n, axis=0)
        return out, np.zeros(n, dtype=bool)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-6])
    pts = pts[keep]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    s = np.arange(n, dtype=np.float64) * spacing
    mask = s <= total + 1e-6
    s_clip = np.minimum(s, total)
    out = np.stack([np.interp(s_clip, cum, pts[:, 0]),
                    np.interp(s_clip, cum, pts[:, 1])], axis=1)
    # extrapolate beyond the end along the final tangent (for continuity in input features)
    if not mask.all():
        tan = pts[-1] - pts[-2]
        tan = tan / (np.linalg.norm(tan) + 1e-9)
        extra = (s - total)[~mask][:, None] * tan[None, :]
        out[~mask] = pts[-1][None, :] + extra
    return out, mask


class MapIndex:
    """Spatially indexed lane graph for one city map."""

    def __init__(self, lanes: dict):
        self.lanes = {}
        dense_pts, dense_tan, dense_lane = [], [], []
        for lid, lane in lanes.items():
            dense, tang = resample_polyline(lane["pts"], step=0.5)
            entry = dict(lane)
            entry["dense"] = dense
            entry["tang"] = tang
            self.lanes[lid] = entry
            dense_pts.append(dense)
            dense_tan.append(tang)
            dense_lane.append(np.full(len(dense), lid, dtype=np.int64))
        self.dense_pts = np.concatenate(dense_pts, axis=0)
        self.dense_tan = np.concatenate(dense_tan, axis=0)
        self.dense_lane = np.concatenate(dense_lane, axis=0)
        self.tree = cKDTree(self.dense_pts)

    # ------------------------------------------------------------------ #
    def lanes_near(self, xy, radius):
        idx = self.tree.query_ball_point(np.asarray(xy, dtype=np.float64), r=radius)
        if len(idx) == 0:
            return []
        return np.unique(self.dense_lane[idx]).tolist()

    # ------------------------------------------------------------------ #
    def extract_route(self, ego_pos, fut_global,
                      match_dist=3.5, min_cos=0.2, min_match_frac=0.7,
                      target_len=60.0):
        """Map-match the expert future trajectory to lane centerlines and build
        a route polyline beginning at the ego position.

        The route starts on the lane matched to the earliest future point and
        then follows the lane *successor* graph, preferring successors that are
        also matched by the expert trajectory.  This avoids stitching together
        overlapping/parallel lanes in the wrong order.

        Returns None if the trajectory does not follow the lane graph
        (fraction of matched future points below ``min_match_frac``).
        """
        fut_global = np.asarray(fut_global, dtype=np.float64)
        d, idx = self.tree.query(fut_global)
        lane_at = self.dense_lane[idx]
        travel = np.gradient(fut_global, axis=0)
        travel /= (np.linalg.norm(travel, axis=1, keepdims=True) + 1e-9)
        cosang = (self.dense_tan[idx] * travel).sum(axis=1)
        valid = (d <= match_dist) & (cosang > min_cos)
        match_frac = float(valid.mean())
        if match_frac < min_match_frac:
            return None

        matched_order, counts = [], {}
        for k in range(len(fut_global)):
            if not valid[k]:
                continue
            lid = int(lane_at[k])
            counts[lid] = counts.get(lid, 0) + 1
            if lid not in matched_order:
                matched_order.append(lid)
        if not matched_order:
            return None

        def piece_len(p):
            return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))

        first = matched_order[0]
        dense0 = self.lanes[first]["dense"]
        start = int(np.argmin(np.linalg.norm(dense0 - ego_pos, axis=1)))
        piece0 = dense0[start:] if len(dense0) - start >= 2 else dense0
        seq = [first]
        pieces = [piece0]
        route_len = piece_len(piece0)
        visited = {first}

        while route_len < target_len:
            succs = [s for s in self.lanes[seq[-1]]["successors"]
                     if s in self.lanes and s not in visited]
            if not succs:
                break
            end_pt = pieces[-1][-1]
            best = min(succs, key=lambda s: (-counts.get(s, 0), float(
                np.linalg.norm(self.lanes[s]["dense"][0] - end_pt))))
            seq.append(best)
            visited.add(best)
            piece = self.lanes[best]["dense"]
            pieces.append(piece)
            route_len += piece_len(piece)

        route_raw = np.vstack([np.asarray(ego_pos, dtype=np.float64)[None], *pieces])
        route_pts, route_mask = resample_fixed(route_raw, ROUTE_SPACING, ROUTE_POINTS)
        total_len = float(np.sum(np.linalg.norm(np.diff(route_raw, axis=0), axis=1)))
        return dict(route_pts=route_pts, route_mask=route_mask, lane_seq=seq,
                    match_frac=match_frac, route_len=total_len,
                    n_matched_lanes=len(matched_order))


# --------------------------------------------------------------------------- #
# Rasterization helpers
# --------------------------------------------------------------------------- #
def rasterize_polyline_mask(pts, thick_radius=0.0):
    """Rasterize ego-frame points on the BEV grid (binary mask)."""
    mask = np.zeros((BEV_H, BEV_W), dtype=bool)
    if len(pts) == 0:
        return mask
    ix, iy = world_to_px(pts)
    ix = np.round(ix).astype(np.int64)
    iy = np.round(iy).astype(np.int64)
    ok = (ix >= 0) & (ix < BEV_W) & (iy >= 0) & (iy < BEV_H)
    mask[iy[ok], ix[ok]] = True
    return mask


def distance_field(mask):
    """Distance (meters) of every pixel to the nearest True pixel of ``mask``."""
    if not mask.any():
        return np.full(mask.shape, 1e3, dtype=np.float32)
    dist = distance_transform_edt(~mask, sampling=BEV_RES)
    return dist.astype(np.float32)


def rasterize_boxes(boxes, L=4.5, W=1.9):
    """Rasterize oriented boxes (n, 3) = [x, y, heading] on the BEV grid."""
    grid = np.zeros((BEV_H, BEV_W), dtype=bool)
    if len(boxes) == 0:
        return grid
    r = float(np.hypot(L / 2, W / 2))
    for x, y, h in np.asarray(boxes, dtype=np.float64):
        ix0 = max(int(np.floor((x - r - BEV_X_MIN) / BEV_RES)), 0)
        ix1 = min(int(np.ceil((x + r - BEV_X_MIN) / BEV_RES)) + 1, BEV_W)
        iy0 = max(int(np.floor((y - r - BEV_Y_MIN) / BEV_RES)), 0)
        iy1 = min(int(np.ceil((y + r - BEV_Y_MIN) / BEV_RES)) + 1, BEV_H)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        xs = BEV_X_MIN + (np.arange(ix0, ix1) + 0.5) * BEV_RES - x
        ys = BEV_Y_MIN + (np.arange(iy0, iy1) + 0.5) * BEV_RES - y
        XX, YY = np.meshgrid(xs, ys)
        xr = XX * np.cos(h) + YY * np.sin(h)
        yr = -XX * np.sin(h) + YY * np.cos(h)
        inside = (np.abs(xr) <= L / 2) & (np.abs(yr) <= W / 2)
        grid[iy0:iy1, ix0:ix1] |= inside
    return grid


# --------------------------------------------------------------------------- #
# Scenario-level BEV feature construction (ego frame)
# --------------------------------------------------------------------------- #
BEV_CHANNELS = [
    "route_corridor",     # 0: route lanes buffered 1.75 m
    "route_centerline",   # 1: route centerline
    "other_lanes",        # 2: other lane corridors buffered 1.75 m
    "agents_now",         # 3: neighbour boxes at t = 0
    "agents_cv_future",   # 4: neighbour constant-velocity boxes over horizon
    "route_sdf",          # 5: signed distance to route corridor (quantized)
]
BEV_C = len(BEV_CHANNELS)


def build_bev_features(map_index: MapIndex, ego_pos_global, ego_psi,
                       route_pts_ego, route_lane_ids,
                       agent_boxes_now_ego, agent_boxes_cv_ego):
    """Return uint8 (C, H, W) BEV tensor in ego frame.

    Parameters
    ----------
    ego_pos_global : (2,) ego position in city coordinates
    ego_psi : float, ego heading in city coordinates
    route_pts_ego : (R, 2) route polyline in ego frame
    route_lane_ids : list[int] lane ids belonging to the route
    agent_boxes_now_ego : (n, 3) [x, y, heading] in ego frame at t=0
    agent_boxes_cv_ego : (n_t, 3) stacked CV-predicted boxes in ego frame
    """
    out = np.zeros((BEV_C, BEV_H, BEV_W), dtype=np.uint8)

    route_mask = rasterize_polyline_mask(route_pts_ego)
    route_dist = distance_field(route_mask)

    c, s = np.cos(ego_psi), np.sin(ego_psi)

    def to_ego(pts):
        rel = pts - np.asarray(ego_pos_global)[None]
        return np.stack([c * rel[:, 0] + s * rel[:, 1],
                         -s * rel[:, 0] + c * rel[:, 1]], axis=1)

    def in_bev(pe):
        return ((pe[:, 0] >= BEV_X_MIN - 3) & (pe[:, 0] <= BEV_X_MAX + 3) &
                (pe[:, 1] >= BEV_Y_MIN - 3) & (pe[:, 1] <= BEV_Y_MAX + 3))

    # adjacent same-direction lanes from the lane graph (allows lane changes)
    adj_ids = set()
    for lid in route_lane_ids:
        lane = map_index.lanes.get(lid)
        if lane is None:
            continue
        for nb in (lane.get("l_neighbor"), lane.get("r_neighbor")):
            if nb is not None and nb in map_index.lanes and nb not in route_lane_ids:
                adj_ids.add(nb)
    adj_pts = []
    for lid in adj_ids:
        pe = to_ego(map_index.lanes[lid]["dense"])
        pe = pe[in_bev(pe)]
        if len(pe):
            adj_pts.append(pe)

    if adj_pts:
        adj_mask = rasterize_polyline_mask(np.vstack(adj_pts))
        drivable_dist = distance_field(route_mask | adj_mask)
    else:
        drivable_dist = route_dist
    out[0] = (drivable_dist <= LANE_HALF_WIDTH).astype(np.uint8)
    out[1] = (route_dist <= 0.35).astype(np.uint8)

    # other lanes near the ego (exclude route and adjacent lanes)
    near = map_index.lanes_near(ego_pos_global, radius=80.0)
    other_pts = []
    for lid in near:
        if lid in route_lane_ids or lid in adj_ids:
            continue
        pe = to_ego(map_index.lanes[lid]["dense"])
        pe = pe[in_bev(pe)]
        if len(pe):
            other_pts.append(pe)
    if other_pts:
        other_mask = rasterize_polyline_mask(np.vstack(other_pts))
        out[2] = (distance_field(other_mask) <= LANE_HALF_WIDTH).astype(np.uint8)
    else:
        out[2] = 0

    out[3] = rasterize_boxes(agent_boxes_now_ego).astype(np.uint8)
    out[4] = rasterize_boxes(agent_boxes_cv_ego).astype(np.uint8)

    # signed distance field: positive inside the drivable corridor (meters, clip +/-4)
    sdf = np.clip(LANE_HALF_WIDTH - drivable_dist, -4.0, 4.0)
    q = np.clip(np.round((0.5 + sdf / 8.0) * 255.0), 0, 255).astype(np.uint8)
    out[5] = q
    return out


def load_map_index(xml_path, cache_path=None):
    cache_path = Path(cache_path) if cache_path else None
    if cache_path and cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    lanes = parse_vector_map(xml_path)
    idx = MapIndex(lanes)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(idx, f, protocol=pickle.HIGHEST_PROTOCOL)
    return idx
