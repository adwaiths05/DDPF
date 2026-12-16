import os
import sys
import random
import numpy as np
import torch
import multiprocessing as _mp
import subprocess
from collections import deque
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist
from scipy.ndimage import maximum_filter
from sklearn.metrics import r2_score, explained_variance_score
from scipy.stats import pearsonr

import config as cfg

def install_package(package):
    if _mp.current_process().name != 'MainProcess':
        return
    try:
        __import__(package)
    except ImportError:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package, "-q"])

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def compute_sigmas(points, min_sigma=2.0, max_sigma=8.0, sigma_scale=0.3):
    if len(points) == 0:
        return np.array([], dtype=np.float32)
    if len(points) == 1:
        return np.array([6.0], dtype=np.float32)

    tree = KDTree(points)
    k = min(4, len(points))
    distances, _ = tree.query(points, k=k)

    if distances.ndim == 1:
        nearest_mean = np.full((len(points),), 6.0, dtype=np.float32)
    else:
        nearest_mean = distances[:, 1:].mean(axis=1)

    sigmas = nearest_mean * sigma_scale
    sigmas = np.clip(sigmas, min_sigma, max_sigma).astype(np.float32)
    return sigmas


def localization_geometry(target_scale=None):
    """Return localization-map parameters in its own pixel coordinate system."""
    scale = int(cfg.LOCALIZATION_TARGET_SCALE if target_scale is None else target_scale)
    return {
        "scale": scale,
        "min_sigma": cfg.HEATMAP_MIN_SIGMA * scale,
        "max_sigma": cfg.HEATMAP_MAX_SIGMA * scale,
        "sigma_scale": cfg.HEATMAP_SIGMA_SCALE,
        "min_distance": max(1, int(round(cfg.MIN_DISTANCE * scale))),
        "border_mask": int(round(cfg.BORDER_MASK * scale)),
    }


def _valid_points(points, width, height):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2) if len(points) else np.empty((0, 2), dtype=np.float32)
    return points[(points[:, 0] >= 0) & (points[:, 0] < width) & (points[:, 1] >= 0) & (points[:, 1] < height)]


def generate_density_map(image_shape, points, min_sigma=2.0, max_sigma=8.0, sigma_scale=0.3, scale=1.0):
    """Generate mass-normalised, sub-pixel Gaussian density targets.

    Each in-bounds annotation contributes exactly ``scale`` mass, including
    near image borders where the Gaussian is truncated.
    """
    h, w = image_shape[:2]
    density = np.zeros((h, w), dtype=np.float32)
    points = _valid_points(points, w, h)

    if len(points) == 0:
        return density

    sigmas = compute_sigmas(points, min_sigma=min_sigma, max_sigma=max_sigma, sigma_scale=sigma_scale)

    for (x, y), sigma in zip(points, sigmas):
        x_int, y_int = int(np.rint(x)), int(np.rint(y))

        radius = int(np.ceil(3 * sigma))
        x1, y1 = max(0, x_int - radius), max(0, y_int - radius)
        x2, y2 = min(w, x_int + radius + 1), min(h, y_int + radius + 1)

        if x1 >= w or y1 >= h or x2 <= 0 or y2 <= 0:
            continue

        X, Y = np.meshgrid(np.arange(x1, x2), np.arange(y1, y2))
        g = np.exp(-((X - x)**2 + (Y - y)**2) / (2 * sigma**2))

        g_sum = g.sum()
        if g_sum > 0:
            g = g / g_sum

        density[y1:y2, x1:x2] += g

    return density * scale

def generate_heatmap(image_shape, points, min_sigma=2.0, max_sigma=8.0, sigma_scale=0.3):
    h, w = image_shape[:2]
    heatmap = np.zeros((h, w), dtype=np.float32)
    points = _valid_points(points, w, h)

    if len(points) == 0:
        return heatmap

    sigmas = compute_sigmas(points, min_sigma=min_sigma, max_sigma=max_sigma, sigma_scale=sigma_scale)

    for (x, y), sigma in zip(points, sigmas):
        x_int, y_int = int(round(x)), int(round(y))

        radius = int(np.ceil(3 * sigma))
        x1, y1 = max(0, x_int - radius), max(0, y_int - radius)
        x2, y2 = min(w, x_int + radius + 1), min(h, y_int + radius + 1)

        if x1 >= w or y1 >= h or x2 <= 0 or y2 <= 0:
            continue

        X, Y = np.meshgrid(np.arange(x1, x2), np.arange(y1, y2))
        g = np.exp(-((X - x)**2 + (Y - y)**2) / (2 * sigma**2))

        heatmap[y1:y2, x1:x2] = np.maximum(heatmap[y1:y2, x1:x2], g)
        # Focal loss uses exact unit-valued cells as positives. Fractional
        # annotations otherwise peak below one, causing every pixel to be
        # classified as background and driving the localisation head to zero.
        if 0 <= x_int < w and 0 <= y_int < h:
            heatmap[y_int, x_int] = 1.0

    return heatmap


def generate_offset_map(image_shape, points):
    """Create signed residual targets around nearest pixel centres.

    If centres collide, the representative with the smallest residual is used.
    Collisions are reported by :func:`generate_localization_targets` rather
    than being silently overwritten by input order.
    """
    h, w = image_shape[:2]
    offset = np.zeros((2, h, w), dtype=np.float32)
    mask = np.zeros((1, h, w), dtype=np.float32)

    residual_norm = np.full((h, w), np.inf, dtype=np.float32)
    for x, y in points:
        ix, iy = int(np.rint(x)), int(np.rint(y))
        if 0 <= ix < w and 0 <= iy < h:
            dx = x - ix
            dy = y - iy
            norm = dx * dx + dy * dy
            if norm < residual_norm[iy, ix]:
                offset[0, iy, ix] = dx
                offset[1, iy, ix] = dy
                mask[0, iy, ix] = 1.0
                residual_norm[iy, ix] = norm

    return offset, mask


def generate_center_map(image_shape, points):
    h, w = image_shape[:2]
    centers = np.zeros((h, w), dtype=np.float32)
    for x, y in points:
        ix, iy = int(np.rint(x)), int(np.rint(y))
        if 0 <= ix < w and 0 <= iy < h:
            centers[iy, ix] = 1.0
    return centers

def count_rounded_center_collisions(points):
    if len(points) == 0:
        return 0
    centers = [(int(np.rint(x)), int(np.rint(y))) for x, y in points]
    return len(centers) - len(set(centers))


def generate_localization_targets(image_shape, points, target_scale=1,
                                  min_sigma=2.0, max_sigma=8.0, sigma_scale=0.3):
    """Generate aligned heatmap/centre/offset targets without hidden collisions.

    ``target_scale=2`` is the collision-resolution experiment: labels and the
    V2 localization branch are both at twice the density-map resolution.
    Remaining same-cell instances are retained in the Gaussian supervision and
    exposed in ``info`` because a single offset vector cannot encode two heads.
    """
    if target_scale < 1 or int(target_scale) != target_scale:
        raise ValueError("target_scale must be a positive integer")
    h, w = image_shape[:2]
    target_shape = (h * int(target_scale), w * int(target_scale))
    scaled = np.asarray(points, dtype=np.float32).reshape(-1, 2) * float(target_scale) if len(points) else np.empty((0, 2), dtype=np.float32)
    scaled = _valid_points(scaled, target_shape[1], target_shape[0])
    heatmap = generate_heatmap(target_shape, scaled, min_sigma, max_sigma, sigma_scale)
    center = generate_center_map(target_shape, scaled)
    offset, mask = generate_offset_map(target_shape, scaled)
    collisions = count_rounded_center_collisions(scaled)
    return heatmap, center, offset, mask, {
        "target_points": scaled,
        "input_points": len(points),
        "represented_cells": int(mask.sum()),
        "collisions": int(collisions),
        "target_scale": int(target_scale),
    }

def count_from_density(density_map):
    return float(density_map.sum())

def reconstruct_point(x, y, offset_map=None):
    """Reconstruct a sub-pixel point from a heatmap cell and signed offsets."""
    if offset_map is None:
        return float(x), float(y)
    return float(x + offset_map[0, y, x]), float(y + offset_map[1, y, x])


def extract_points(heatmap, offset_map=None, threshold=None, min_distance=5, border_mask=0):
    if torch.is_tensor(heatmap):
        heatmap = heatmap.detach().float().cpu().numpy()
        
    threshold = cfg.ACTIVE_PEAK_THRESHOLD if threshold is None else threshold
    heatmap = heatmap.squeeze().copy()
    
    if border_mask > 0:
        heatmap[:border_mask, :] = 0
        heatmap[-border_mask:, :] = 0
        heatmap[:, :border_mask] = 0
        heatmap[:, -border_mask:] = 0

    local_max = maximum_filter(heatmap, size=min_distance)
    peaks = (heatmap == local_max)
    peaks &= (heatmap > threshold)

    ys, xs = np.where(peaks)
    
    points = []
    for x, y in zip(xs, ys):
        if offset_map is not None:
            px, py = reconstruct_point(x, y, offset_map)
            
            if 0 <= px < heatmap.shape[1] and 0 <= py < heatmap.shape[0]:
                points.append((px, py))
        else:
            points.append((x, y))

    return points

def upscale_points(points, input_size=cfg.OUTPUT_SIZE, original_size=cfg.IMAGE_SIZE):
    scale = original_size / input_size
    output = [(x * scale, y * scale) for x, y in points]
    return output

def set_active_checkpoint_threshold(checkpoint):
    cfg.ACTIVE_PEAK_THRESHOLD = float(checkpoint.get("best_conf_threshold", cfg.PEAK_THRESHOLD))
    print(f"[Inference] Active peak threshold: {cfg.ACTIVE_PEAK_THRESHOLD:.2f}")

def predict_count(density_map):
    if torch.is_tensor(density_map):
        return density_map.sum().item()
    return density_map.sum()

def localization_metrics_adaptive(pred_points, gt_points, gt_sigmas):
    if len(pred_points) == 0 and len(gt_points) == 0:
        return 0, 0, 0
    if len(pred_points) == 0 or len(gt_points) == 0:
        return 0, len(pred_points), len(gt_points)

    pred = np.asarray(pred_points)
    gt = np.asarray(gt_points)
    D = cdist(pred, gt)

    radii = np.maximum(4.0, 1.5 * gt_sigmas)
    rows, cols = np.where(D <= radii[None, :])
    if len(rows) == 0:
        return 0, len(pred), len(gt)

    order = np.argsort(D[rows, cols], kind="mergesort")
    matched_pred = set()
    matched_gt = set()
    for idx in order:
        p = int(rows[idx])
        g = int(cols[idx])
        if p in matched_pred or g in matched_gt:
            continue
        matched_pred.add(p)
        matched_gt.add(g)

    TP = len(matched_pred)
    FP = len(pred) - TP
    FN = len(gt) - TP

    return TP, FP, FN


def localization_metrics_maximum(pred_points, gt_points, gt_sigmas):
    """Maximum-cardinality one-to-one matching under the V1 adaptive radius.

    This is a deterministic augmenting-path bipartite matcher.  It is provided
    alongside, rather than in place of, the historical greedy metric.
    """
    if len(pred_points) == 0 and len(gt_points) == 0:
        return 0, 0, 0
    if len(pred_points) == 0 or len(gt_points) == 0:
        return 0, len(pred_points), len(gt_points)
    distances = cdist(np.asarray(pred_points), np.asarray(gt_points))
    radii = np.maximum(4.0, 1.5 * np.asarray(gt_sigmas))
    graph = [np.where(distances[p] <= radii)[0].tolist() for p in range(len(pred_points))]
    # Short edges first makes output stable without affecting cardinality.
    for p, neighbours in enumerate(graph):
        neighbours.sort(key=lambda g: distances[p, g])
    assigned_gt = [-1] * len(gt_points)

    def augment(pred_idx, seen):
        for gt_idx in graph[pred_idx]:
            if seen[gt_idx]:
                continue
            seen[gt_idx] = True
            if assigned_gt[gt_idx] == -1 or augment(assigned_gt[gt_idx], seen):
                assigned_gt[gt_idx] = pred_idx
                return True
        return False

    matches = sum(augment(p, [False] * len(gt_points)) for p in range(len(pred_points)))
    return matches, len(pred_points) - matches, len(gt_points) - matches


def localization_metrics(pred_points, gt_points, gt_sigmas, method=None):
    method = method or cfg.LOCALIZATION_MATCHING
    if method == "greedy":
        return localization_metrics_adaptive(pred_points, gt_points, gt_sigmas)
    if method == "maximum":
        return localization_metrics_maximum(pred_points, gt_points, gt_sigmas)
    raise ValueError(f"Unknown localization matching method: {method}")

def regression_metrics_from_arrays(gt_counts, pred_counts):
    gt_counts = np.asarray(gt_counts, dtype=float)
    pred_counts = np.asarray(pred_counts, dtype=float)
    errors = pred_counts - gt_counts
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    r2 = float(r2_score(gt_counts, pred_counts)) if len(gt_counts) > 1 else 0.0
    pearson_val, _ = pearsonr(gt_counts, pred_counts) if len(gt_counts) > 1 else (0.0, 0.0)
    return {"MAE": mae, "RMSE": rmse, "R2": float(r2), "Pearson": float(pearson_val)}
