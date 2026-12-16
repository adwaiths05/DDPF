import os
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

from scipy.ndimage import maximum_filter
import config as cfg
from utils import (extract_points, compute_sigmas, localization_metrics,
                   localization_metrics_maximum, localization_geometry,
                   reconstruct_point, r2_score, explained_variance_score, pearsonr)

def apply_offset_flip_correction(offset, mode):
    if mode == "hflip":
        offset = offset.clone()
        offset[:, 0] = -offset[:, 0]
    elif mode == "vflip":
        offset = offset.clone()
        offset[:, 1] = -offset[:, 1]
    return offset

def _tile_starts(length, tile_size, stride):
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size, stride))
    if not starts or starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def _tile_weights_1d(starts, tile_size, device):
    weights = []
    for idx, s in enumerate(starts):
        w = torch.ones(tile_size, dtype=torch.float32, device=device)
        if idx > 0:
            overlap = (starts[idx - 1] + tile_size) - s
            ramp_len = min(overlap, tile_size // 2)
            if ramp_len > 0:
                t = (torch.arange(ramp_len, dtype=torch.float32, device=device) + 0.5) / float(ramp_len)
                w[:ramp_len] *= 0.5 * (1.0 - torch.cos(torch.pi * t))
        if idx + 1 < len(starts):
            overlap = (s + tile_size) - starts[idx + 1]
            ramp_len = min(overlap, tile_size // 2)
            if ramp_len > 0:
                t = (torch.arange(ramp_len, dtype=torch.float32, device=device) + 0.5) / float(ramp_len)
                w[-ramp_len:] *= 0.5 * (1.0 + torch.cos(torch.pi * t))
        weights.append(w)
    return weights


@torch.no_grad()
def _predict_single_orientation(model, images, device, amp_dtype, tile_size=None, stride=None, tile_batch_size=1):
    tile_size = int(cfg.IMAGE_SIZE if tile_size is None else tile_size)
    stride = int(getattr(cfg, "TILE_STRIDE", tile_size // 2) if stride is None else stride)
    bsz, _, h, w = images.shape

    if h <= tile_size and w <= tile_size:
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == 'cuda')):
            out = model(images)
        density = out["density"].float()
        heatmap_logits = out["heatmap_logits"].float()
        heatmap = torch.sigmoid(heatmap_logits)
        offset = out["offset"].float()
        return {"density": density, "heatmap": heatmap, "heatmap_logits": heatmap_logits, "offset": offset}

    y_starts = _tile_starts(h, tile_size, stride)
    x_starts = _tile_starts(w, tile_size, stride)
    wy_list = _tile_weights_1d(y_starts, tile_size, device)
    wx_list = _tile_weights_1d(x_starts, tile_size, device)

    loc_scale = int(getattr(model, "localization_target_scale", cfg.LOCALIZATION_TARGET_SCALE))
    if loc_scale != 1:
        wy_loc_list = _tile_weights_1d([y * loc_scale for y in y_starts], tile_size * loc_scale, device)
        wx_loc_list = _tile_weights_1d([x * loc_scale for x in x_starts], tile_size * loc_scale, device)
    else:
        wy_loc_list, wx_loc_list = wy_list, wx_list

    out_scale = cfg.OUTPUT_SIZE / cfg.IMAGE_SIZE
    out_h, out_w = int(round(h * out_scale)), int(round(w * out_scale))
    loc_h, loc_w = out_h * loc_scale, out_w * loc_scale

    den_acc = torch.zeros((bsz, 1, out_h, out_w), dtype=torch.float32, device=device)
    den_w_acc = torch.zeros((1, 1, out_h, out_w), dtype=torch.float32, device=device)
    heat_acc = torch.zeros((bsz, 1, loc_h, loc_w), dtype=torch.float32, device=device)
    off_acc = torch.zeros((bsz, 2, loc_h, loc_w), dtype=torch.float32, device=device)
    loc_w_acc = torch.zeros((1, 1, loc_h, loc_w), dtype=torch.float32, device=device)

    coords = []
    for yi, y0 in enumerate(y_starts):
        for xi, x0 in enumerate(x_starts):
            w_den = (wy_list[yi][:, None] * wx_list[xi][None, :]).view(1, 1, tile_size, tile_size)
            w_loc = (wy_loc_list[yi][:, None] * wx_loc_list[xi][None, :]).view(1, 1, tile_size * loc_scale, tile_size * loc_scale)
            coords.append((y0, x0, w_den, w_loc))

    for b_idx in range(bsz):
        img_single = images[b_idx:b_idx + 1]
        for start in range(0, len(coords), tile_batch_size):
            chunk = coords[start:start + tile_batch_size]
            tile_batch = torch.cat([
                img_single[:, :, y0:y0 + tile_size, x0:x0 + tile_size]
                for y0, x0, _, _ in chunk
            ], dim=0)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == 'cuda')):
                out = model(tile_batch)
            d_tiles = out["density"].float()
            h_tiles = torch.sigmoid(out["heatmap_logits"].float())
            o_tiles = out["offset"].float()

            for idx_in_chunk, (y0, x0, w_den, w_loc) in enumerate(chunk):
                oy0 = int(round(y0 * out_scale))
                ox0 = int(round(x0 * out_scale))
                th, tw = d_tiles.shape[-2:]
                den_acc[b_idx:b_idx + 1, :, oy0:oy0 + th, ox0:ox0 + tw] += d_tiles[idx_in_chunk:idx_in_chunk + 1] * w_den
                if b_idx == 0:
                    den_w_acc[:, :, oy0:oy0 + th, ox0:ox0 + tw] += w_den

                ly0, lx0 = oy0 * loc_scale, ox0 * loc_scale
                lh, lw = h_tiles.shape[-2:]
                heat_acc[b_idx:b_idx + 1, :, ly0:ly0 + lh, lx0:lx0 + lw] += h_tiles[idx_in_chunk:idx_in_chunk + 1] * w_loc
                off_acc[b_idx:b_idx + 1, :, ly0:ly0 + lh, lx0:lx0 + lw] += o_tiles[idx_in_chunk:idx_in_chunk + 1] * w_loc
                if b_idx == 0:
                    loc_w_acc[:, :, ly0:ly0 + lh, lx0:lx0 + lw] += w_loc

    density = den_acc / den_w_acc.clamp_min(1e-6)
    heatmap = heat_acc / loc_w_acc.clamp_min(1e-6)
    offset = off_acc / loc_w_acc.clamp_min(1e-6)
    heatmap_logits = torch.logit(heatmap.clamp(1e-5, 1.0 - 1e-5))
    return {"density": density, "heatmap": heatmap, "heatmap_logits": heatmap_logits, "offset": offset}


@torch.no_grad()
def predict_scene(model, images, device, amp_dtype, tile_size=None, stride=None, use_tta=False):
    pred_orig = _predict_single_orientation(model, images, device, amp_dtype, tile_size=tile_size, stride=stride)
    if not use_tta:
        return pred_orig

    pred_flip = _predict_single_orientation(model, torch.flip(images, dims=[3]), device, amp_dtype, tile_size=tile_size, stride=stride)
    d_flip = torch.flip(pred_flip["density"], dims=[3])
    h_flip = torch.flip(pred_flip["heatmap"], dims=[3])
    o_flip = apply_offset_flip_correction(torch.flip(pred_flip["offset"], dims=[3]), "hflip")

    density = 0.5 * (pred_orig["density"] + d_flip)
    heatmap = 0.5 * (pred_orig["heatmap"] + h_flip)
    offset = 0.5 * (pred_orig["offset"] + o_flip)
    heatmap_logits = torch.logit(heatmap.clamp(1e-5, 1.0 - 1e-5))
    return {"density": density, "heatmap": heatmap, "heatmap_logits": heatmap_logits, "offset": offset}


@torch.no_grad()
def run_tta_forward(model, images, device, amp_dtype):
    pred = predict_scene(model, images, device, amp_dtype, use_tta=True)
    return pred["density"], pred["heatmap"], pred["offset"].cpu().numpy()

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    loc_geometry = localization_geometry()
    running_loss = running_density = running_heatmap = running_count_l = running_count_abs = running_consistency = running_offset = running_loss_pred_count = running_loss_gt_count = 0.0

    all_gt_counts = []
    all_pred_counts = []
    all_density_mean = []
    all_density_max = []
    all_density_ratio = []

    cached_heats = []
    cached_offsets = []
    cached_gt_pts = []

    amp_dtype = torch.bfloat16 if (device.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16
    use_tta = bool(getattr(cfg, "USE_TTA_FOR_VAL", False))

    for batch in tqdm(loader, desc="Validating", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        densities = batch["density"].to(device, non_blocking=True)
        counts = batch["count"].to(device, non_blocking=True)
        heatmaps = batch["heatmap"].to(device, non_blocking=True)
        centers = batch["center"].to(device, non_blocking=True)
        offsets = batch["offset"].to(device, non_blocking=True)
        offset_masks = batch["offset_mask"].to(device, non_blocking=True)

        outputs = predict_scene(model, images, device, amp_dtype, use_tta=use_tta)
        loss_dict = criterion(outputs, densities, heatmaps, centers, offsets, offset_masks, counts)
        loss = loss_dict["loss"]

        running_loss += loss.item()
        running_density += loss_dict["density_loss"].item()
        running_heatmap += loss_dict["heatmap_loss"].item()
        running_count_l += loss_dict["count_loss"].item()
        running_count_abs += loss_dict["count_loss_absolute"].item()
        running_loss_pred_count += loss_dict["predicted_count"].item()
        running_loss_gt_count += loss_dict["ground_truth_count"].item()
        running_offset += loss_dict["offset_loss"].item()
        if "consistency_loss" in loss_dict:
            running_consistency += loss_dict["consistency_loss"].item()

        pred_den = outputs["density"].detach()
        pred_cnt = (pred_den.sum(dim=(1, 2, 3)) / cfg.DENSITY_SCALE).cpu().numpy()
        gt_cnt = counts.cpu().numpy()

        all_pred_counts.extend(pred_cnt.tolist())
        all_gt_counts.extend(gt_cnt.tolist())

        heat_prob = outputs["heatmap"]
        heat_np   = heat_prob.cpu().numpy()
        offset_np = outputs["offset"].detach().float().cpu().numpy()

        for i in range(images.size(0)):
            cached_heats.append(heat_np[i, 0])
            cached_offsets.append(offset_np[i])
            
            gt_pts = batch["loc_points"][i].copy() if len(batch["loc_points"][i]) > 0 else np.zeros((0, 2))
            cached_gt_pts.append(gt_pts)
            
            d_map = pred_den[i, 0].cpu().numpy()
            all_density_mean.append(float(d_map.mean()))
            all_density_max.append(float(d_map.max()))
            ratio = float(pred_cnt[i]) / max(float(gt_cnt[i]), 1.0)
            all_density_ratio.append(ratio)

    n_b = max(len(loader), 1)
    pred_arr = np.array(all_pred_counts)
    gt_arr   = np.array(all_gt_counts)
    err_arr  = pred_arr - gt_arr
    count_ratio = np.sum(pred_arr) / max(np.sum(gt_arr), 1.0)

    best_f1 = -1.0
    best_metrics = {}
    metrics_at_fixed_thresh = {}

    min_sweep_thresh = float(min(cfg.PEAK_THRESHOLD_SWEEP))
    cached_candidates = []
    cached_gt_sigmas = []
    for i in range(len(cached_heats)):
        heat = cached_heats[i].squeeze().copy()
        bm = loc_geometry["border_mask"]
        if bm > 0:
            heat[:bm, :] = 0
            heat[-bm:, :] = 0
            heat[:, :bm] = 0
            heat[:, -bm:] = 0
        local_max = maximum_filter(heat, size=loc_geometry["min_distance"])
        ys, xs = np.where((heat == local_max) & (heat > min_sweep_thresh))
        scores = heat[ys, xs]
        off = cached_offsets[i]
        pts_all = []
        keep_scores = []
        h_lim, w_lim = heat.shape[0], heat.shape[1]
        for s, x, y in zip(scores, xs, ys):
            px, py = reconstruct_point(x, y, off)
            if 0 <= px < w_lim and 0 <= py < h_lim:
                pts_all.append((px, py))
                keep_scores.append(float(s))
        cached_candidates.append((np.asarray(keep_scores, dtype=np.float32), np.asarray(pts_all, dtype=np.float32).reshape(-1, 2)))
        gt_pts = cached_gt_pts[i]
        gt_sigmas = compute_sigmas(gt_pts, min_sigma=loc_geometry["min_sigma"], max_sigma=loc_geometry["max_sigma"], sigma_scale=loc_geometry["sigma_scale"]) if len(gt_pts) > 0 else np.zeros(0)
        cached_gt_sigmas.append(gt_sigmas)

    for th in cfg.PEAK_THRESHOLD_SWEEP:
        g_TP = g_FP = g_FN = 0
        all_peaks = []
        for i in range(len(cached_heats)):
            scores_i, pts_i = cached_candidates[i]
            pts = pts_i[scores_i > th] if len(scores_i) > 0 else pts_i
            all_peaks.append(len(pts))
            gt_pts = cached_gt_pts[i]
            if len(pts) > 5000:
                # Early uncalibrated thresholds with thousands of noise peaks cannot win F1; avoid giant cdist allocations.
                tp, fp, fn = 0, len(pts), len(gt_pts)
            else:
                tp, fp, fn = localization_metrics(pts, gt_pts, cached_gt_sigmas[i], cfg.LOCALIZATION_MATCHING)
            g_TP += tp
            g_FP += fp
            g_FN += fn
            
        g_prec = g_TP / (g_TP + g_FP + 1e-8)
        g_rec = g_TP / (g_TP + g_FN + 1e-8)
        g_f1 = 2 * g_prec * g_rec / (g_prec + g_rec + 1e-8)
        
        if abs(th - 0.20) < 1e-5:
            metrics_at_fixed_thresh["f1_0.20"] = float(g_f1)
        elif abs(th - 0.30) < 1e-5:
            metrics_at_fixed_thresh["f1_0.30"] = float(g_f1)
        elif abs(th - 0.40) < 1e-5:
            metrics_at_fixed_thresh["f1_0.40"] = float(g_f1)
        elif abs(th - 0.50) < 1e-5:
            metrics_at_fixed_thresh["f1_0.50"] = float(g_f1)
        
        if g_f1 > best_f1:
            best_f1 = g_f1
            best_metrics = {
                "precision": float(g_prec),
                "recall": float(g_rec),
                "f1": float(g_f1),
                "global_TP": g_TP,
                "global_FP": g_FP,
                "global_FN": g_FN,
                "avg_peaks": float(np.mean(all_peaks)),
                "peak_ratio": float(np.sum(all_peaks)) / max(np.sum(gt_arr), 1.0),
                "best_thresh": th
            }

    r2 = r2_score(gt_arr, pred_arr) if len(gt_arr) > 1 else 0.0
    pearson_val, _ = pearsonr(gt_arr, pred_arr) if len(gt_arr) > 1 else (0.0, 0.0)

    metrics = {
        "loss": running_loss / n_b,
        "density_loss": running_density / n_b,
        "heatmap_loss": running_heatmap / n_b,
        "count_loss": running_count_l / n_b,
        "count_loss_absolute": running_count_abs / n_b,
        "loss_predicted_count": running_loss_pred_count / n_b,
        "loss_ground_truth_count": running_loss_gt_count / n_b,
        "offset_loss": running_offset / n_b,
        "MAE": float(np.mean(np.abs(err_arr))),
        "RMSE": float(np.sqrt(np.mean(err_arr ** 2))),
        "gt_mean": float(gt_arr.mean()),
        "count_ratio": count_ratio,
        "pred_mean": float(pred_arr.mean()),
        "pred_std": float(pred_arr.std()),
        "density_map_mean": float(np.mean(all_density_mean)),
        "density_map_max": float(np.mean(all_density_max)),
        "R2": float(r2),
        "Pearson": float(pearson_val),
        "sample_gt": gt_arr[:8] if len(gt_arr) > 0 else np.array([]),
        "sample_pred": pred_arr[:8] if len(pred_arr) > 0 else np.array([]),
    }
    metrics.update(best_metrics)
    metrics.update(metrics_at_fixed_thresh)
    # Report maximum-cardinality matching at the validation-selected operating
    # point without changing the historical greedy selection by default.
    if best_metrics:
        m_tp = m_fp = m_fn = 0
        for heat, offset, gt_pts in zip(cached_heats, cached_offsets, cached_gt_pts):
            pts = extract_points(heat, offset_map=offset, threshold=best_metrics["best_thresh"],
                                 min_distance=loc_geometry["min_distance"], border_mask=loc_geometry["border_mask"])
            sigmas = compute_sigmas(gt_pts, min_sigma=loc_geometry["min_sigma"], max_sigma=loc_geometry["max_sigma"], sigma_scale=loc_geometry["sigma_scale"]) if len(gt_pts) else np.zeros(0)
            tp, fp, fn = localization_metrics_maximum(pts, gt_pts, sigmas)
            m_tp += tp; m_fp += fp; m_fn += fn
        max_p = m_tp / (m_tp + m_fp + 1e-8)
        max_r = m_tp / (m_tp + m_fn + 1e-8)
        metrics.update({"maximum_TP": m_tp, "maximum_FP": m_fp, "maximum_FN": m_fn,
                        "maximum_precision": float(max_p), "maximum_recall": float(max_r),
                        "maximum_f1": float(2 * max_p * max_r / (max_p + max_r + 1e-8)),
                        "matching_method": cfg.LOCALIZATION_MATCHING})
    if running_consistency > 0:
        metrics["consistency_loss"] = running_consistency / n_b
        
    return metrics

@torch.no_grad()
def evaluate_model(model, loader, device, threshold=None, min_dist=None, use_tta=None, verbose=True):
    model.eval()
    threshold = cfg.ACTIVE_PEAK_THRESHOLD if threshold is None else threshold
    loc_geometry = localization_geometry()
    min_dist = loc_geometry["min_distance"] if min_dist is None else min_dist
    use_tta = cfg.USE_TTA_FOR_TEST if use_tta is None else use_tta

    gt_counts = []
    pred_counts = []
    global_TP = global_FP = global_FN = 0

    amp_dtype = torch.bfloat16 if (device.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16

    iterator = tqdm(loader, desc=f"Evaluating (TTA={use_tta})", leave=False) if verbose else loader
    for batch in iterator:
        images = batch["image"].to(device, non_blocking=True)

        pred = predict_scene(model, images, device, amp_dtype, use_tta=use_tta)
        density = pred["density"]
        heatmap = pred["heatmap"]
        offset_map = pred["offset"].cpu().numpy()

        pred = (density.sum(dim=(1, 2, 3)) / cfg.DENSITY_SCALE).cpu().numpy()
        gt = batch["count"].numpy()

        pred_counts.extend(pred.tolist())
        gt_counts.extend(gt.tolist())

        for i in range(images.size(0)):
            pred_pts = extract_points(heatmap[i, 0].cpu().numpy(), offset_map=offset_map[i], threshold=threshold, min_distance=min_dist, border_mask=loc_geometry["border_mask"])
            gt_pts = batch["loc_points"][i].copy() if len(batch["loc_points"][i]) > 0 else np.zeros((0, 2))

            gt_sigmas = np.zeros(len(gt_pts))
            if len(gt_pts) > 0:
                gt_sigmas = compute_sigmas(gt_pts, min_sigma=loc_geometry["min_sigma"], max_sigma=loc_geometry["max_sigma"], sigma_scale=loc_geometry["sigma_scale"])

            TP, FP, FN = localization_metrics(pred_pts, gt_pts, gt_sigmas, cfg.LOCALIZATION_MATCHING)
            global_TP += TP
            global_FP += FP
            global_FN += FN

    gt_counts = np.array(gt_counts)
    pred_counts = np.array(pred_counts)

    mae = np.mean(np.abs(gt_counts - pred_counts))
    rmse = np.sqrt(np.mean((gt_counts - pred_counts) ** 2))
    mape = np.mean(np.abs(gt_counts - pred_counts) / (gt_counts + 1e-6)) * 100
    r2 = r2_score(gt_counts, pred_counts)
    explained = explained_variance_score(gt_counts, pred_counts)
    pearson_val, _ = pearsonr(gt_counts, pred_counts) if len(gt_counts) > 1 else (0.0, 0.0)

    precision = global_TP / (global_TP + global_FP + 1e-8)
    recall    = global_TP / (global_TP + global_FN + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)

    if verbose:
        print("=" * 60)
        print("Regression Metrics")
        print(f"MAE                 : {mae:.3f}")
        print(f"RMSE                : {rmse:.3f}")
        print(f"MAPE                : {mape:.2f}%")
        print(f"R2 Score            : {r2:.4f}")
        print(f"Explained Variance  : {explained:.4f}")
        print(f"Pearson Correlation : {pearson_val:.4f}")
        print("=" * 60)
        print("Localization Metrics")
        print(f"Precision           : {precision:.4f}")
        print(f"Recall              : {recall:.4f}")
        print(f"F1 Score            : {f1:.4f}")

        os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
        plt.figure(figsize=(6, 6))
        plt.scatter(gt_counts, pred_counts, alpha=0.6, color='#2196F3')
        m = max(gt_counts.max(), pred_counts.max()) if len(gt_counts) > 0 else 100
        plt.plot([0, m], [0, m], 'r--', linewidth=2)
        plt.xlabel("Ground Truth Count")
        plt.ylabel("Predicted Count")
        plt.title("GT vs Predicted Count")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(cfg.CHECKPOINT_DIR, "scatter_gt_vs_pred.png"), dpi=150)
        plt.close()

        errors = pred_counts - gt_counts
        plt.figure(figsize=(6, 4))
        plt.hist(errors, bins=30, color='#FF9800', edgecolor='k', alpha=0.7)
        plt.xlabel("Prediction Error")
        plt.ylabel("Frequency")
        plt.title("Error Distribution")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(cfg.CHECKPOINT_DIR, "error_histogram.png"), dpi=150)
        plt.close()

    return mae, f1, precision, recall

@torch.no_grad()
def visualize_prediction(model, dataset, idx=0, save_path=None):
    model.eval()
    sample = dataset[idx]
    image = sample["image"].unsqueeze(0).to(cfg.DEVICE)
    amp_dtype = torch.bfloat16 if (cfg.DEVICE.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16

    with torch.no_grad():
        pred = predict_scene(model, image, cfg.DEVICE, amp_dtype, use_tta=False)

    density = pred["density"][0, 0].float().cpu().numpy()
    heatmap = pred["heatmap"][0, 0].float().cpu().numpy()
    offset_map = pred["offset"][0].detach().float().cpu().numpy()

    pred_count = density.sum() / cfg.DENSITY_SCALE
    pred_points = extract_points(heatmap, offset_map=offset_map, threshold=cfg.ACTIVE_PEAK_THRESHOLD, min_distance=cfg.MIN_DISTANCE, border_mask=cfg.BORDER_MASK)

    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    img = sample["image"].permute(1, 2, 0).numpy()
    img = img * 0.229 + 0.485
    img = np.clip(img, 0, 1)

    ax[0].imshow(img)
    ax[0].set_title(f"GT:{sample['count']} Pred:{pred_count:.1f}")

    ax[1].imshow(density, cmap="jet")
    ax[1].set_title("Density")

    ax[2].imshow(heatmap, cmap="hot")
    for x, y in pred_points:
        ax[2].plot(x, y, "go", markersize=3)
    ax[2].set_title(f"Localization ({len(pred_points)})")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()
