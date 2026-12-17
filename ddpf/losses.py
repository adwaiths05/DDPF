import torch
import torch.nn as nn
import torch.nn.functional as F
import config as cfg

class CrossConsistencyLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, density_pred, heatmap_logits):
        heatmap_prob = torch.sigmoid(heatmap_logits)
        if heatmap_prob.shape[-2:] != density_pred.shape[-2:]:
            heatmap_prob = F.interpolate(heatmap_prob, size=density_pred.shape[-2:], mode="bilinear", align_corners=False)
        B = density_pred.size(0)
        density_flat = density_pred.view(B, -1)
        d_min = density_flat.min(dim=1, keepdim=True)[0]
        d_max = density_flat.max(dim=1, keepdim=True)[0]
        density_norm = (density_flat - d_min) / (d_max - d_min + 1e-6)
        density_norm = density_norm.view_as(density_pred)
        return F.mse_loss(density_norm, heatmap_prob)

class WeightedDensityLoss(nn.Module):
    def __init__(self, bg_weight: float = 0.15, fg_thresh: float = 1e-3):
        super().__init__()
        self.bg_weight = bg_weight
        self.fg_thresh = fg_thresh

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        fg_mask = (target > self.fg_thresh).float()
        bg_mask = 1.0 - fg_mask
        pixel_sq_err = (pred - target) ** 2
        weighted = fg_mask * pixel_sq_err + self.bg_weight * bg_mask * pixel_sq_err
        return weighted.mean()


def mass_preserving_downsample(x: torch.Tensor, size: int) -> torch.Tensor:
    """Adaptive average pooling adjusted so the total density mass is unchanged."""
    h, w = x.shape[-2:]
    pooled = F.adaptive_avg_pool2d(x, (size, size))
    return pooled * (float(h * w) / float(size * size))


class SinkhornOTLoss(nn.Module):
    """Entropic OT on normalized low-resolution density distributions."""
    def __init__(self, downsample=32, epsilon=0.08, iterations=30):
        super().__init__()
        self.downsample = int(downsample)
        self.epsilon = float(epsilon)
        self.iterations = int(iterations)
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(0, 1, self.downsample), torch.linspace(0, 1, self.downsample), indexing="ij"
        )
        coords = torch.stack((grid_x.flatten(), grid_y.flatten()), dim=1)
        self.register_buffer("cost", torch.cdist(coords, coords).square(), persistent=False)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = mass_preserving_downsample(prediction.float(), self.downsample).flatten(1).clamp_min(0)
        truth = mass_preserving_downsample(target.float(), self.downsample).flatten(1).clamp_min(0)
        pred_mass, truth_mass = pred.sum(1), truth.sum(1)
        valid = (pred_mass > 1e-8) & (truth_mass > 1e-8)
        if not valid.any():
            return prediction.new_zeros(())
        a = pred[valid] / pred_mass[valid, None]
        b = truth[valid] / truth_mass[valid, None]
        log_a, log_b = (a + 1e-12).log(), (b + 1e-12).log()
        log_kernel = -self.cost.to(log_a) / self.epsilon
        log_u = torch.zeros_like(log_a)
        log_v = torch.zeros_like(log_b)
        for _ in range(self.iterations):
            log_u = log_a - torch.logsumexp(log_kernel[None] + log_v[:, None, :], dim=2)
            log_v = log_b - torch.logsumexp(log_kernel[None] + log_u[:, :, None], dim=1)
        transport = torch.exp(log_u[:, :, None] + log_kernel[None] + log_v[:, None, :])
        return (transport * self.cost.to(transport)).sum(dim=(1, 2)).mean()


class SpatialPyramidCountLoss(nn.Module):
    """Multi-scale regional count L1 loss across spatial pyramid grids."""
    def __init__(self, levels=(2, 4, 8, 16)):
        super().__init__()
        self.levels = tuple(int(g) for g in levels)

    def forward(self, pred_density: torch.Tensor, gt_density: torch.Tensor) -> torch.Tensor:
        if not self.levels:
            return pred_density.new_zeros(())
        pred_cnt_map = pred_density.float() / cfg.DENSITY_SCALE
        gt_cnt_map = gt_density.float() / cfg.DENSITY_SCALE
        h, w = pred_cnt_map.shape[-2:]
        losses = []
        for g in self.levels:
            cell_area = float(h * w) / float(g * g)
            pred_cells = F.adaptive_avg_pool2d(pred_cnt_map, (g, g)) * cell_area
            gt_cells = F.adaptive_avg_pool2d(gt_cnt_map, (g, g)) * cell_area
            losses.append((pred_cells - gt_cells).abs().sum(dim=(1, 2, 3)).mean())
        return torch.stack(losses).mean()

def centernet_focal_loss(logits, target, alpha=0.85, gamma=2.0,
                         hard_negative_ratio=None, hard_negative_min=0):
    """CentreNet focal loss with optional per-image hard-negative mining."""
    pred = torch.sigmoid(logits.float()).clamp(1e-4, 1.0 - 1e-4)
    # Unit anchors are emitted by generate_heatmap. Use a tolerance rather
    # than float equality so mixed precision cannot erase all positives.
    pos_inds = target.ge(1.0 - 1e-6).float()
    neg_inds = target.lt(1).float()
    neg_weights = torch.pow(1.0 - target, 4)
    pos_loss = -alpha * torch.log(pred) * torch.pow(1.0 - pred, gamma) * pos_inds
    neg_loss = -(1.0 - alpha) * torch.log(1.0 - pred) * torch.pow(pred, gamma) * neg_weights * neg_inds
    if hard_negative_ratio is None:
        num_pos = pos_inds.sum()
        return neg_loss.sum() if num_pos < 1 else (pos_loss.sum() + neg_loss.sum()) / num_pos

    # Per-image selection prevents dense scenes from dominating a batch and
    # explicitly teaches the decoder to suppress its strongest false peaks.
    losses = []
    for pos_term, neg_term, pos_mask in zip(pos_loss, neg_loss, pos_inds):
        num_pos = int(pos_mask.sum().item())
        negatives = neg_term.flatten()
        k = min(negatives.numel(), max(int(hard_negative_min), int(hard_negative_ratio * max(num_pos, 1))))
        hard_neg = torch.topk(negatives, k=k, sorted=False).values.sum()
        losses.append((pos_term.sum() + hard_neg) / max(num_pos, 1))
    return torch.stack(losses).mean()


def hard_background_focal_loss(logits, target, alpha=0.90, gamma=2.0,
                               bg_thresh=0.1, ratio=16, min_k=512):
    """Suppress top false peaks strictly outside ground-truth head halos."""
    pred = torch.sigmoid(logits.float()).clamp(1e-4, 1.0 - 1e-4)
    pos_inds = target.ge(1.0 - 1e-6).float()
    bg_mask = target.lt(bg_thresh)
    neg_weights = torch.pow(1.0 - target, 4)
    neg_loss = -(1.0 - alpha) * torch.log(1.0 - pred) * torch.pow(pred, gamma) * neg_weights
    losses = []
    for neg_term, mask, pos_mask in zip(neg_loss, bg_mask, pos_inds):
        num_pos = max(int(pos_mask.sum().item()), 1)
        bg_neg = neg_term[mask]
        if bg_neg.numel() == 0:
            losses.append(neg_term.new_zeros(()))
            continue
        k = min(bg_neg.numel(), max(int(min_k), int(ratio * num_pos)))
        losses.append(torch.topk(bg_neg, k=k, sorted=False).values.sum() / num_pos)
    return torch.stack(losses).mean()


def soft_heatmap_dice_loss(logits, target):
    """Global peak-to-background contrast loss for sharp localization heatmaps."""
    pred = torch.sigmoid(logits.float())
    tgt = target.float().clamp(0.0, 1.0)
    inter = (pred * tgt).sum(dim=(1, 2, 3))
    denom = pred.pow(2).sum(dim=(1, 2, 3)) + tgt.pow(2).sum(dim=(1, 2, 3))
    dice = (2.0 * inter + 1e-4) / (denom + 1e-4)
    return (1.0 - dice).mean()


class DDPFLoss(nn.Module):
    def __init__(
        self, density_weight=5.0, heatmap_weight=3.0, count_weight=10.0,
        consistency_weight=0.3, focal_alpha=0.85, focal_gamma=2.0,
        density_bg_weight=0.3, heatmap_bg_weight=0.0, offset_weight=0.03, center_weight=0.0,
        count_normalizer=None, ot_weight=None, ot_downsample=None, ot_epsilon=None, ot_iterations=None,
        hard_negative_ratio=None, hard_negative_min=None,
        pyramid_count_weight=None, pyramid_levels=None,
        hard_bg_weight=None, heatmap_dice_weight=None,
    ):
        super().__init__()
        self.density_loss = WeightedDensityLoss(bg_weight=density_bg_weight)
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.count_loss = nn.L1Loss()
        self.pyramid_count_loss = SpatialPyramidCountLoss(
            levels=pyramid_levels or getattr(cfg, "PYRAMID_LEVELS", (2, 4, 8, 16))
        )
        self.consistency_loss = CrossConsistencyLoss()
        self.ot_loss = SinkhornOTLoss(
            downsample=ot_downsample or cfg.OT_DOWNSAMPLE,
            epsilon=ot_epsilon or cfg.OT_EPSILON,
            iterations=ot_iterations or cfg.OT_ITERATIONS,
        )

        self.dw = density_weight
        self.hw = heatmap_weight
        self.cw = count_weight
        self.pw = getattr(cfg, "PYRAMID_COUNT_WEIGHT", 0.0) if pyramid_count_weight is None else pyramid_count_weight
        self.sw = consistency_weight
        self.ow = offset_weight
        self.bgw = heatmap_bg_weight
        self.center_weight = center_weight
        self.count_normalizer = count_normalizer
        self.otw = cfg.OT_WEIGHT if ot_weight is None else ot_weight
        self.hard_negative_ratio = cfg.HARD_NEGATIVE_RATIO if hard_negative_ratio is None else hard_negative_ratio
        self.hard_negative_min = cfg.HARD_NEGATIVE_MIN if hard_negative_min is None else hard_negative_min
        self.hard_bg_weight = getattr(cfg, "HARD_BG_WEIGHT", 0.0) if hard_bg_weight is None else hard_bg_weight
        self.heatmap_dice_weight = getattr(cfg, "HEATMAP_DICE_WEIGHT", 0.0) if heatmap_dice_weight is None else heatmap_dice_weight

    def forward(self, outputs, gt_density, gt_heatmap, gt_center, gt_offset, gt_offset_mask, gt_count):
        pred_density = outputs["density"]
        pred_heatmap_logits = outputs["heatmap_logits"]

        loss_density = self.density_loss(pred_density, gt_density)
        loss_heatmap = centernet_focal_loss(
            pred_heatmap_logits, gt_heatmap.float(),
            alpha=self.focal_alpha, gamma=self.focal_gamma,
            hard_negative_ratio=self.hard_negative_ratio, hard_negative_min=self.hard_negative_min,
        )

        if self.center_weight > 0.0:
            loss_center = centernet_focal_loss(
                pred_heatmap_logits, gt_center.float(),
                alpha=self.focal_alpha, gamma=self.focal_gamma,
                hard_negative_ratio=self.hard_negative_ratio, hard_negative_min=self.hard_negative_min,
            )
        else:
            loss_center = torch.zeros(1, device=pred_density.device, dtype=torch.float32).squeeze()

        pred_count_raw = pred_density.sum(dim=(1, 2, 3)) / cfg.DENSITY_SCALE
        gt_count = gt_count.float()
        mean_count_norm = max(float(self.count_normalizer or getattr(cfg, 'FIXED_DATASET_MEAN_COUNT', 100.0)), 1.0)
        absolute_count_error = self.count_loss(pred_count_raw, gt_count)
        loss_count = absolute_count_error / mean_count_norm
        loss_pyramid = (
            self.pyramid_count_loss(pred_density, gt_density) / mean_count_norm
            if self.pw > 0 else pred_density.new_zeros(())
        )
        loss_ot = self.ot_loss(pred_density, gt_density) if self.otw > 0 else pred_density.new_zeros(())

        loss_consistency = self.consistency_loss(pred_density, pred_heatmap_logits) if self.sw > 0 else pred_density.new_zeros(())

        if self.bgw > 0.0:
            bg_mask = (gt_center < 0.5).float()
            pred_heatmap_probs = torch.sigmoid(pred_heatmap_logits.float())
            loss_heatmap_bg = (pred_heatmap_probs.pow(2.0) * bg_mask).sum() / (bg_mask.sum() + 1e-6)
        else:
            loss_heatmap_bg = torch.zeros(1, device=pred_density.device, dtype=torch.float32).squeeze()

        pred_offset = outputs["offset"]
        loss_offset_raw = F.l1_loss(pred_offset, gt_offset, reduction='none')
        loss_offset = (loss_offset_raw * gt_offset_mask).sum() / (gt_offset_mask.sum() + 1e-6)

        loss_hard_bg = (
            hard_background_focal_loss(
                pred_heatmap_logits, gt_heatmap.float(),
                alpha=self.focal_alpha, gamma=self.focal_gamma,
                min_k=max(int(self.hard_negative_min or 512), 512),
            )
            if self.hard_bg_weight > 0.0 else pred_density.new_zeros(())
        )
        loss_dice = (
            soft_heatmap_dice_loss(pred_heatmap_logits, gt_heatmap.float())
            if self.heatmap_dice_weight > 0.0 else pred_density.new_zeros(())
        )
        heatmap_total = (
            loss_heatmap
            + self.center_weight * loss_center
            + self.bgw * loss_heatmap_bg
            + self.hard_bg_weight * loss_hard_bg
            + self.heatmap_dice_weight * loss_dice
        )

        total_loss = (
            self.dw * loss_density
            + self.hw * heatmap_total
            + self.cw * loss_count
            + self.pw * loss_pyramid
            + self.otw * loss_ot
            + self.sw * loss_consistency
            + self.ow * loss_offset
        )

        return {
            "loss"             : total_loss,
            "density_loss"     : self.dw * loss_density,
            "heatmap_loss"     : self.hw * heatmap_total,
            "center_loss"      : self.hw * self.center_weight * loss_center,
            "count_loss"       : self.cw * loss_count,
            "pyramid_count_loss": self.pw * loss_pyramid,
            "count_loss_absolute": absolute_count_error,
            "ot_loss"          : self.otw * loss_ot,
            "density_mse"      : loss_density,
            "predicted_count"  : pred_count_raw.mean().detach(),
            "ground_truth_count": gt_count.mean().detach(),
            "consistency_loss" : self.sw * loss_consistency,
            "offset_loss"      : self.ow * loss_offset,
        }
