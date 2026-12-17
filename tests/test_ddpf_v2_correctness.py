"""Fast correctness tests for DDPF-Net V2 target and metric invariants."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ddpf"))

from losses import SinkhornOTLoss, centernet_focal_loss, mass_preserving_downsample
from utils import (generate_density_map, generate_localization_targets,
                   localization_metrics_adaptive, localization_metrics_maximum,
                   reconstruct_point)


def test_density_mass_is_conserved_at_edges_and_subpixels():
    points = np.asarray([[0.1, 0.2], [31.8, 31.7], [12.35, 9.65]], dtype=np.float32)
    density = generate_density_map((32, 32), points, min_sigma=2, max_sigma=4, scale=100.0)
    assert np.isclose(density.sum() / 100.0, len(points), rtol=1e-5, atol=1e-5)


def test_signed_offset_reconstruction_round_trips():
    offset = np.zeros((2, 8, 8), dtype=np.float32)
    offset[:, 3, 5] = (-0.45, 0.35)
    assert np.allclose(reconstruct_point(5, 3, offset), (4.55, 3.35), atol=1e-6)


def test_fractional_heatmap_contains_exact_positive_anchor():
    heatmap, centers, *_ = generate_localization_targets(
        (16, 16), np.asarray([[5.23, 7.76]], dtype=np.float32), target_scale=1
    )
    assert heatmap[8, 5] == 1.0
    assert centers[8, 5] == 1.0


def test_full_scene_train_geometry_uses_the_same_density_grid_as_validation():
    # The V2 default is deliberately full-scene training: random native crops
    # make head scale and supervision count differ from full-scene validation.
    import config as cfg
    assert cfg.TRAIN_FULL_IMAGE is True


def test_hard_negative_focal_loss_is_finite_and_backpropagates():
    logits = torch.zeros(1, 1, 16, 16, requires_grad=True)
    target = torch.zeros_like(logits)
    target[:, :, 5, 7] = 1.0
    loss = centernet_focal_loss(logits, target, hard_negative_ratio=8, hard_negative_min=16)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_localization_targets_report_collisions_and_supersampling_reduces_them():
    points = np.asarray([[10.1, 10.1], [10.4, 10.4]], dtype=np.float32)
    _, _, _, mask_1, info_1 = generate_localization_targets((32, 32), points, target_scale=1)
    _, _, _, mask_2, info_2 = generate_localization_targets((32, 32), points, target_scale=2)
    assert info_1["collisions"] == 1 and int(mask_1.sum()) == 1
    assert info_2["collisions"] == 0 and int(mask_2.sum()) == 2


def test_maximum_matching_can_improve_over_legacy_greedy_matching():
    # Greedy takes p0->g0 (distance 1) and leaves p1 unmatched.  A maximum
    # cardinality matching uses p0->g1 and p1->g0 instead.
    predictions = [(1.0, 0.0), (-2.0, 0.0)]
    ground_truth = [(0.0, 0.0), (4.0, 0.0)]
    sigmas = np.asarray([2.7, 2.7])  # adaptive radius >= 4 px
    assert localization_metrics_adaptive(predictions, ground_truth, sigmas)[0] == 1
    assert localization_metrics_maximum(predictions, ground_truth, sigmas)[0] == 2


def test_mass_preserving_ot_downsampling_and_zero_safe_sinkhorn():
    target = torch.zeros(1, 1, 64, 64)
    target[:, :, 20, 20] = 7.0
    assert torch.allclose(mass_preserving_downsample(target, 16).sum(), target.sum())
    pred = target.clone().requires_grad_(True)
    loss = SinkhornOTLoss(downsample=16, iterations=5)(pred, target)
    assert torch.isfinite(loss) and loss.item() < 1e-4
    loss.backward()
    assert pred.grad is not None


def test_relu_density_head_zeros_background_and_backpropagates():
    from models import DensityHead
    head = DensityHead(16, activation="relu")
    assert head.activation == "relu"
    x = torch.randn(1, 16, 8, 8, requires_grad=True)
    out = head(x)
    assert (out >= 0).all()
    with torch.no_grad():
        head.head[-1].weight.zero_()
        head.head[-1].bias.fill_(-1.0)
        assert torch.equal(head(x), torch.zeros(1, 1, 8, 8))


def test_spatial_pyramid_count_loss_catches_regional_mismatch():
    from losses import SpatialPyramidCountLoss
    loss_fn = SpatialPyramidCountLoss(levels=(2, 4, 8))
    gt = torch.zeros(1, 1, 64, 64)
    gt[:, :, :32, :32] = 10.0
    pred_same = gt.clone().requires_grad_(True)
    assert loss_fn(pred_same, gt).item() < 1e-6

    # Same global sum as gt, but mass placed in the wrong quadrant.
    pred_shifted = torch.zeros(1, 1, 64, 64, requires_grad=True)
    with torch.no_grad():
        pred_shifted[:, :, 32:, 32:] = 10.0
    l_val = loss_fn(pred_shifted, gt)
    assert l_val.item() > 0.0
    l_val.backward()
    assert pred_shifted.grad is not None and torch.isfinite(pred_shifted.grad).all()


def test_tiled_scene_prediction_preserves_constant_density_and_v2_runs():
    from evaluation import predict_scene
    from losses import DDPFLoss
    from models import DDPFNetV2

    class ConstantMockModel(torch.nn.Module):
        localization_target_scale = 1
        def forward(self, x):
            b, _, h, w = x.shape
            return {
                "density": torch.full((b, 1, h, w), 2.5, device=x.device),
                "heatmap_logits": torch.zeros((b, 1, h, w), device=x.device),
                "offset": torch.full((b, 2, h, w), 0.1, device=x.device),
            }

    mock = ConstantMockModel()
    scene = torch.zeros(1, 3, 768, 1024)
    stitched = predict_scene(mock, scene, torch.device("cpu"), torch.float32, tile_size=512, stride=256, use_tta=True)
    assert stitched["density"].shape == (1, 1, 768, 1024)
    assert torch.allclose(stitched["density"], torch.full((1, 1, 768, 1024), 2.5), atol=1e-5)
    assert torch.allclose(stitched["offset"][:, 0], torch.zeros((1, 768, 1024)), atol=1e-5)
    assert torch.allclose(stitched["offset"][:, 1], torch.full((1, 768, 1024), 0.1), atol=1e-5)

    model = DDPFNetV2(pretrained=False, global_count_gate=True, density_activation="relu")
    x_crop = torch.randn(1, 3, 512, 512)
    out = model(x_crop)
    assert out["density"].shape == (1, 1, 512, 512)
    assert (out["density"] >= 0).all()
    gt_den = torch.zeros(1, 1, 512, 512)
    gt_den[:, :, 100:110, 100:110] = 1.0
    gt_hm = torch.zeros(1, 1, 512, 512)
    gt_hm[:, :, 105, 105] = 1.0
    gt_off = torch.zeros(1, 2, 512, 512)
    gt_mask = torch.zeros(1, 1, 512, 512)
    gt_mask[:, :, 105, 105] = 1.0
    losses = DDPFLoss(pyramid_count_weight=12.0, ot_weight=0.1, hard_negative_ratio=8)(
        out, gt_den, gt_hm, gt_hm, gt_off, gt_mask, torch.tensor([1.0])
    )
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()


def test_density_guided_localization_isolates_density_decoder_gradients():
    from models import DDPFNetV2
    model = DDPFNetV2(pretrained=False, global_count_gate=True, density_guided_localization=True)
    x = torch.randn(1, 3, 512, 512)
    out = model(x)
    loc_only_loss = out["heatmap_logits"].sum() + out["offset"].sum()
    loc_only_loss.backward()
    for module in (model.fusion, model.density_decoder, model.density_head, model.count_gate):
        for param in module.parameters():
            assert param.grad is None or torch.all(param.grad == 0)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.localization_decoder.parameters())


def test_hard_background_and_dice_heatmap_losses_are_finite_and_backprop():
    from losses import DDPFLoss, hard_background_focal_loss, soft_heatmap_dice_loss
    logits = torch.zeros(1, 1, 32, 32, requires_grad=True)
    target = torch.zeros_like(logits)
    target[:, :, 16, 16] = 1.0
    target[:, :, 15:18, 15:18] = torch.maximum(target[:, :, 15:18, 15:18], torch.full((1, 1, 3, 3), 0.5))
    loss_bg = hard_background_focal_loss(logits, target, ratio=8, min_k=16)
    loss_dice = soft_heatmap_dice_loss(logits, target)
    assert torch.isfinite(loss_bg) and torch.isfinite(loss_dice)
    (loss_bg + loss_dice).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert torch.all(logits.grad[:, :, 15:18, 15:18] <= 0.0)

    out = {
        "density": torch.ones(1, 1, 32, 32, requires_grad=True),
        "heatmap_logits": torch.zeros(1, 1, 32, 32, requires_grad=True),
        "offset": torch.zeros(1, 2, 32, 32, requires_grad=True),
    }
    gt_off = torch.zeros(1, 2, 32, 32)
    gt_mask = torch.zeros(1, 1, 32, 32)
    gt_mask[:, :, 16, 16] = 1.0
    losses = DDPFLoss(
        hard_bg_weight=0.5, heatmap_dice_weight=0.5, center_weight=0.0,
        heatmap_bg_weight=0.0, pyramid_count_weight=0.0, ot_weight=0.0,
    )(out, torch.ones(1, 1, 32, 32), target, target, gt_off, gt_mask, torch.tensor([1.0]))
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
