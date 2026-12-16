# DDPF-Net V1 audit and V2 implementation report

## Audit result

There are three materially different execution paths:

| Path | Model selected | Status before this change |
| --- | --- | --- |
| `training.py` | Inline `DDPFNetLastHope` | Legacy monolithic path, not used by modular `train.py`. |
| `train.py` → `engine.py` | `models.DDPFNet` | Source V1 baseline. |
| `inference.py` | Missing `DDPF_Net_last_hope` import | Could not run. It also changed signed offsets to `[0, 1]`. |

The bundled `fin_try/best_balanced_ddpfnet.pth` is not compatible with the
current source V1 decoder: its state dictionary contains `decoder.context.*`
ASPP/SE modules and 64-channel task heads. It is an epoch-1 checkpoint with
recorded MAE **336.987** and F1 **0.079**, so it is retained as a baseline
artifact rather than used to claim performance. `DDPFNetLegacy` reconstructs
that state-dict layout for reproducible inference. `DDPFNet` remains the
tracked source V1 baseline, and V2 is a separate architecture.

## Correctness changes

- Offset targets and model outputs use signed rounded-centre residuals in
  `[-0.5, 0.5]`; JSON inference now preserves those signs.
- Density Gaussians are evaluated at fractional points and normalized after
  border truncation, so each in-bounds point contributes `DENSITY_SCALE` mass.
- Localization targets report same-cell collisions. The optional
  `LOCALIZATION_TARGET_SCALE=2` experiments targets and V2 localization output
  at 2× resolution to resolve them rather than overwriting an arbitrary point.
- Both historical greedy and maximum-cardinality one-to-one matching are
  available. `LOCALIZATION_MATCHING="greedy"` preserves comparable V1 scores;
  maximum-match TP/FP/FN are additionally reported during validation.
- Count loss is absolute L1 divided by a training-split-only fixed mean count.
  It no longer uses per-image count normalization.
- **Post-implementation localisation fix:** fractional Gaussian centres had no
  pixels exactly equal to one, while the focal loss identified positives with
  `target == 1`. Thus the V2 heatmap could receive only background gradients.
  Heatmap targets now set every rounded centre anchor to one, focal-positive
  detection is tolerant to mixed precision, and centre/offset loss weights are
  explicitly configured. A Part-B sample now has 233 point labels and 233
  heatmap positive anchors.

The Part-B coordinate convention was checked on `processed_IMG_1.jpg`: image
size is 2048×1536 while annotations span approximately 0–1022 × 0–754, which
confirms the configured 2× annotation scale. The transformed sample retained
all 233 points and its generated density integrated to exactly 233.0 heads.

## Training-protocol correction

The initial V2 run used native-resolution 512×512 training crops but resized
whole validation images to 512×512. This changes apparent head scale and
supervises much smaller crop counts during training than at validation. V2 now
uses the identical full-scene resize/pad geometry for train/validation/test
(`TRAIN_FULL_IMAGE=True`). Its density/count objective is also rebalanced so
global count error competes with the localization loss. The crop path remains
available by setting `TRAIN_FULL_IMAGE=False` for a legacy reproduction.

## DDPF-Net V2

```text
Swin-Tiny encoder (c1, c2, c3, c4)
             |
       FPN + dilated refinement
          /                 \\
 density decoder       localization decoder
 RGB detail stem        c1/c2 detail + c3/c4 context + RGB stem
          |                 |
     softplus density   heatmap logits + signed offsets
```

The encoder is unchanged and can therefore use Swin-Tiny pretrained weights.
V2 does not overwrite V1 artifacts: its default output directory is
`fin_try_v2`.

## Controlled experiment protocol

Run an ablation with, for example:

```powershell
cd ddpf
python run_experiment.py --experiment E3_gaussian_medium
```

The manifest is `experiments/ddpf_v2_ablation.json`. It creates separate
checkpoint directories for E0–E8. Choose the Gaussian, OT weight and NMS
parameters using validation only, freeze them, and then perform one test-set
evaluation. No test data was used while implementing this change.

After E8, the manifest adds staged target-seeking experiments without
overwriting it: `E9_count_gate` adds bounded per-image density calibration;
`E10_localization_hires` adds a 2× localization grid plus hard-negative
mining; `E11_targeted_v2` combines only improvements supported by those two
ablations. The high-resolution path scales target Gaussian widths, NMS radii,
and matching tolerances together.

| Experiment | Status | MAE / RMSE / Precision / Recall / F1 |
| --- | --- | --- |
| E0–E8 | Not run (no requested training job) | Pending reproducible runs |

## Verification completed

`python -m pytest tests/test_ddpf_v2_correctness.py` passed 5 tests:

1. density mass conservation including borders and fractional points;
2. signed offset coordinate reconstruction;
3. collision reporting and 2× target disambiguation;
4. a case where maximum matching exceeds greedy matching;
5. mass-preserving OT downsampling and zero-safe Sinkhorn gradients.

The legacy checkpoint was also loaded strictly and executed on one 512×512
forward pass. A full E0–E8 training/evaluation sweep has not been run, so no
V2 accuracy or localization-improvement claim is made.
