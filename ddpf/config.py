import os
import torch
import numpy as np

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LOCAL_DATA_ROOT = r"d:\Projects\final_year\Implementation\DDPF\data"
KAGGLE_DATA_ROOT = "/kaggle/input/datasets/hosammhmdali/shanghai-tech-dataset-part-a-and-part-b/ShanghaiTech"

if os.path.exists(LOCAL_DATA_ROOT):
    ROOT = LOCAL_DATA_ROOT
elif os.path.exists(KAGGLE_DATA_ROOT):
    ROOT = KAGGLE_DATA_ROOT
else:
    ROOT = LOCAL_DATA_ROOT

DATASET_PART = "part_B"

TRAIN_IMAGE_DIR = os.path.join(ROOT, DATASET_PART, "train_data", "images")
TRAIN_GT_DIR    = os.path.join(ROOT, DATASET_PART, "train_data", "ground-truth")
TEST_IMAGE_DIR  = os.path.join(ROOT, DATASET_PART, "test_data", "images")
TEST_GT_DIR     = os.path.join(ROOT, DATASET_PART, "test_data", "ground-truth")

IMAGE_SIZE  = 512
OUTPUT_SIZE = 512
# V2 uses native Part-B scene scale (1024x768) for both training crops and
# tiled validation/test so small crowd heads stay resolved without 4x shrinkage
# or black-padding waste while keeping peak GPU memory at 512x512.
EVAL_IMAGE_SIZE = 1024
TILE_STRIDE = 256
TRAIN_FULL_IMAGE = True
TRAIN_CROP_FROM_FULL = True
CROPS_PER_IMAGE = 1
SCALE_JITTER_RANGE = (0.85, 1.20)
CROP_CENTER_PROB = 0.65

BATCH_SIZE = 1
NUM_WORKERS = 2
BASE_LR = 2e-4
BACKBONE_LR = 5e-5
WARMUP_EPOCHS = 5
EPOCHS = 240
MIN_LR = 1e-6
LR = BASE_LR
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
GRAD_ACCUM_STEPS = 4
EARLY_STOPPING_PATIENCE = 50
IMPROVEMENT_EPS = 1e-4
MODEL_EMA_DECAY = 0.995

# V2 balanced high-F1 + low-MAE objective: detached density-guided localization
# with strong focal/dice/hard-background peak supervision and gentle density
# background weight to avoid undercounting foreground Gaussian tails.
DENSITY_WEIGHT = 5.0
DENSITY_BG_WEIGHT = 0.20
COUNT_WEIGHT = 16.0
PYRAMID_COUNT_WEIGHT = 12.0
PYRAMID_LEVELS = (2, 4, 8, 16)
HEATMAP_WEIGHT = 2.0
CONSISTENCY_WEIGHT = 0.0
OFFSET_WEIGHT = 1.5
CENTER_WEIGHT = 0.0
HEATMAP_BG_WEIGHT = 0.0
HARD_BG_WEIGHT = 0.5
HEATMAP_DICE_WEIGHT = 0.5

FOCAL_ALPHA = 0.90
FOCAL_GAMMA = 2.0
# Supervise all background pixels in CenterNet focal loss; top-k negative mining
# alone leaves unselected background pixels unsupervised and lets them float up.
HARD_NEGATIVE_RATIO = None
HARD_NEGATIVE_MIN = 512

DENSITY_SCALE = 100.0

# `v1` is the checkpoint-compatible shared decoder.  `v2` is opt-in and
# retains the Swin-Tiny encoder while using task-specific decoders.
ARCHITECTURE = "v2"

V1_CHECKPOINT_DIR = os.path.join("fin_try")
V2_CHECKPOINT_DIR = os.path.join("fin_try_v2_f1")
# A V2 run never writes into the legacy checkpoint directory.
CHECKPOINT_DIR = V2_CHECKPOINT_DIR if ARCHITECTURE == "v2" else V1_CHECKPOINT_DIR
BEST_F1_SAVE_PATH = os.path.join(CHECKPOINT_DIR, "best_f1_ddpfnet.pth")
BEST_MAE_SAVE_PATH = os.path.join(CHECKPOINT_DIR, "best_mae_ddpfnet.pth")
BEST_BALANCED_SAVE_PATH = os.path.join(CHECKPOINT_DIR, "best_balanced_ddpfnet.pth")
LATEST_SAVE_PATH = os.path.join(CHECKPOINT_DIR, "latest_ddpfnet.pth")
EPOCH_METRICS_CSV = os.path.join(CHECKPOINT_DIR, "epoch_metrics.csv")
DIAGNOSTICS_DIR = os.path.join(CHECKPOINT_DIR, "diagnostics")
USE_TTA_FOR_VAL = False
USE_TTA_FOR_TEST = True
RUN_FINAL_TEST = True
TRAINING_OBJECTIVE_VERSION = 7
ANNOTATION_SCALE = 2.0

NUM_FOLDS = 5
CURRENT_FOLD = 0
CHECKPOINT_EMA_ALPHA = 0.3

MIN_SIGMA = 4.0
MAX_SIGMA = 16.0
SIGMA_SCALE = 0.3

# Density-target presets used by the controlled E3 ablation.  Select one by
# name; do not tune this setting on the official test set.
GAUSSIAN_PRESETS = {
    "baseline_4_16": {"min_sigma": 4.0, "max_sigma": 16.0, "sigma_scale": 0.30},
    "small_2_8": {"min_sigma": 2.0, "max_sigma": 8.0, "sigma_scale": 0.30},
    "sharp_2_10": {"min_sigma": 2.0, "max_sigma": 10.0, "sigma_scale": 0.25},
    "medium_3_12": {"min_sigma": 3.0, "max_sigma": 12.0, "sigma_scale": 0.30},
    "adaptive_3_12": {"min_sigma": 3.0, "max_sigma": 12.0, "sigma_scale": 0.40},
}
GAUSSIAN_PRESET = "sharp_2_10"

HEATMAP_MIN_SIGMA = 2.0
HEATMAP_MAX_SIGMA = 8.0
HEATMAP_SIGMA_SCALE = 0.15
# Balanced Gaussian targets for heatmap supervision (evaluation matching stays unchanged).
HEATMAP_TARGET_MIN_SIGMA = 2.0
HEATMAP_TARGET_MAX_SIGMA = 6.5
HEATMAP_TARGET_SIGMA_SCALE = 0.16

PEAK_THRESHOLD = 0.25
ACTIVE_PEAK_THRESHOLD = PEAK_THRESHOLD
MIN_DISTANCE = 3
BORDER_MASK = 0

# Include low operating points while a new localisation decoder warms up. The
# final operating point is still selected exclusively on validation data.
PEAK_THRESHOLD_SWEEP = [0.03, 0.05, 0.10] + [round(x, 3) for x in np.arange(0.125, 0.601, 0.025)] + [0.65, 0.70, 0.75, 0.80]

# Keep checkpoint ranking focused on low MAE while rewarding high localization F1.
CHECKPOINT_MAE_REFERENCE = 20.0
CHECKPOINT_COUNT_WEIGHT = 0.65
CHECKPOINT_F1_WEIGHT = 0.35

# V2 architecture and objective.  The localization target scale may be raised
# to two for a high-resolution collision ablation; one preserves V1 memory.
V2_FEATURE_CHANNELS = 128
V2_LOCALIZATION_CHANNELS = 96
V2_DILATIONS = (1, 2, 3)
V2_DEDICATED_LOCALIZATION = True
V2_DENSITY_GUIDED_LOCALIZATION = True
V2_LOCALIZATION_HEAD_CHANNELS = (128, 64)
V2_GLOBAL_COUNT_GATE = True
V2_DENSITY_ACTIVATION = "relu"
LOCALIZATION_TARGET_SCALE = 1
LOCALIZATION_MATCHING = "greedy"  # "greedy" preserves V1 reporting; "maximum" is also logged.

COUNT_NORMALIZER = None  # resolved from the training split only by build_dataloaders
OT_WEIGHT = 0.5
OT_DOWNSAMPLE = 16
OT_EPSILON = 0.08
OT_ITERATIONS = 20

# Validation-only post-processing controls.  A calibrated checkpoint stores
# selected values, which must be frozen before evaluating the test split.
NMS_MODE = "standard"
RANKED_CANDIDATE_DISTANCE = 3
RANKED_FINAL_DISTANCE = 2.5
COUNT_BUDGET_SCALE = None
COUNT_BUDGET_BIAS = 0.0

EXPERIMENT_NAME = "ddpfnet_v2_f1_mae"
