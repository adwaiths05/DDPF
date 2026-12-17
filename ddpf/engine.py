import os
import copy
import gc
import csv
import datetime
import subprocess
import sys
from tqdm.auto import tqdm
import numpy as np

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

import config as cfg
from dataset import build_dataloaders
from models import build_model, load_compatible_state_dict
from losses import DDPFLoss
from evaluation import validate, evaluate_model
from utils import set_active_checkpoint_threshold


class ModelEMA:
    """Exponential moving average of model weights updated per optimizer step."""
    def __init__(self, model, decay=0.995):
        self.decay = float(decay)
        self.updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        model_state = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = model_state[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.to(v.dtype), alpha=1.0 - d)
            else:
                v.copy_(src)

def _recover_cuda_after_oom(device):
    gc.collect()
    if device.type != "cuda":
        return
    try:
        torch.cuda.synchronize()
    except RuntimeError:
        pass
    try:
        torch.cuda.empty_cache()
    except RuntimeError:
        pass

EPOCH_METRICS_FIELDS = [
    "timestamp", "epoch", "epochs_total",
    "train_loss", "train_density_loss", "train_heatmap_loss", "train_count_loss", "train_count_abs", "train_ot_loss", "train_offset_loss", "train_predicted_count", "train_ground_truth_count",
    "val_loss", "val_count_abs", "val_predicted_count", "val_ground_truth_count", "MAE", "RMSE", "R2", "Pearson",
    "precision", "recall", "f1", "best_thresh", "count_ratio", "peak_ratio", "lr",
    "sample_gt", "sample_pred",
    "reg_gap", "loc_gap", "gap_mae", "gap_rmse", "gap_r2", "gap_pearson",
    "gap_precision", "gap_recall", "gap_f1",
    "reg_weight", "loc_weight", "weighting_mode", "balanced_score",
    "reg_target_reached", "loc_target_reached", "both_targets_reached",
    "best_model_saved", "epochs_no_improve",
    "next_density_weight", "next_count_weight", "next_heatmap_weight", "next_offset_weight",
    "ema_mae"
]

def log_epoch_metrics_csv(row, csv_path=cfg.EPOCH_METRICS_CSV):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    write_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EPOCH_METRICS_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in EPOCH_METRICS_FIELDS})

def train_one_epoch(model, loader, optimizer, criterion, device, scaler, ema=None):
    model.train()
    running_loss = running_density = running_heatmap = running_count = running_count_abs = running_ot = running_consistency = running_offset = running_pred_count = running_gt_count = 0.0
    amp_dtype = torch.bfloat16 if (device.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16
    accum_count = 0

    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(tqdm(loader, desc="Training", leave=False)):
        images = batch["image"].to(device, non_blocking=True)
        density = batch["density"].to(device, non_blocking=True)
        heatmap = batch["heatmap"].to(device, non_blocking=True)
        center = batch["center"].to(device, non_blocking=True)
        offset = batch["offset"].to(device, non_blocking=True)
        offset_mask = batch["offset_mask"].to(device, non_blocking=True)
        count = batch["count"].to(device, non_blocking=True)

        try:
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == 'cuda')):
                outputs = model(images)
                losses = criterion(outputs, density, heatmap, center, offset, offset_mask, count)
                loss = losses["loss"] / cfg.GRAD_ACCUM_STEPS

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                del images, density, heatmap, center, offset, offset_mask, count, outputs, losses, loss
                continue

            scaler.scale(loss).backward()
            accum_count += 1
        except RuntimeError as exc:
            if device.type != "cuda" or "out of memory" not in str(exc).lower():
                raise
            print(f"  [!] CUDA OOM at training batch {step + 1}; clearing cache and skipping it.")
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0
            del images, density, heatmap, center, offset, offset_mask, count
            if "outputs" in locals(): del outputs
            if "losses" in locals(): del losses
            if "loss" in locals(): del loss
            _recover_cuda_after_oom(device)
            continue

        if accum_count >= cfg.GRAD_ACCUM_STEPS or ((step + 1) == len(loader) and accum_count > 0):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0
            if ema is not None:
                ema.update(model)

        running_loss += losses["loss"].item()
        running_density += losses["density_loss"].item()
        running_heatmap += losses["heatmap_loss"].item()
        running_count += losses["count_loss"].item()
        running_count_abs += losses["count_loss_absolute"].item()
        running_ot += losses["ot_loss"].item()
        running_pred_count += losses["predicted_count"].item()
        running_gt_count += losses["ground_truth_count"].item()
        running_consistency += losses["consistency_loss"].item()
        running_offset += losses["offset_loss"].item()

        del images, density, heatmap, center, offset, offset_mask, count, outputs, losses, loss
        if device.type == "cuda" and (step + 1) % 25 == 0:
            _recover_cuda_after_oom(device)

    n = max(len(loader), 1)
    return {
        "loss": running_loss / n,
        "density_loss": running_density / n,
        "heatmap_loss": running_heatmap / n,
        "count_loss": running_count / n,
        "count_loss_absolute": running_count_abs / n,
        "ot_loss": running_ot / n,
        "predicted_count": running_pred_count / n,
        "ground_truth_count": running_gt_count / n,
        "consistency_loss": running_consistency / n,
        "offset_loss": running_offset / n,
    }

def cuda_readiness_check(model, config_dict, train_loader, val_loader, test_loader):
    separator = "=" * 70
    print(separator)
    print("          DDPF-Net -- PRE-TRAINING READINESS CHECK")
    print(separator)

    cuda_available = torch.cuda.is_available()
    print(f"\n[SYSTEM INFO]")
    print(f"   CUDA Available      : {'[+] Yes' if cuda_available else '[-] No'}")
    if cuda_available:
        print(f"   Device Name         : {torch.cuda.get_device_name(0)}")
        total_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"   GPU Memory          : {total_mem:.1f} GB")
    print(f"   PyTorch Version     : {torch.__version__}")
    print(f"   Device Selected     : {cfg.DEVICE}")

    n_train = len(train_loader.dataset)
    n_val = len(val_loader.dataset)
    n_test = len(test_loader.dataset)
    print(f"\n[DATA SUMMARY]")
    print(f"   Dataset             : ShanghaiTech {cfg.DATASET_PART}")
    print(f"   Training Samples    : {n_train}")
    print(f"   Validation Samples  : {n_val}")
    print(f"   Test Samples        : {n_test}")
    print(f"   Train Batches/Epoch : {len(train_loader)}")
    print(f"   Batch Size          : {cfg.BATCH_SIZE}")
    print(f"   Input Resolution    : {cfg.IMAGE_SIZE}x{cfg.IMAGE_SIZE}")
    print(f"   Output Resolution   : {cfg.OUTPUT_SIZE}x{cfg.OUTPUT_SIZE}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[MODEL STATS]")
    print(f"   Architecture        : DDPF-Net (Swin-Tiny + SwinUNetDecoder 512x512 + TTA)")
    print(f"   Total Parameters    : {total_params:,}")
    print(f"   Trainable Parameters: {trainable_params:,}")
    print(f"   Parameter Size      : {total_params * 4 / (1024 ** 2):.1f} MB (float32)")

    print(f"\n[DUMMY FORWARD PASS]")
    model.to(cfg.DEVICE)
    dummy = torch.randn(2, 3, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE).to(cfg.DEVICE)
    try:
        with torch.no_grad():
            amp_dtype = torch.bfloat16 if (cfg.DEVICE.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16
            with torch.amp.autocast(device_type=cfg.DEVICE.type, dtype=amp_dtype, enabled=(cfg.DEVICE.type == 'cuda')):
                out = model(dummy)
        print(f"   Input Shape         : {list(dummy.shape)}")
        print(f"   Density Output      : {list(out['density'].shape)}")
        print(f"   Heatmap Logits      : {list(out['heatmap_logits'].shape)}")
        print(f"   Forward Pass        : [+] Success")
    except Exception as e:
        print(f"   Forward Pass        : [-] FAILED -- {e}")
        return False

    if cuda_available:
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated(0) / (1024 ** 2)
        reserved = torch.cuda.memory_reserved(0) / (1024 ** 2)
        print(f"\n[GPU MEMORY] (after dummy pass)")
        print(f"   Allocated           : {allocated:.1f} MB")
        print(f"   Reserved            : {reserved:.1f} MB")

    print(f"\n[TRAINING CONFIG]")
    print(f"   Epochs              : {cfg.EPOCHS}")
    print(f"   Learning Rate       : {cfg.LR}")
    print(f"   Weight Decay        : {cfg.WEIGHT_DECAY}")
    print(f"   Gradient Clipping   : {cfg.GRAD_CLIP}")
    print(f"   Loss Weights        : density={cfg.DENSITY_WEIGHT}, heatmap={cfg.HEATMAP_WEIGHT}, count={cfg.COUNT_WEIGHT}, consistency={cfg.CONSISTENCY_WEIGHT}")

    print(f"\n{separator}")
    print(f"   [+] READY TO START TRAINING: YES")
    print(f"{separator}")

    del dummy, out
    if cuda_available:
        torch.cuda.empty_cache()

    return True

def compute_balanced_score(mae, f1, mae_reference=None):
    """Validation-only checkpoint score that remains useful during warm-up."""
    mae_reference = cfg.CHECKPOINT_MAE_REFERENCE if mae_reference is None else mae_reference
    mae_score = 1.0 / (1.0 + max(float(mae), 0.0) / max(float(mae_reference), 1e-6))
    return cfg.CHECKPOINT_COUNT_WEIGHT * mae_score + cfg.CHECKPOINT_F1_WEIGHT * float(f1)

def apply_stage_freeze(model, optimizer=None, stage2=False):
    for module in model.children():
        for param in module.parameters():
            param.requires_grad = True

    if optimizer is not None:
        for group in optimizer.param_groups:
            params = group.get("params", [])
            if not params:
                continue
            group["base_lr"] = group.get("base_lr", group["lr"])
            if any(not p.requires_grad for p in params):
                group["lr"] = 0.0
            else:
                group["lr"] = group["base_lr"]
    return

def run_training_and_eval():
    print("\n=== FINAL TRAINING CONFIGURATION ===")
    print(f"architecture = DDPF-Net {cfg.ARCHITECTURE.upper()} | output = {cfg.OUTPUT_SIZE}x{cfg.OUTPUT_SIZE} | consistency = {cfg.CONSISTENCY_WEIGHT}")
    print(f"focal alpha = {cfg.FOCAL_ALPHA} | focal gamma = {cfg.FOCAL_GAMMA}")
    print(f"base LR = {cfg.BASE_LR:.1e} | warmup epochs = {cfg.WARMUP_EPOCHS} | min LR = {cfg.MIN_LR:.1e}")
    print(f"epochs = {cfg.EPOCHS} | early-stopping patience = {cfg.EARLY_STOPPING_PATIENCE}")
    print(f"K-fold CV = {cfg.NUM_FOLDS} folds | current fold = {cfg.CURRENT_FOLD}")
    print(f"loss weights: density={cfg.DENSITY_WEIGHT} heatmap={cfg.HEATMAP_WEIGHT} count={cfg.COUNT_WEIGHT} offset={cfg.OFFSET_WEIGHT} center={cfg.CENTER_WEIGHT}")
    print(f"checkpoint EMA alpha = {cfg.CHECKPOINT_EMA_ALPHA}")
    print(f"TTA for final evaluation = {'ENABLED' if cfg.USE_TTA_FOR_TEST else 'DISABLED'}")
    print(f"output directory = {cfg.CHECKPOINT_DIR}")
    print(f"epoch metrics csv = {cfg.EPOCH_METRICS_CSV}\n")

    print("[INIT] Building dataloaders...", flush=True)
    train_loader, valid_loader, test_loader, train_dataset, val_dataset, test_dataset = build_dataloaders()

    print("\n--- Initialising model, optimiser, scheduler, and loss ---", flush=True)
    if cfg.ARCHITECTURE == "v1" and cfg.LOCALIZATION_TARGET_SCALE != 1:
        raise ValueError("V1 has a fixed localization output scale of one")
    model = build_model(cfg.ARCHITECTURE, pretrained=True, shared_channels=256).to(cfg.DEVICE) if cfg.ARCHITECTURE == "v1" else build_model(cfg.ARCHITECTURE, pretrained=True).to(cfg.DEVICE)

    model.freeze_early_stages()

    no_decay = set()
    import torch.nn as nn
    for mn, m in model.named_modules():
        if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
            for pn, p in m.named_parameters():
                no_decay.add(f"{mn}.{pn}" if mn else pn)

    backbone_lr = float(getattr(cfg, "BACKBONE_LR", 5e-5))
    early_stage_params, late_backbone_params, head_params = [], [], []
    for name, param in model.named_parameters():
        param.requires_grad = True
        is_bias_or_norm = name.endswith(".bias") or name in no_decay
        group = {"params": [param], "weight_decay": 0.0 if is_bias_or_norm else cfg.WEIGHT_DECAY}

        if any(name.startswith(f"encoder.backbone.{p}") for p in ["patch_embed", "layers.0", "layers.1"]):
            group["lr"] = 0.0
            group["is_backbone"] = True
            group["is_early_backbone"] = True
            early_stage_params.append(group)
        elif name.startswith("encoder"):
            group["lr"] = backbone_lr
            group["is_backbone"] = True
            group["is_early_backbone"] = False
            late_backbone_params.append(group)
        else:
            group["lr"] = cfg.LR
            group["is_backbone"] = False
            group["is_early_backbone"] = False
            head_params.append(group)

    optimizer = AdamW(early_stage_params + late_backbone_params + head_params)
    for group in optimizer.param_groups:
        group["base_lr"] = group["lr"]
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, cfg.EPOCHS - cfg.WARMUP_EPOCHS), eta_min=cfg.MIN_LR)
    amp_dtype = torch.bfloat16 if (cfg.DEVICE.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler(enabled=(cfg.DEVICE.type == 'cuda' and amp_dtype == torch.float16))
    ema_decay = float(getattr(cfg, "MODEL_EMA_DECAY", 0.0))
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None
    criterion = DDPFLoss(
        density_weight=cfg.DENSITY_WEIGHT,
        heatmap_weight=cfg.HEATMAP_WEIGHT,
        count_weight=cfg.COUNT_WEIGHT,
        pyramid_count_weight=getattr(cfg, "PYRAMID_COUNT_WEIGHT", 0.0),
        pyramid_levels=getattr(cfg, "PYRAMID_LEVELS", (2, 4, 8, 16)),
        count_normalizer=cfg.COUNT_NORMALIZER,
        consistency_weight=cfg.CONSISTENCY_WEIGHT,
        focal_alpha=cfg.FOCAL_ALPHA,
        focal_gamma=cfg.FOCAL_GAMMA,
        density_bg_weight=getattr(cfg, "DENSITY_BG_WEIGHT", 0.30),
        heatmap_bg_weight=cfg.HEATMAP_BG_WEIGHT,
        offset_weight=cfg.OFFSET_WEIGHT,
        center_weight=cfg.CENTER_WEIGHT,
        ot_weight=cfg.OT_WEIGHT,
        hard_negative_ratio=cfg.HARD_NEGATIVE_RATIO,
        hard_negative_min=cfg.HARD_NEGATIVE_MIN,
    )

    cuda_readiness_check(model, {}, train_loader, valid_loader, test_loader)

    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    best_combined_score = -float("inf")
    best_mae = float("inf")
    best_f1 = 0.0
    ema_mae = None
    best_conf_threshold = cfg.ACTIVE_PEAK_THRESHOLD
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": [], "mae": [], "rmse": [], "lr": []}

    start_epoch = 0
    if os.path.exists(cfg.LATEST_SAVE_PATH):
        print(f"[Resume] Found latest checkpoint: {cfg.LATEST_SAVE_PATH}")
        ckpt = torch.load(cfg.LATEST_SAVE_PATH, map_location=cfg.DEVICE, weights_only=False)
        ckpt_cfg = ckpt.get("config", {})
        same_objective = ckpt_cfg.get("training_objective_version") == cfg.TRAINING_OBJECTIVE_VERSION
        same_arch = ckpt_cfg.get("architecture", "v1") == cfg.ARCHITECTURE
        if same_arch and same_objective:
            model.load_state_dict(ckpt["model_state_dict"])
            if ema is not None and "ema_state_dict" in ckpt:
                ema.ema.load_state_dict(ckpt["ema_state_dict"])
                ema.updates = int(ckpt.get("ema_updates", 0))
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch         = ckpt.get("epoch", 0)
            best_combined_score = ckpt.get("best_combined_score", best_combined_score)
            best_mae            = ckpt.get("best_mae", best_mae)
            best_f1             = ckpt.get("best_f1", best_f1)
            ema_mae             = ckpt.get("ema_mae", ema_mae)
            best_conf_threshold = ckpt.get("best_conf_threshold", best_conf_threshold)
            epochs_no_improve   = ckpt.get("epochs_no_improve", epochs_no_improve)
            history             = ckpt.get("history", history)
            set_active_checkpoint_threshold(ckpt)
            print(f"[Resume] Resuming from epoch {start_epoch + 1} | "
                  f"best MAE={best_mae:.3f} F1={best_f1:.3f} "
                  f"EMA MAE={ema_mae if ema_mae is not None else 'N/A'} "
                  f"Patience={epochs_no_improve}/{cfg.EARLY_STOPPING_PATIENCE}")
            if os.path.exists(cfg.EPOCH_METRICS_CSV):
                print(f"[Resume] Appending new epochs to {cfg.EPOCH_METRICS_CSV}")
        else:
            print(f"[Fresh Start] Ignoring incompatible checkpoint (arch={ckpt_cfg.get('architecture')}, "
                  f"objective_v={ckpt_cfg.get('training_objective_version')} vs {cfg.TRAINING_OBJECTIVE_VERSION}).")
        del ckpt
    else:
        print("[Fresh Start] Training begins at epoch 1.")

    apply_stage_freeze(model, optimizer, stage2=False)

    UNFREEZE_EPOCH = 5
    if start_epoch >= UNFREEZE_EPOCH:
        for idx, group in enumerate(optimizer.param_groups):
            if group.get("is_early_backbone", False):
                group["lr"] = backbone_lr
                group["base_lr"] = backbone_lr
                if idx < len(scheduler.base_lrs):
                    scheduler.base_lrs[idx] = backbone_lr
        print(f"[Resume] Early backbone already unfrozen at epoch {start_epoch + 1}.")

    for epoch in range(start_epoch, cfg.EPOCHS):
        stage_name = "training"
        criterion.dw = cfg.DENSITY_WEIGHT
        criterion.cw = cfg.COUNT_WEIGHT
        criterion.pw = getattr(cfg, "PYRAMID_COUNT_WEIGHT", 0.0)
        criterion.hw = cfg.HEATMAP_WEIGHT
        criterion.sw = cfg.CONSISTENCY_WEIGHT
        criterion.ow = cfg.OFFSET_WEIGHT
        criterion.center_weight = cfg.CENTER_WEIGHT

        if epoch == UNFREEZE_EPOCH:
            print(f"\n[Epoch {epoch+1}] Backbone early stages unfrozen and learning-rate restored ({backbone_lr:.1e}).")
            for idx, group in enumerate(optimizer.param_groups):
                if group.get("is_early_backbone", False):
                    group["lr"] = backbone_lr
                    group["base_lr"] = backbone_lr
                    if idx < len(scheduler.base_lrs):
                        scheduler.base_lrs[idx] = backbone_lr

        if epoch < cfg.WARMUP_EPOCHS:
            warmup_factor = (epoch + 1) / cfg.WARMUP_EPOCHS
            for param_group in optimizer.param_groups:
                if param_group.get('is_early_backbone', False):
                    param_group['lr'] = 0.0
                elif param_group.get('is_backbone', False):
                    param_group['lr'] = backbone_lr * warmup_factor
                else:
                    param_group['lr'] = cfg.LR * warmup_factor

        train_stats = train_one_epoch(model, train_loader, optimizer, criterion, cfg.DEVICE, scaler, ema=ema)
        eval_model = ema.ema if ema is not None else model
        val_stats = validate(eval_model, valid_loader, criterion, cfg.DEVICE)

        if epoch >= cfg.WARMUP_EPOCHS:
            scheduler.step()
        
        current_lr = cfg.LR
        for group in optimizer.param_groups:
            if not group.get('is_backbone', False):
                current_lr = group['lr']
                break

        history["train_loss"].append(train_stats["loss"])
        history["val_loss"].append(val_stats["loss"])
        history["mae"].append(val_stats["MAE"])
        history["rmse"].append(val_stats["RMSE"])
        history["lr"].append(current_lr)

        vs = val_stats

        gt_s   = vs.get("sample_gt", np.array([]))
        pred_s = vs.get("sample_pred", np.array([]))
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        print(f"[{ts}] Epoch {epoch + 1}/{cfg.EPOCHS} [{stage_name}] | "
              f"Train Loss={train_stats['loss']:.3f} | "
              f"Val Loss={vs['loss']:.3f} | "
              f"MAE={vs['MAE']:.1f} | "
              f"RMSE={vs['RMSE']:.1f} | "
              f"Prec={vs['precision']:.3f} | "
              f"Rec={vs['recall']:.3f} | "
              f"F1={vs['f1']:.3f} (th={vs['best_thresh']:.2f}) | "
              f"LR={current_lr:.2e}")
        sample_gt_str = np.array2string(np.round(gt_s, 1), separator=", ")
        sample_pred_str = np.array2string(np.round(pred_s, 1), separator=", ")

        if cfg.DEVICE.type == "cuda":
            _recover_cuda_after_oom(cfg.DEVICE)

        config_dict = {
            "BATCH_SIZE": cfg.BATCH_SIZE,
            "BASE_LR": cfg.BASE_LR,
            "backbone_lr": backbone_lr,
            "WARMUP_EPOCHS": cfg.WARMUP_EPOCHS,
            "MIN_LR": cfg.MIN_LR,
            "EPOCHS": cfg.EPOCHS,
            "training_objective_version": cfg.TRAINING_OBJECTIVE_VERSION,
            "OUTPUT_SIZE": cfg.OUTPUT_SIZE,
            "eval_image_size": getattr(cfg, "EVAL_IMAGE_SIZE", cfg.IMAGE_SIZE),
            "train_crop_from_full": getattr(cfg, "TRAIN_CROP_FROM_FULL", False),
            "EARLY_STOPPING_PATIENCE": cfg.EARLY_STOPPING_PATIENCE,
            "HEATMAP_WEIGHT": cfg.HEATMAP_WEIGHT,
            "CONSISTENCY_WEIGHT": cfg.CONSISTENCY_WEIGHT,
            "MIN_SIGMA": cfg.MIN_SIGMA,
            "MAX_SIGMA": cfg.MAX_SIGMA,
            "HEATMAP_MIN_SIGMA": cfg.HEATMAP_MIN_SIGMA,
            "HEATMAP_MAX_SIGMA": cfg.HEATMAP_MAX_SIGMA,
            "MIN_DISTANCE": cfg.MIN_DISTANCE,
            "BORDER_MASK": cfg.BORDER_MASK,
            "train_full_image": cfg.TRAIN_FULL_IMAGE,
            "DENSITY_WEIGHT": cfg.DENSITY_WEIGHT,
            "COUNT_WEIGHT": cfg.COUNT_WEIGHT,
            "pyramid_count_weight": getattr(cfg, "PYRAMID_COUNT_WEIGHT", 0.0),
            "OFFSET_WEIGHT": cfg.OFFSET_WEIGHT,
            "CENTER_WEIGHT": cfg.CENTER_WEIGHT,
            "architecture": cfg.ARCHITECTURE,
            "experiment": cfg.EXPERIMENT_NAME,
            "gaussian_preset": cfg.GAUSSIAN_PRESET,
            "count_normalizer": cfg.COUNT_NORMALIZER,
            "ot_weight": cfg.OT_WEIGHT,
            "ot_downsample": cfg.OT_DOWNSAMPLE,
            "localization_target_scale": cfg.LOCALIZATION_TARGET_SCALE,
            "v2_dedicated_localization": cfg.V2_DEDICATED_LOCALIZATION,
            "v2_density_guided_localization": getattr(cfg, "V2_DENSITY_GUIDED_LOCALIZATION", False),
            "v2_localization_head_channels": tuple(cfg.V2_LOCALIZATION_HEAD_CHANNELS),
            "v2_global_count_gate": cfg.V2_GLOBAL_COUNT_GATE,
            "v2_density_activation": getattr(cfg, "V2_DENSITY_ACTIVATION", "relu"),
            "hard_negative_ratio": cfg.HARD_NEGATIVE_RATIO,
            "localization_matching": cfg.LOCALIZATION_MATCHING,
        }

        eval_state_dict = eval_model.state_dict()
        ckpt_payload = {
            "epoch": epoch + 1,
            "model_state_dict": eval_state_dict,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_combined_score": best_combined_score,
            "best_mae": best_mae,
            "best_f1": best_f1,
            "ema_mae": ema_mae,
            "best_conf_threshold": best_conf_threshold,
            "epochs_no_improve": epochs_no_improve,
            "history": history,
            "config": config_dict,
        }

        if ema_mae is None:
            ema_mae = vs["MAE"]
        else:
            ema_mae = cfg.CHECKPOINT_EMA_ALPHA * vs["MAE"] + (1 - cfg.CHECKPOINT_EMA_ALPHA) * ema_mae

        overall_score = compute_balanced_score(ema_mae, vs["f1"])
        score_improved = overall_score > best_combined_score + cfg.IMPROVEMENT_EPS
        ckpt_payload.update({
            "best_combined_score": best_combined_score,
            "best_mae": best_mae,
            "best_f1": best_f1,
            "ema_mae": ema_mae,
            "best_conf_threshold": best_conf_threshold,
        })
        
        print(f"  EMA MAE: {ema_mae:.3f} | Balanced Score: {overall_score:.4f}")

        if vs["MAE"] < best_mae:
            best_mae = vs["MAE"]
            ckpt_payload["best_mae"] = best_mae
            torch.save(ckpt_payload, cfg.BEST_MAE_SAVE_PATH)
        if vs["f1"] > best_f1:
            best_f1 = vs["f1"]
            ckpt_payload["best_f1"] = best_f1
            torch.save(ckpt_payload, cfg.BEST_F1_SAVE_PATH)

        if score_improved:
            best_combined_score = overall_score
            best_conf_threshold = vs["best_thresh"]
            epochs_no_improve = 0

            ckpt_payload.update({
                "best_combined_score": best_combined_score,
                "best_conf_threshold": best_conf_threshold,
                "ema_mae": ema_mae,
                "epochs_no_improve": epochs_no_improve,
            })

            torch.save(ckpt_payload, cfg.BEST_BALANCED_SAVE_PATH)

            print("\n  [+] *** BEST BALANCED MODEL SAVED ***")
            print(f"      Score : {overall_score:.4f}")
            print(f"      MAE   : {vs['MAE']:.3f}")
            print(f"      F1    : {vs['f1']:.4f}")

        else:
            epochs_no_improve += 1
            print(f"  [-] Balanced model not improved. Patience: {epochs_no_improve}/{cfg.EARLY_STOPPING_PATIENCE}")

        # Save live weights + EMA state to latest_ddpfnet.pth so resume continues cleanly.
        latest_payload = dict(ckpt_payload)
        latest_payload.update({
            "model_state_dict": model.state_dict(),
            "best_combined_score": best_combined_score,
            "best_mae": best_mae,
            "best_f1": best_f1,
            "ema_mae": ema_mae,
            "best_conf_threshold": best_conf_threshold,
            "epochs_no_improve": epochs_no_improve,
        })
        if ema is not None:
            latest_payload["ema_state_dict"] = eval_state_dict
            latest_payload["ema_updates"] = ema.updates
        torch.save(latest_payload, cfg.LATEST_SAVE_PATH)

        log_epoch_metrics_csv({
            "timestamp": ts,
            "epoch": epoch + 1,
            "epochs_total": cfg.EPOCHS,
            "train_loss": train_stats["loss"],
            "train_density_loss": train_stats["density_loss"],
            "train_heatmap_loss": train_stats["heatmap_loss"],
            "train_count_loss": train_stats["count_loss"],
            "train_count_abs": train_stats["count_loss_absolute"],
            "train_ot_loss": train_stats["ot_loss"],
            "train_predicted_count": train_stats["predicted_count"],
            "train_ground_truth_count": train_stats["ground_truth_count"],
            "train_offset_loss": train_stats["offset_loss"],
            "val_loss": vs["loss"],
            "val_count_abs": vs["count_loss_absolute"],
            "val_predicted_count": vs["loss_predicted_count"],
            "val_ground_truth_count": vs["loss_ground_truth_count"],
            "MAE": vs["MAE"],
            "RMSE": vs["RMSE"],
            "R2": vs["R2"],
            "Pearson": vs["Pearson"],
            "precision": vs["precision"],
            "recall": vs["recall"],
            "f1": vs["f1"],
            "best_thresh": vs["best_thresh"],
            "count_ratio": vs["count_ratio"],
            "peak_ratio": vs["peak_ratio"],
            "lr": current_lr,
            "sample_gt": sample_gt_str,
            "sample_pred": sample_pred_str,
            "ema_mae": ema_mae,
            "balanced_score": overall_score,
            "best_model_saved": int(score_improved),
            "epochs_no_improve": epochs_no_improve,
        })

        if epochs_no_improve >= cfg.EARLY_STOPPING_PATIENCE:
            print(f"\n[Early Stopping] No improvement for {cfg.EARLY_STOPPING_PATIENCE} epochs. Stopping at Epoch {epoch + 1}.")
            break

    print("\n" + "=" * 70)
    print("Training Finished.")
    print(f"Best Validation Score: {best_combined_score:.3f} | Best MAE: {best_mae:.3f} | Best F1: {best_f1:.3f}")
    print("=" * 70)

    if cfg.RUN_FINAL_TEST:
        if os.path.exists(cfg.BEST_MAE_SAVE_PATH):
            print("\n[Final evaluation] Evaluating best-MAE checkpoint on test split...")
            best_mae_ckpt = torch.load(cfg.BEST_MAE_SAVE_PATH, map_location="cpu", weights_only=False)
            eval_target = ema.ema if ema is not None else model
            eval_target.load_state_dict(best_mae_ckpt["model_state_dict"])
            set_active_checkpoint_threshold(best_mae_ckpt)
            del best_mae_ckpt
            evaluate_model(eval_target, test_loader, cfg.DEVICE, use_tta=cfg.USE_TTA_FOR_TEST)
            del eval_target

        diagnostics_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diagnose_fin_try.py")
        diag_ckpt = cfg.BEST_BALANCED_SAVE_PATH if os.path.exists(cfg.BEST_BALANCED_SAVE_PATH) else cfg.BEST_MAE_SAVE_PATH
        # Free training VRAM, pinned buffers, and persistent DataLoader workers
        # before spawning a second CUDA Python subprocess for diagnostics.
        model = ema = eval_model = optimizer = scheduler = scaler = criterion = None
        train_loader = valid_loader = test_loader = None
        _recover_cuda_after_oom(cfg.DEVICE)
        subprocess.check_call([
            sys.executable, diagnostics_script,
            "--checkpoint", diag_ckpt,
            "--output-dir", cfg.DIAGNOSTICS_DIR,
        ])
    else:
        print("[Final evaluation] Skipped: RUN_FINAL_TEST=False (validation-only ablation).")
    return True
