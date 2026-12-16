import os
import glob
import cv2
import numpy as np
from scipy.io import loadmat
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A

import config as cfg
from utils import generate_density_map, generate_localization_targets, count_rounded_center_collisions, localization_geometry

class ShanghaiTechDataset(Dataset):
    def __init__(self, image_dir, gt_dir, transform=None, indices=None, is_train=False):
        self.image_dir = image_dir
        self.gt_dir = gt_dir
        self.transform = transform
        self.is_train = is_train
        self.images = sorted(glob.glob(os.path.join(image_dir, "*.jpg")))
        if indices is not None:
            self.images = [self.images[i] for i in indices]
        use_tiled_crops = is_train and cfg.TRAIN_FULL_IMAGE and getattr(cfg, "TRAIN_CROP_FROM_FULL", False)
        self.crops_per_image = max(1, int(getattr(cfg, "CROPS_PER_IMAGE", 1))) if use_tiled_crops else 1
        self._gt_cache = {}

    def __len__(self):
        return len(self.images) * self.crops_per_image

    def _load_points_and_count(self, img_path):
        cached = self._gt_cache.get(img_path)
        if cached is not None:
            return cached[0].copy(), cached[1]
        img_name = os.path.basename(img_path)
        gt_name = img_name.replace("processed_", "").replace(".jpg", ".mat")
        gt_path = os.path.join(self.gt_dir, "GT_" + gt_name)
        if not os.path.exists(gt_path):
            raise FileNotFoundError(f"GT file not found: {gt_path}")
        mat = loadmat(gt_path)
        record = mat["image_info"][0, 0][0, 0]
        points = record[0].astype(np.float32)
        count = float(record[1][0, 0])
        self._gt_cache[img_path] = (points, count)
        return points.copy(), count

    def _sample_crop(self, image, points, crop_size, center_prob):
        h0, w0 = image.shape[:2]
        if h0 < crop_size or w0 < crop_size:
            pad_h = max(0, crop_size - h0)
            pad_w = max(0, crop_size - w0)
            image = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            h0, w0 = image.shape[:2]

        if len(points) > 0 and np.random.rand() < center_prob:
            rand_pt = points[np.random.randint(0, len(points))]
            min_x = max(0, int(rand_pt[0]) - crop_size + 32)
            max_x = min(w0 - crop_size, int(rand_pt[0]) - 32)
            x1 = np.random.randint(min_x, max_x + 1) if min_x <= max_x else np.random.randint(0, max(1, w0 - crop_size + 1))

            min_y = max(0, int(rand_pt[1]) - crop_size + 32)
            max_y = min(h0 - crop_size, int(rand_pt[1]) - 32)
            y1 = np.random.randint(min_y, max_y + 1) if min_y <= max_y else np.random.randint(0, max(1, h0 - crop_size + 1))
        else:
            x1 = np.random.randint(0, max(1, w0 - crop_size + 1))
            y1 = np.random.randint(0, max(1, h0 - crop_size + 1))

        x2 = x1 + crop_size
        y2 = y1 + crop_size
        image = image[y1:y2, x1:x2]
        if len(points) > 0:
            mask = (points[:, 0] >= x1) & (points[:, 0] < x2) & (points[:, 1] >= y1) & (points[:, 1] < y2)
            points = points[mask]
            points[:, 0] -= x1
            points[:, 1] -= y1
        else:
            points = np.zeros((0, 2), dtype=np.float32)
        return image, points

    def __getitem__(self, idx):
        img_path = self.images[idx % len(self.images)]
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Unable to read image: {img_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h0, w0 = image.shape[:2]
        points, count = self._load_points_and_count(img_path)

        if len(points) > 0:
            points = points.copy()
            points *= cfg.ANNOTATION_SCALE

        if self.is_train and not cfg.TRAIN_FULL_IMAGE:
            # Legacy native-resolution training crop (512x512)
            if h0 < cfg.IMAGE_SIZE or w0 < cfg.IMAGE_SIZE:
                pad_h = max(0, cfg.IMAGE_SIZE - h0)
                pad_w = max(0, cfg.IMAGE_SIZE - w0)
                image = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            image, points = self._sample_crop(image, points, cfg.IMAGE_SIZE, center_prob=0.7)
        elif cfg.TRAIN_FULL_IMAGE and getattr(cfg, "TRAIN_CROP_FROM_FULL", False):
            # Scale-matched full-scene geometry (e.g., 1024x768) for both train crops and tiled eval.
            eval_size = int(getattr(cfg, "EVAL_IMAGE_SIZE", cfg.IMAGE_SIZE))
            scale = eval_size / max(h0, w0)
            new_w, new_h = int(round(w0 * scale)), int(round(h0 * scale))
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            if len(points) > 0:
                points[:, 0] *= scale
                points[:, 1] *= scale

            if self.is_train:
                lo, hi = getattr(cfg, "SCALE_JITTER_RANGE", (1.0, 1.0))
                if (lo < 1.0 or hi > 1.0) and np.random.rand() < 0.7:
                    min_safe_s = cfg.IMAGE_SIZE / max(1, min(new_h, new_w))
                    s_lo = max(float(lo), float(min_safe_s))
                    s_hi = max(s_lo, float(hi))
                    jitter = float(np.random.uniform(s_lo, s_hi))
                    jw, jh = max(cfg.IMAGE_SIZE, int(round(new_w * jitter))), max(cfg.IMAGE_SIZE, int(round(new_h * jitter)))
                    sx, sy = jw / max(new_w, 1), jh / max(new_h, 1)
                    image = cv2.resize(image, (jw, jh), interpolation=cv2.INTER_LINEAR)
                    if len(points) > 0:
                        points[:, 0] *= sx
                        points[:, 1] *= sy
                image, points = self._sample_crop(
                    image, points, cfg.IMAGE_SIZE,
                    center_prob=float(getattr(cfg, "CROP_CENTER_PROB", 0.65)),
                )
            else:
                pad_w = max(0, cfg.IMAGE_SIZE - new_w)
                pad_h = max(0, cfg.IMAGE_SIZE - new_h)
                if pad_w > 0 or pad_h > 0:
                    image = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        else:
            scale = cfg.IMAGE_SIZE / max(h0, w0)
            new_w, new_h = int(w0 * scale), int(h0 * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            pad_w, pad_h = cfg.IMAGE_SIZE - new_w, cfg.IMAGE_SIZE - new_h
            image = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))

            if len(points) > 0:
                points[:, 0] *= scale
                points[:, 1] *= scale

        if self.transform is not None:
            if hasattr(self.transform, "keypoint_params") and self.transform.keypoint_params is not None:
                aug = self.transform(image=image, keypoints=[tuple(p) for p in points])
                image = aug["image"]
                points = np.asarray(aug["keypoints"], dtype=np.float32) if len(aug["keypoints"]) > 0 else np.zeros((0, 2), dtype=np.float32)
            else:
                aug = self.transform(image=image)
                image = aug["image"]

        cur_h, cur_w = image.shape[:2]
        out_scale = cfg.OUTPUT_SIZE / cfg.IMAGE_SIZE
        out_h, out_w = int(round(cur_h * out_scale)), int(round(cur_w * out_scale))
        out_points = points.copy()
        if len(out_points) > 0:
            out_points[:, 0] *= out_scale
            out_points[:, 1] *= out_scale
            # Keep the scalar count and every supervision target on the same
            # in-bounds annotation set (important after augmentation).
            valid = ((out_points[:, 0] >= 0) & (out_points[:, 0] < out_w) &
                     (out_points[:, 1] >= 0) & (out_points[:, 1] < out_h))
            out_points = out_points[valid]

        gaussian = cfg.GAUSSIAN_PRESETS[cfg.GAUSSIAN_PRESET]
        density = generate_density_map(
            (out_h, out_w, 3), out_points,
            min_sigma=gaussian["min_sigma"], max_sigma=gaussian["max_sigma"],
            sigma_scale=gaussian["sigma_scale"], scale=cfg.DENSITY_SCALE
        )
        loc_geometry = localization_geometry()
        hm_min_sigma = float(getattr(cfg, "HEATMAP_TARGET_MIN_SIGMA", loc_geometry["min_sigma"])) * loc_geometry["scale"]
        hm_max_sigma = float(getattr(cfg, "HEATMAP_TARGET_MAX_SIGMA", loc_geometry["max_sigma"])) * loc_geometry["scale"]
        hm_sigma_scale = float(getattr(cfg, "HEATMAP_TARGET_SIGMA_SCALE", loc_geometry["sigma_scale"]))
        heatmap, center, offset, offset_mask, localization_info = generate_localization_targets(
            (out_h, out_w), out_points,
            target_scale=cfg.LOCALIZATION_TARGET_SCALE,
            min_sigma=hm_min_sigma, max_sigma=hm_max_sigma,
            sigma_scale=hm_sigma_scale,
        )

        image = image.astype(np.float32).transpose(2, 0, 1)
        image = torch.from_numpy(image).float()
        density = torch.from_numpy(density).unsqueeze(0).float()
        heatmap = torch.from_numpy(heatmap).unsqueeze(0).float()
        center = torch.from_numpy(center).unsqueeze(0).float()
        offset = torch.from_numpy(offset).float()
        offset_mask = torch.from_numpy(offset_mask).float()
        count = torch.tensor(float(len(out_points)), dtype=torch.float32)

        return {
            "image": image, "density": density, "heatmap": heatmap, "center": center,
            "offset": offset, "offset_mask": offset_mask, "count": count,
            # points are kept in both density and localization coordinate
            # frames so evaluation cannot accidentally use the wrong scale.
            "points": out_points, "loc_points": localization_info["target_points"],
            "localization_info": localization_info,
        }

def crowd_collate(batch):
    images = torch.stack([item["image"] for item in batch], dim=0)
    densities = torch.stack([item["density"] for item in batch], dim=0)
    heatmaps = torch.stack([item["heatmap"] for item in batch], dim=0)
    centers = torch.stack([item["center"] for item in batch], dim=0)
    offsets = torch.stack([item["offset"] for item in batch], dim=0)
    offset_masks = torch.stack([item["offset_mask"] for item in batch], dim=0)
    counts = torch.stack([item["count"] for item in batch], dim=0)
    points = [item["points"] for item in batch]
    loc_points = [item["loc_points"] for item in batch]
    localization_info = [item["localization_info"] for item in batch]

    return {
        "image": images, "density": densities, "heatmap": heatmaps, "center": centers,
        "offset": offsets, "offset_mask": offset_masks, "count": counts, "points": points,
        "loc_points": loc_points, "localization_info": localization_info,
    }

def build_dataloaders(fold=None):
    fold = fold if fold is not None else cfg.CURRENT_FOLD
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        A.HueSaturationValue(p=0.2),
        A.GaussNoise(p=0.15),
        A.MotionBlur(blur_limit=3, p=0.1),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=255.0)
    ], keypoint_params=A.KeypointParams(format='xy', remove_invisible=True))

    valid_transform = A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=255.0)
    ])

    all_images = sorted(glob.glob(os.path.join(cfg.TRAIN_IMAGE_DIR, "*.jpg")))
    rng = np.random.default_rng(cfg.SEED)
    counts = []
    collision_total = 0
    point_total = 0
    for img_path in all_images:
        img_name = os.path.basename(img_path)
        gt_name = "GT_" + img_name.replace("processed_", "").replace(".jpg", ".mat")
        gt_path = os.path.join(cfg.TRAIN_GT_DIR, gt_name)
        if not os.path.exists(gt_path):
            raise FileNotFoundError(f"GT file not found for split calibration: {gt_path}")
        mat = loadmat(gt_path)
        record = mat["image_info"][0, 0][0, 0]
        counts.append(float(record[1][0, 0]))
        points = record[0].astype(np.float32)
        if len(points) > 0:
            image = cv2.imread(img_path)
            h0, w0 = image.shape[:2]
            points = points * cfg.ANNOTATION_SCALE
            points *= cfg.IMAGE_SIZE / max(h0, w0)
            points *= cfg.OUTPUT_SIZE / cfg.IMAGE_SIZE * cfg.LOCALIZATION_TARGET_SCALE
        collision_total += count_rounded_center_collisions(points)
        point_total += len(points)
    counts = np.asarray(counts, dtype=np.float32)

    if len(counts) > 1:
        bucket_edges = np.quantile(counts, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
        bucket_ids = np.digitize(counts, bucket_edges[1:-1], right=False)
        fold_assignments = np.zeros(len(all_images), dtype=int)
        for b in np.unique(bucket_ids):
            idx = np.where(bucket_ids == b)[0]
            rng.shuffle(idx)
            for i, img_idx in enumerate(idx):
                fold_assignments[img_idx] = i % cfg.NUM_FOLDS
        val_indices = sorted(np.where(fold_assignments == fold)[0].tolist())
        train_indices = sorted(np.where(fold_assignments != fold)[0].tolist())
    else:
        indices = np.arange(len(all_images))
        rng.shuffle(indices)
        split = int(0.90 * len(indices))
        train_indices = indices[:split].tolist()
        val_indices = indices[split:].tolist()

    cfg.FIXED_DATASET_MEAN_COUNT = float(np.asarray([counts[i] for i in train_indices], dtype=np.float32).mean()) if train_indices else 1.0
    cfg.COUNT_NORMALIZER = cfg.FIXED_DATASET_MEAN_COUNT

    train_dataset = ShanghaiTechDataset(image_dir=cfg.TRAIN_IMAGE_DIR, gt_dir=cfg.TRAIN_GT_DIR, transform=train_transform, indices=train_indices, is_train=True)
    val_dataset = ShanghaiTechDataset(image_dir=cfg.TRAIN_IMAGE_DIR, gt_dir=cfg.TRAIN_GT_DIR, transform=valid_transform, indices=val_indices, is_train=False)
    test_dataset = ShanghaiTechDataset(image_dir=cfg.TEST_IMAGE_DIR, gt_dir=cfg.TEST_GT_DIR, transform=valid_transform, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=cfg.NUM_WORKERS, pin_memory=True, collate_fn=crowd_collate, drop_last=True, persistent_workers=(cfg.NUM_WORKERS > 0))
    valid_loader = DataLoader(val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS, pin_memory=True, collate_fn=crowd_collate, persistent_workers=(cfg.NUM_WORKERS > 0))
    test_loader = DataLoader(test_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS, pin_memory=True, collate_fn=crowd_collate, persistent_workers=(cfg.NUM_WORKERS > 0))

    return train_loader, valid_loader, test_loader, train_dataset, val_dataset, test_dataset
