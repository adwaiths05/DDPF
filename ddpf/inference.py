"""Checkpoint-aware image/folder inference for DDPF-Net V1 and V2."""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

try:  # supports both `python inference.py` and `python -m ddpf.inference`
    import config as cfg
    from evaluation import predict_scene
    from models import architecture_from_state_dict, build_model, load_compatible_state_dict
    from utils import extract_points, localization_geometry, set_active_checkpoint_threshold
except ImportError:  # pragma: no cover
    from . import config as cfg
    from .evaluation import predict_scene
    from .models import architecture_from_state_dict, build_model, load_compatible_state_dict
    from .utils import extract_points, localization_geometry, set_active_checkpoint_threshold


def resolve_checkpoint_path(ckpt=None):
    if ckpt:
        return ckpt
    candidates = [
        Path(__file__).resolve().parent / "fin_try_v2_tiled" / "best_balanced_ddpfnet.pth",
        Path(__file__).resolve().parent / "fin_try_v2" / "best_balanced_ddpfnet.pth",
        Path(__file__).resolve().parent / "fin_try" / "best_balanced_ddpfnet.pth",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(candidates[0])


def load_model(checkpoint_path):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    architecture = architecture_from_state_dict(state_dict, checkpoint.get("config", {}).get("architecture"))
    model_kwargs = {}
    if architecture == "v2":
        saved = checkpoint.get("config", {})
        if "eval_image_size" in saved:
            cfg.EVAL_IMAGE_SIZE = int(saved["eval_image_size"])
        if "train_crop_from_full" in saved:
            cfg.TRAIN_CROP_FROM_FULL = bool(saved["train_crop_from_full"])
        model_kwargs = {"localization_target_scale": saved.get("localization_target_scale", 1),
                        "dedicated_localization": saved.get("v2_dedicated_localization", True),
                        "localization_head_channels": tuple(saved.get("v2_localization_head_channels", cfg.V2_LOCALIZATION_HEAD_CHANNELS)),
                        "global_count_gate": saved.get("v2_global_count_gate", False),
                        "density_activation": saved.get("v2_density_activation", "softplus")}
    model = build_model(architecture, pretrained=False, **model_kwargs).to(device)
    result, loaded = load_compatible_state_dict(model, state_dict)
    if not loaded:
        raise RuntimeError("No checkpoint tensors match the selected DDPF model")
    if architecture in {"v1", "legacy"} and (result.missing_keys or result.unexpected_keys):
        raise RuntimeError(f"Incompatible {architecture} checkpoint: missing={result.missing_keys}, unexpected={result.unexpected_keys}")
    set_active_checkpoint_threshold(checkpoint)
    model.eval()
    return model, device, checkpoint


def preprocess_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image could not be read: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original_h, original_w = image.shape[:2]
    target_long = int(getattr(cfg, "EVAL_IMAGE_SIZE", cfg.IMAGE_SIZE)) if getattr(cfg, "TRAIN_CROP_FROM_FULL", False) else cfg.IMAGE_SIZE
    scale = target_long / max(original_h, original_w)
    new_w, new_h = int(round(original_w * scale)), int(round(original_h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_h = max(0, cfg.IMAGE_SIZE - new_h)
    pad_w = max(0, cfg.IMAGE_SIZE - new_w)
    padded = cv2.copyMakeBorder(resized, 0, pad_h, 0, pad_w,
                                cv2.BORDER_CONSTANT, value=(0, 0, 0)) if (pad_h > 0 or pad_w > 0) else resized
    tensor = padded.astype(np.float32) / 255.0
    tensor = (tensor - np.asarray((0.485, 0.456, 0.406), dtype=np.float32)) / np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
    return image, torch.from_numpy(tensor.transpose(2, 0, 1)).unsqueeze(0), scale, (original_h, original_w)


def build_json_payload(image_name, density_map, heatmap_logits, offset_map, scale,
                       original_h, original_w, threshold, min_distance):
    density_count = float(density_map.sum() / cfg.DENSITY_SCALE)
    heatmap = 1.0 / (1.0 + np.exp(-heatmap_logits))
    # Offsets remain signed end-to-end: no [0, 1] clipping is applied here.
    loc_geometry = localization_geometry()
    points = extract_points(heatmap, offset_map, threshold, min_distance, loc_geometry["border_mask"])
    loc_scale_y = heatmap.shape[0] / density_map.shape[0]
    loc_scale_x = heatmap.shape[1] / density_map.shape[1]
    heads = [
        {"x": round(float(x / loc_scale_x / scale), 2),
         "y": round(float(y / loc_scale_y / scale), 2),
         "confidence": round(float(heatmap[int(np.clip(round(y), 0, heatmap.shape[0] - 1)),
                                            int(np.clip(round(x), 0, heatmap.shape[1] - 1))]), 3)}
        for x, y in points
        if 0 <= x / loc_scale_x < density_map.shape[1] and 0 <= y / loc_scale_y < density_map.shape[0]
    ]
    return {
        "image_file": image_name,
        "original_resolution": f"{original_w}x{original_h}",
        "overall_metrics": {"density_based_count": round(density_count, 2),
                            "localization_based_count": len(heads)},
        "postprocessing": {"threshold": threshold, "min_distance": min_distance,
                           "offset_convention": "signed rounded-centre residual"},
        "detected_heads": heads,
    }


@torch.no_grad()
def process_image(image_path, model, device, threshold, min_distance):
    _, tensor, scale, (original_h, original_w) = preprocess_image(image_path)
    tensor = tensor.to(device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    outputs = predict_scene(model, tensor, device, amp_dtype, use_tta=bool(getattr(cfg, "USE_TTA_FOR_TEST", False)))
    return build_json_payload(
        Path(image_path).name, outputs["density"][0, 0].float().cpu().numpy(),
        outputs["heatmap_logits"][0, 0].float().cpu().numpy(), outputs["offset"][0].float().cpu().numpy(),
        scale, original_h, original_w, threshold, min_distance,
    )


def run(input_path, checkpoint_path=None, threshold=None, min_distance=None, output_root="inference_json_results"):
    resolved = resolve_checkpoint_path(checkpoint_path)
    model, device, checkpoint = load_model(resolved)
    threshold = cfg.ACTIVE_PEAK_THRESHOLD if threshold is None else threshold
    min_distance = localization_geometry()["min_distance"] if min_distance is None else min_distance
    source = Path(input_path)
    images = [source] if source.is_file() else sorted(
        p for p in source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    )
    if not images:
        raise FileNotFoundError(f"No images found at: {input_path}")
    output_dir = Path(output_root) / source.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for image in images:
        result = process_image(str(image), model, device, threshold, min_distance)
        (output_dir / f"result_{image.stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        results.append(result)
    summary = {"checkpoint": resolved, "architecture": architecture_from_state_dict(checkpoint.get("model_state_dict", checkpoint), checkpoint.get("config", {}).get("architecture")), "results": results}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run DDPF-Net V1/V2 inference and save JSON results")
    parser.add_argument("--input", required=True)
    parser.add_argument("--ckpt")
    parser.add_argument("--thresh", type=float, default=None)
    parser.add_argument("--min-dist", type=int, default=None)
    parser.add_argument("--output-root", default="inference_json_results")
    args = parser.parse_args()
    run(args.input, args.ckpt, args.thresh, args.min_dist, args.output_root)
