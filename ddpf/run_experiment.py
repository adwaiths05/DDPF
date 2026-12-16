"""Run a named, reproducible DDPF experiment described by a JSON manifest."""
import argparse
import json
import os
from pathlib import Path

import config as cfg


def set_output_directory(directory):
    cfg.CHECKPOINT_DIR = directory
    cfg.BEST_F1_SAVE_PATH = os.path.join(directory, "best_f1_ddpfnet.pth")
    cfg.BEST_MAE_SAVE_PATH = os.path.join(directory, "best_mae_ddpfnet.pth")
    cfg.BEST_BALANCED_SAVE_PATH = os.path.join(directory, "best_balanced_ddpfnet.pth")
    cfg.LATEST_SAVE_PATH = os.path.join(directory, "latest_ddpfnet.pth")
    cfg.EPOCH_METRICS_CSV = os.path.join(directory, "epoch_metrics.csv")
    cfg.DIAGNOSTICS_DIR = os.path.join(directory, "diagnostics")


def main(manifest_path, experiment_name):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    experiment = manifest["experiments"][experiment_name]
    for key, value in experiment.get("settings", {}).items():
        if not hasattr(cfg, key):
            raise KeyError(f"Unknown config key in manifest: {key}")
        setattr(cfg, key, value)
    cfg.EXPERIMENT_NAME = experiment_name
    set_output_directory(experiment["checkpoint_dir"])
    from engine import run_training_and_eval  # imports after configuration is frozen
    run_training_and_eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a controlled DDPF-Net experiment")
    parser.add_argument("--manifest", default="experiments/ddpf_v2_ablation.json")
    parser.add_argument("--experiment", required=True)
    args = parser.parse_args()
    main(args.manifest, args.experiment)
