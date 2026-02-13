"""Evaluate TensorFlow ablation models with mainline-aligned KFold splits."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import KFold
from tqdm import tqdm

# Allow running as a direct script: python ablation/evaluate_kfold.py ...
if __package__ is None or __package__ == "":
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils.metrics import calculate_multiclass_metrics, convert_to_native
from ablation.kfold_common import collect_pairs, load_yaml, preprocess_image_and_mask


def evaluate_fold(model_path, val_idx, images, masks, image_size, batch_size):
    model = tf.keras.models.load_model(model_path, compile=False)

    x_val, y_val = [], []
    for i in tqdm(val_idx, desc=f"Loading val set ({len(val_idx)})"):
        x, y = preprocess_image_and_mask(images[i], masks[i], image_size=image_size)
        x_val.append(x)
        y_val.append(y)

    x_val = np.array(x_val, dtype=np.float32)
    y_val = np.array(y_val, dtype=np.float32)

    pred_prob = model.predict(x_val, batch_size=batch_size, verbose=0)
    pred_cls = np.argmax(pred_prob, axis=-1)
    gt_cls = np.argmax(y_val, axis=-1)

    avg_metrics, class_metrics = calculate_multiclass_metrics(pred_cls, gt_cls, num_classes=2)
    tf.keras.backend.clear_session()
    return avg_metrics, class_metrics, len(val_idx)


def run_ablation_evaluate(ablation_cfg_path, model_name):
    ab_cfg = load_yaml(ablation_cfg_path)
    base_cfg = load_yaml(ab_cfg["base_config"])

    seed = int(base_cfg["project"]["seed"])
    image_dir = base_cfg["data"]["image_path"]
    mask_dir = base_cfg["data"]["mask_path"]
    image_size = base_cfg["data"].get("image_size")
    if image_size is None:
        image_size = int(ab_cfg["ablation"]["fallback_image_size"])
    else:
        image_size = int(image_size)

    n_splits = int(base_cfg["training"]["n_splits"])
    fold_index = int(ab_cfg["ablation"]["fold_index"])
    run_all_folds = bool(ab_cfg["ablation"].get("run_all_folds", False))
    batch_size = int(
        base_cfg["training"]["batch_size"]
        if ab_cfg["ablation"].get("batch_size") is None
        else ab_cfg["ablation"]["batch_size"]
    )

    images, masks = collect_pairs(image_dir, mask_dir)
    if not images:
        raise ValueError(f"No image/mask pairs found in {image_dir} / {mask_dir}")

    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(kfold.split(range(len(images))))

    if run_all_folds:
        fold_ids = list(range(1, n_splits + 1))
    else:
        if fold_index < 1 or fold_index > len(folds):
            raise ValueError(f"fold_index must be in [1, {len(folds)}], got {fold_index}")
        fold_ids = [fold_index]

    save_root = Path(ab_cfg["ablation"]["save_root"])
    model_dir = save_root / model_name.replace("+", "plus")

    all_fold_results = []
    for fid in fold_ids:
        _, val_idx = folds[fid - 1]
        ckpt = model_dir / f"fold{fid}" / "best.h5"
        if not ckpt.exists():
            print(f"Warning: Missing checkpoint for fold {fid}: {ckpt}")
            continue

        print(f"\nEvaluating fold {fid} with {ckpt}")
        avg_metrics, class_metrics, n_val = evaluate_fold(
            str(ckpt), val_idx, images, masks, image_size, batch_size
        )
        print(
            f"Fold {fid} - Precision: {avg_metrics['precision']:.4f}, "
            f"Recall: {avg_metrics['recall']:.4f}, F1: {avg_metrics['f1']:.4f}, "
            f"IoU: {avg_metrics['iou']:.4f}, Acc: {avg_metrics['accuracy']:.4f}"
        )

        all_fold_results.append(
            {
                "fold": fid,
                "num_samples": n_val,
                "avg_metrics": convert_to_native(avg_metrics),
                "class_metrics": convert_to_native(class_metrics),
            }
        )

    if not all_fold_results:
        raise ValueError("No fold evaluated successfully. Check ablation checkpoints.")

    metric_names = ["precision", "recall", "f1", "iou", "accuracy"]
    summary_avg = {}
    summary_std = {}
    for m in metric_names:
        vals = [f["avg_metrics"][m] for f in all_fold_results]
        summary_avg[m] = float(np.mean(vals))
        summary_std[m] = float(np.std(vals))

    print("\nAblation evaluation summary:")
    for m in metric_names:
        print(f"{m:>9}: {summary_avg[m]:.4f} +/- {summary_std[m]:.4f}")

    summary = {
        "model": model_name,
        "base_config": ab_cfg["base_config"],
        "n_splits": n_splits,
        "run_all_folds": run_all_folds,
        "fold_results": all_fold_results,
        "average_metrics": {m: {"mean": summary_avg[m], "std": summary_std[m]} for m in metric_names},
    }

    out_path = model_dir / "evaluation_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ablation KFold evaluation")
    parser.add_argument("--config", default="configs/ablation.yaml")
    parser.add_argument("--model", choices=["UNet", "UNet3+"], required=True)
    args = parser.parse_args()
    run_ablation_evaluate(args.config, args.model)
