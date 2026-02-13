"""Ablation KFold training aligned with mainline data config and split."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import KFold
from tensorflow.keras.callbacks import ModelCheckpoint
from tqdm import tqdm

# Allow running as a direct script: python ablation/train_kfold.py ...
if __package__ is None or __package__ == "":
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ablation.kfold_common import (
    build_model,
    collect_pairs,
    load_yaml,
    preprocess_image_and_mask,
)
from ablation.metrics import mIoU


def train_one_fold(
    fold_number,
    train_idx,
    val_idx,
    images,
    masks,
    image_size,
    model_name,
    learning_rate,
    epochs,
    batch_size,
    save_root,
):
    print(f"\n{'=' * 60}")
    print(f"Fold {fold_number}: Train {len(train_idx)} | Val {len(val_idx)}")
    print(f"{'=' * 60}")

    x_train, y_train = [], []
    x_val, y_val = [], []

    print("Loading train fold data...")
    for i in tqdm(train_idx):
        x, y = preprocess_image_and_mask(images[i], masks[i], image_size=image_size)
        x_train.append(x)
        y_train.append(y)

    print("Loading val fold data...")
    for i in tqdm(val_idx):
        x, y = preprocess_image_and_mask(images[i], masks[i], image_size=image_size)
        x_val.append(x)
        y_val.append(y)

    x_train = np.array(x_train, dtype=np.float32)
    y_train = np.array(y_train, dtype=np.float32)
    x_val = np.array(x_val, dtype=np.float32)
    y_val = np.array(y_val, dtype=np.float32)

    model = build_model(model_name, image_size=image_size)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy", mIoU],
    )

    run_dir = save_root / model_name.replace("+", "plus") / f"fold{fold_number}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_cb = ModelCheckpoint(
        str(run_dir / "best.h5"), monitor="val_loss", save_best_only=True, verbose=1
    )
    tb_cb = tf.keras.callbacks.TensorBoard(log_dir=str(run_dir / "tb"), write_graph=True)

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
        callbacks=[checkpoint_cb, tb_cb],
    )

    with open(run_dir / "history.json", "w") as f:
        json.dump(history.history, f, indent=2)
    print(f"Fold {fold_number} done. Outputs: {run_dir}")
    tf.keras.backend.clear_session()


def run_ablation(ablation_cfg_path, model_name):
    ab_cfg = load_yaml(ablation_cfg_path)
    base_cfg_path = ab_cfg["base_config"]
    base_cfg = load_yaml(base_cfg_path)

    seed = int(base_cfg["project"]["seed"])
    np.random.seed(seed)
    tf.random.set_seed(seed)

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

    def _pick(override_value, default_value):
        return default_value if override_value is None else override_value

    epochs = int(_pick(ab_cfg["ablation"].get("epochs"), base_cfg["training"]["epochs"]))
    batch_size = int(
        _pick(ab_cfg["ablation"].get("batch_size"), base_cfg["training"]["batch_size"])
    )
    learning_rate = float(
        _pick(ab_cfg["ablation"].get("learning_rate"), base_cfg["training"]["learning_rate"])
    )

    images, masks = collect_pairs(image_dir, mask_dir)
    if not images:
        raise ValueError(f"No image/mask pairs found in {image_dir} / {mask_dir}")

    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(kfold.split(range(len(images))))
    print(f"Ablation model: {model_name}")
    print(f"Base config: {base_cfg_path}")
    save_root = Path(ab_cfg["ablation"]["save_root"])
    print(f"Pairs: {len(images)} | Splits: {n_splits}")
    print(f"Run all folds: {run_all_folds}")

    if run_all_folds:
        fold_ids = list(range(1, n_splits + 1))
    else:
        if fold_index < 1 or fold_index > len(folds):
            raise ValueError(f"fold_index must be in [1, {len(folds)}], got {fold_index}")
        fold_ids = [fold_index]

    for fid in fold_ids:
        train_idx, val_idx = folds[fid - 1]
        train_one_fold(
            fold_number=fid,
            train_idx=train_idx,
            val_idx=val_idx,
            images=images,
            masks=masks,
            image_size=image_size,
            model_name=model_name,
            learning_rate=learning_rate,
            epochs=epochs,
            batch_size=batch_size,
            save_root=save_root,
        )

    print("Ablation run finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ablation KFold training")
    parser.add_argument("--config", default="configs/ablation.yaml")
    parser.add_argument("--model", choices=["UNet", "UNet3+"], required=True)
    args = parser.parse_args()
    run_ablation(args.config, args.model)
