"""Shared utilities for ablation KFold training/evaluation."""
from pathlib import Path

import cv2 as cv
import numpy as np
import yaml

from ablation.models.unet import Unet as create_unet
from ablation.models.unet3plus import Unet as create_unet3plus


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def collect_pairs(image_dir, mask_dir):
    """Collect paired .jpg image and .png mask paths with deterministic order."""
    image_dir = Path(image_dir)
    mask_dir = Path(mask_dir)
    images, masks = [], []
    for p in sorted(image_dir.glob("*.jpg")):
        m = mask_dir / (p.stem + ".png")
        if m.exists():
            images.append(str(p))
            masks.append(str(m))
    return images, masks


def preprocess_image_and_mask(image_path, mask_path, image_size=None):
    image = cv.imread(image_path)
    mask = cv.imread(mask_path, cv.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise ValueError(f"Failed to load image/mask: {image_path} / {mask_path}")

    if image_size is not None:
        image = cv.resize(image, (image_size, image_size), interpolation=cv.INTER_LINEAR)
        mask = cv.resize(mask, (image_size, image_size), interpolation=cv.INTER_NEAREST)

    image = image.astype(np.float32) / 255.0
    fg = (mask > 0).astype(np.uint8)
    one_hot = np.stack([1 - fg, fg], axis=-1).astype(np.float32)
    return image, one_hot


def build_model(model_name, image_size):
    input_shape = (image_size, image_size, 3)
    if model_name == "UNet":
        return create_unet(input_shape=input_shape, class_num=2)
    if model_name == "UNet3+":
        return create_unet3plus(input_shape=input_shape, class_num=2)
    raise ValueError(f"Unsupported model: {model_name}")
