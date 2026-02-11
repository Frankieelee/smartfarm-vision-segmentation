"""Core coverage rate calculation algorithms."""
import cv2
import torch
import numpy as np

from models.efficient_unet3plus import UNet3Plus
from utils.device import get_device


def load_models(config):
    """Load tray and leaf models from config."""
    device = get_device(config.get('device', 'auto'))
    cov = config['coverage']

    tray_model = UNet3Plus(n_cls=config['model']['n_classes'])
    tray_model.load_state_dict(
        torch.load(cov['tray_model_path'], map_location=device))
    tray_model.to(device)
    tray_model.eval()

    leaf_model = UNet3Plus(n_cls=config['model']['n_classes'])
    leaf_model.load_state_dict(
        torch.load(cov['leaf_model_path'], map_location=device))
    leaf_model.to(device)
    leaf_model.eval()

    return tray_model, leaf_model, device


def get_largest_tray_mask(tray_mask, remove_overlapping=True):
    """Extract the largest tray region via connected component analysis."""
    tray_binary = (tray_mask == 1).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        tray_binary, connectivity=8)

    if num_labels <= 1:
        return tray_binary.astype(np.float32), {'num_trays': 0, 'largest_tray_area': 0}

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = np.argmax(areas) + 1
    largest_mask = (labels == largest_label).astype(np.uint8)

    if remove_overlapping and num_labels > 2:
        other_mask = np.zeros_like(labels, dtype=np.uint8)
        for lid in range(1, num_labels):
            if lid != largest_label:
                other_mask[labels == lid] = 1
        kernel = np.ones((5, 5), np.uint8)
        other_dilated = cv2.dilate(other_mask, kernel, iterations=2)
        overlap = np.logical_and(largest_mask == 1, other_dilated == 1).astype(np.uint8)
        largest_mask[overlap == 1] = 0

    largest_mask = largest_mask.astype(np.float32)
    tray_info = {
        'num_trays': num_labels - 1,
        'largest_tray_area': float(np.sum(largest_mask)),
        'original_area': int(stats[largest_label, cv2.CC_STAT_AREA]),
    }
    return largest_mask, tray_info


def get_leaves_belonging_to_main_tray(tray_mask, leaf_mask,
                                      growth_iterations=8):
    """Use seed region growing to find leaves belonging to the main tray."""
    seed = (tray_mask == 1).astype(np.uint8)
    growable = np.logical_or(tray_mask == 1, leaf_mask == 1).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)

    for _ in range(growth_iterations):
        expanded = cv2.dilate(seed, kernel, iterations=1)
        seed = np.logical_and(expanded, growable).astype(np.uint8)

    return np.logical_and(seed, leaf_mask == 1).astype(np.float32)


def predict_masks(image, tray_model, leaf_model, device, config):
    """Run tray and leaf prediction on a single image."""
    cov = config['coverage']
    h_orig, w_orig = image.shape[:2]
    erosion_k = cov['erosion_kernel_size']
    kernel = np.ones((erosion_k, erosion_k), np.uint8)

    # Tray detection at fixed size
    tray_size = cov['tray_input_size']
    tray_img = cv2.resize(image, (tray_size, tray_size))
    tray_t = torch.from_numpy(tray_img).float().unsqueeze(0)
    tray_t = torch.permute(tray_t, (0, 3, 1, 2)).to(device)

    with torch.no_grad():
        tray_pred = tray_model(tray_t)
        tray_mask_small = torch.argmax(tray_pred, dim=1).cpu().numpy().squeeze(0).astype('float32')

    tray_mask_small = cv2.erode(tray_mask_small, kernel, iterations=1)
    tray_mask = cv2.resize(tray_mask_small, (w_orig, h_orig),
                           interpolation=cv2.INTER_NEAREST).astype('float32')

    # Leaf detection at original size
    leaf_t = torch.from_numpy(image).float().unsqueeze(0)
    leaf_t = torch.permute(leaf_t, (0, 3, 1, 2)).to(device)

    with torch.no_grad():
        leaf_pred = leaf_model(leaf_t)
        leaf_mask = torch.argmax(leaf_pred, dim=1).cpu().numpy().squeeze(0).astype('float32')

    leaf_mask = cv2.erode(leaf_mask, kernel, iterations=1)
    return tray_mask, leaf_mask


def calculate_coverage(image_path, tray_model, leaf_model, device, config):
    """Calculate coverage rate for a single image. Returns dict or None."""
    cov = config['coverage']
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            return None

        tray_mask, leaf_mask = predict_masks(
            image, tray_model, leaf_model, device, config)

        tray_mask, tray_info = get_largest_tray_mask(
            tray_mask, remove_overlapping=True)

        main_leaf = get_leaves_belonging_to_main_tray(
            tray_mask, leaf_mask,
            growth_iterations=cov['seed_growth_iterations'])

        leaf_in_tray = np.logical_and(
            main_leaf == 1, tray_mask == 1).astype('float32')

        tray_px = np.sum(tray_mask == 1)
        leaf_in_px = np.sum(leaf_in_tray)
        total_leaf_px = np.sum(main_leaf == 1)
        min_cov = cov['min_coverage']

        if tray_px > 0:
            raw_in = leaf_in_px / tray_px
            raw_total = total_leaf_px / tray_px
            cov_in = min(max(raw_in, min_cov), 1.0)
            cov_total = min(max(raw_total, min_cov), 1.0)
        else:
            cov_in = min_cov
            cov_total = min_cov

        return {
            'coverage_rate': cov_in,
            'coverage_in_tray': cov_in,
            'coverage_with_overflow': cov_total,
            'tray_info': tray_info,
            'main_tray_pixels': tray_px,
            'leaf_in_tray_pixels': leaf_in_px,
            'total_leaf_pixels': total_leaf_px,
            'tray_mask': tray_mask,
            'main_tray_leaf_mask': main_leaf,
            'original_image': image,
        }
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None
