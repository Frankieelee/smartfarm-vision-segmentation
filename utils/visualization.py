import cv2
import numpy as np
import os
import torch
from tqdm import tqdm


def put_text_with_shadow(img, text, position, font, scale, color, thickness):
    """Add text with shadow effect for better readability."""
    shadow_color = (0, 0, 0)
    cv2.putText(img, text, (position[0] + 2, position[1] + 2),
                font, scale, shadow_color, thickness + 1)
    cv2.putText(img, text, position, font, scale, color, thickness)


def to_rgb(tensor):
    """Convert single-channel mask tensor to RGB for visualization."""
    h, w = tensor.shape[1], tensor.shape[2]
    rgb = torch.zeros(3, h, w, device=tensor.device)
    rgb[1] = (tensor == 1).float()  # target -> green channel
    return rgb


def save_predictions(imgs, preds, gts, save_dir, max_samples=20):
    """Save prediction visualizations (original | GT overlay | pred overlay)."""
    os.makedirs(save_dir, exist_ok=True)
    num_samples = min(len(imgs), max_samples)

    for i in tqdm(range(num_samples), desc='Saving predictions'):
        img = imgs[i].transpose(1, 2, 0)  # CHW -> HWC
        img = (img * 255).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        pred_mask = preds[i].astype(np.uint8)
        pred_color = np.zeros((*pred_mask.shape, 3), dtype=np.uint8)
        pred_color[pred_mask == 1] = [0, 255, 0]

        gt_mask = gts[i].astype(np.uint8)
        gt_color = np.zeros((*gt_mask.shape, 3), dtype=np.uint8)
        gt_color[gt_mask == 1] = [0, 255, 0]

        img_pred = cv2.addWeighted(img, 0.7, pred_color, 0.3, 0)
        img_gt = cv2.addWeighted(img, 0.7, gt_color, 0.3, 0)

        combined = np.hstack([img, img_gt, img_pred])
        cv2.imwrite(os.path.join(save_dir, f'sample_{i:03d}.png'), combined)


def create_coverage_visualization(original_image, image_name, tray_mask,
                                  main_tray_leaf_mask, coverage_in_tray,
                                  coverage_with_overflow, tray_info):
    """Create coverage rate visualization image with masks overlay."""
    h_orig, w_orig = original_image.shape[:2]
    tray_mask = tray_mask.astype(np.float32)
    main_tray_leaf_mask = main_tray_leaf_mask.astype(np.float32)

    leaf_in_tray_mask = np.logical_and(
        main_tray_leaf_mask == 1, tray_mask == 1).astype('float32')
    leaf_overflow_mask = np.logical_and(
        main_tray_leaf_mask == 1, tray_mask == 0).astype('float32')

    original_resized = original_image.copy()
    overlay = original_resized.copy()

    # Light blue tray overlay
    tray_color = np.array([255, 200, 100])
    if np.sum(tray_mask == 1) > 0:
        overlay[tray_mask == 1] = cv2.addWeighted(
            overlay[tray_mask == 1], 0.6,
            np.full_like(overlay[tray_mask == 1], tray_color), 0.4, 0)

    # Yellow leaf overlay (in tray)
    leaf_color = np.array([0, 255, 255])
    if np.sum(leaf_in_tray_mask == 1) > 0:
        overlay[leaf_in_tray_mask == 1] = cv2.addWeighted(
            overlay[leaf_in_tray_mask == 1], 0.5,
            np.full_like(overlay[leaf_in_tray_mask == 1], leaf_color), 0.5, 0)

    # Green overflow leaf overlay
    overflow_color = np.array([0, 255, 0])
    if np.sum(leaf_overflow_mask == 1) > 0:
        overlay[leaf_overflow_mask == 1] = cv2.addWeighted(
            overlay[leaf_overflow_mask == 1], 0.5,
            np.full_like(overlay[leaf_overflow_mask == 1], overflow_color), 0.5, 0)

    combined_display = np.hstack([original_resized, overlay])

    font = cv2.FONT_HERSHEY_SIMPLEX
    put_text_with_shadow(combined_display, "Original Image", (20, 40),
                         font, 0.8, (255, 255, 255), 2)
    put_text_with_shadow(combined_display, "Coverage Rate Visualization",
                         (w_orig + 20, 40), font, 0.8, (255, 255, 255), 2)

    # Info bar
    info_bar_height = 120
    info_bar = np.ones((info_bar_height, combined_display.shape[1], 3),
                       dtype=np.uint8) * 240
    info_color = (0, 0, 0)

    cv2.putText(info_bar, f"Image Name: {image_name}",
                (20, 30), font, 0.85, info_color, 2)
    cv2.putText(info_bar, f"Coverage Rate (including overflow): {coverage_with_overflow:.2%}",
                (20, 60), font, 0.85, info_color, 2)
    cv2.putText(info_bar, f"Coverage Rate (strictly in tray): {coverage_in_tray:.2%}",
                (20, 90), font, 0.7, (100, 100, 100), 2)

    if tray_info['num_trays'] > 1:
        cv2.putText(info_bar, f"Note: {tray_info['num_trays']} trays detected, analyzed largest",
                    (20, 110), font, 0.6, (200, 0, 0), 2)

    # Legend
    legend_x = combined_display.shape[1] - 450
    cv2.rectangle(info_bar, (legend_x, 15), (legend_x + 30, 35), (255, 200, 100), -1)
    cv2.putText(info_bar, "Tray", (legend_x + 40, 32), font, 0.7, info_color, 2)
    cv2.rectangle(info_bar, (legend_x, 50), (legend_x + 30, 70), (0, 255, 255), -1)
    cv2.putText(info_bar, "Leaf (in tray)", (legend_x + 40, 67), font, 0.7, info_color, 2)
    cv2.rectangle(info_bar, (legend_x, 85), (legend_x + 30, 105), (0, 255, 0), -1)
    cv2.putText(info_bar, "Leaf (overflow)", (legend_x + 40, 102), font, 0.7, info_color, 2)

    return np.vstack([combined_display, info_bar])


def visualize_leaf_only(original_image, main_tray_leaf_mask, tray_mask):
    """Visualize only the leaf pixels detected within and around the largest tray."""
    h_orig, w_orig = original_image.shape[:2]
    original_resized = original_image.copy()

    leaf_in_tray_mask = np.logical_and(
        main_tray_leaf_mask == 1, tray_mask == 1).astype('float32')
    leaf_overflow_mask = np.logical_and(
        main_tray_leaf_mask == 1, tray_mask == 0).astype('float32')

    overlay = original_resized.copy()

    leaf_color = np.array([0, 255, 0])
    if np.sum(leaf_in_tray_mask == 1) > 0:
        overlay[leaf_in_tray_mask == 1] = cv2.addWeighted(
            overlay[leaf_in_tray_mask == 1], 0.4,
            np.full_like(overlay[leaf_in_tray_mask == 1], leaf_color), 0.6, 0)

    overflow_color = np.array([255, 255, 0])
    if np.sum(leaf_overflow_mask == 1) > 0:
        overlay[leaf_overflow_mask == 1] = cv2.addWeighted(
            overlay[leaf_overflow_mask == 1], 0.4,
            np.full_like(overlay[leaf_overflow_mask == 1], overflow_color), 0.6, 0)

    combined = np.hstack([original_resized, overlay])
    font = cv2.FONT_HERSHEY_SIMPLEX
    put_text_with_shadow(combined, "Original Image", (20, 40),
                         font, 0.8, (255, 255, 255), 2)
    put_text_with_shadow(combined, "Main Tray Leaf Pixels", (w_orig + 20, 40),
                         font, 0.8, (255, 255, 255), 2)

    # Info bar
    info_bar = np.ones((100, combined.shape[1], 3), dtype=np.uint8) * 240
    leaf_in_px = np.sum(leaf_in_tray_mask)
    leaf_of_px = np.sum(leaf_overflow_mask)
    info_color = (0, 0, 0)
    cv2.putText(info_bar, f"Total Leaf Pixels: {int(leaf_in_px + leaf_of_px)}",
                (20, 35), font, 0.9, info_color, 2)
    cv2.putText(info_bar, f"In Tray: {int(leaf_in_px)} | Overflow: {int(leaf_of_px)}",
                (20, 65), font, 0.7, (100, 100, 100), 2)

    legend_x = combined.shape[1] - 400
    cv2.rectangle(info_bar, (legend_x, 20), (legend_x + 30, 40), (0, 255, 0), -1)
    cv2.putText(info_bar, "In Tray", (legend_x + 40, 37), font, 0.7, info_color, 2)
    cv2.rectangle(info_bar, (legend_x, 55), (legend_x + 30, 75), (255, 255, 0), -1)
    cv2.putText(info_bar, "Overflow", (legend_x + 40, 72), font, 0.7, info_color, 2)

    return np.vstack([combined, info_bar])


def visualize_tray_only(original_image, tray_mask, tray_info):
    """Visualize only the largest tray pixels."""
    h_orig, w_orig = original_image.shape[:2]
    original_resized = original_image.copy()
    overlay = original_resized.copy()

    tray_color = np.array([255, 100, 0])
    if np.sum(tray_mask == 1) > 0:
        overlay[tray_mask == 1] = cv2.addWeighted(
            overlay[tray_mask == 1], 0.4,
            np.full_like(overlay[tray_mask == 1], tray_color), 0.6, 0)

    combined = np.hstack([original_resized, overlay])
    font = cv2.FONT_HERSHEY_SIMPLEX
    put_text_with_shadow(combined, "Original Image", (20, 40),
                         font, 0.8, (255, 255, 255), 2)
    put_text_with_shadow(combined, "Largest Tray Only", (w_orig + 20, 40),
                         font, 0.8, (255, 255, 255), 2)

    info_bar = np.ones((80, combined.shape[1], 3), dtype=np.uint8) * 240
    info_color = (0, 0, 0)
    tray_pixels = tray_info.get('largest_tray_area', np.sum(tray_mask))
    cv2.putText(info_bar, f"Tray Pixels: {int(tray_pixels)}",
                (20, 35), font, 0.9, info_color, 2)
    if tray_info.get('num_trays', 0) > 1:
        cv2.putText(info_bar, f"Total Trays Detected: {tray_info['num_trays']}",
                    (20, 65), font, 0.7, (200, 0, 0), 2)

    legend_x = combined.shape[1] - 300
    cv2.rectangle(info_bar, (legend_x, 20), (legend_x + 30, 40), (255, 100, 0), -1)
    cv2.putText(info_bar, "Tray", (legend_x + 40, 37), font, 0.7, info_color, 2)

    return np.vstack([combined, info_bar])
