"""Single image coverage rate calculation with interactive visualization."""
import argparse
import cv2
import yaml

from coverage.calculator import load_models, calculate_coverage
from utils.visualization import (
    create_coverage_visualization,
    visualize_leaf_only,
    visualize_tray_only,
)


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def run_single(config, image_path):
    """Process a single image and display interactive visualizations."""
    tray_model, leaf_model, device = load_models(config)
    result = calculate_coverage(image_path, tray_model, leaf_model,
                                device, config)
    if result is None:
        print(f"Failed to process: {image_path}")
        return

    print(f"\n=== Coverage Analysis ===")
    print(f"Coverage (in tray): {result['coverage_in_tray']:.2%}")
    print(f"Coverage (with overflow): {result['coverage_with_overflow']:.2%}")
    if result['tray_info']['num_trays'] > 1:
        print(f"Note: {result['tray_info']['num_trays']} trays detected")

    import os
    name = os.path.basename(image_path)
    img = result['original_image']
    tray_mask = result['tray_mask']
    leaf_mask = result['main_tray_leaf_mask']

    vis = create_coverage_visualization(
        img, name, tray_mask, leaf_mask,
        result['coverage_in_tray'],
        result['coverage_with_overflow'],
        result['tray_info'])

    cv2.imshow('Coverage Rate Analysis', vis)
    cv2.waitKey(0)

    leaf_vis = visualize_leaf_only(img, leaf_mask, tray_mask)
    cv2.imshow('Leaf Pixels', leaf_vis)
    cv2.waitKey(0)

    tray_vis = visualize_tray_only(img, tray_mask, result['tray_info'])
    cv2.imshow('Tray Pixels', tray_vis)
    cv2.waitKey(0)

    cv2.destroyAllWindows()
    print("All visualizations complete.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Single image coverage calculation')
    parser.add_argument('--config', required=True, help='Config with coverage model paths set')
    parser.add_argument('--image', required=True, help='Single image path')
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_single(cfg, args.image)
