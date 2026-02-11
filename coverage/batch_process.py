"""Batch coverage rate processing for Smart Farm dataset."""
import os
import argparse
import yaml
from pathlib import Path

from coverage.calculator import load_models, calculate_coverage
from utils.visualization import create_coverage_visualization


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def _save_result(image_path, result, save_vis=True):
    """Save coverage result as txt and optional visualization."""
    p = Path(image_path)
    txt_path = p.parent / (p.stem + '.txt')
    with open(txt_path, 'w') as f:
        f.write(f"{result['coverage_with_overflow']:.6f}\n")
        f.write(f"# Coverage (in tray): {result['coverage_in_tray']:.6f}\n")
        f.write(f"# Coverage (with overflow): {result['coverage_with_overflow']:.6f}\n")
        f.write(f"# Trays detected: {result['tray_info']['num_trays']}\n")

    if save_vis and result.get('original_image') is not None:
        import cv2
        vis = create_coverage_visualization(
            result['original_image'], p.name,
            result['tray_mask'], result['main_tray_leaf_mask'],
            result['coverage_in_tray'], result['coverage_with_overflow'],
            result['tray_info'])
        mask_path = p.parent / (p.stem + '_mask.jpg')
        cv2.imwrite(str(mask_path), vis)


def process_single_image(image_path, tray_model, leaf_model, device, config):
    """Process a single image and save results."""
    p = Path(image_path)
    if not p.exists() or not p.is_file():
        print(f"Error: {image_path} not found")
        return False

    print(f"Processing: {p.name}")
    result = calculate_coverage(p, tray_model, leaf_model, device, config)
    if result is None:
        print(f"  Failed to process")
        return False

    _save_result(p, result, save_vis=config['coverage']['save_visualization'])
    print(f"  In tray: {result['coverage_in_tray']:.2%}  "
          f"Total: {result['coverage_with_overflow']:.2%}")
    return True


def process_m_folder(m_path, tray_model, leaf_model, device, config):
    """Process all images in an M*T folder."""
    m_path = Path(m_path)
    if not m_path.is_dir():
        return 0, 0

    images = list(m_path.glob('*.jpg')) + list(m_path.glob('*.jpeg')) + \
             list(m_path.glob('*.png'))
    if not images:
        return 0, 0

    print(f"Folder: {m_path.name} ({len(images)} images)")
    ok, fail = 0, 0
    for idx, img in enumerate(images, 1):
        print(f"  [{idx}/{len(images)}] {img.name}", end=' ')
        result = calculate_coverage(img, tray_model, leaf_model, device, config)
        if result:
            _save_result(img, result, config['coverage']['save_visualization'])
            print(f"-> {result['coverage_in_tray']:.2%}")
            ok += 1
        else:
            print("-> Failed")
            fail += 1
    return ok, fail


def process_r_folder(r_path, tray_model, leaf_model, device, config):
    """Process all M*T folders in an r folder."""
    r_path = Path(r_path)
    if not r_path.is_dir():
        return 0, 0

    m_folders = sorted([f for f in r_path.iterdir()
                        if f.is_dir() and f.name.upper().startswith('M')
                        and f.name.endswith('T')])
    if not m_folders:
        return 0, 0

    print(f"\nR folder: {r_path.name} ({len(m_folders)} M*T folders)")
    total_ok, total_fail = 0, 0
    for mf in m_folders:
        ok, fail = process_m_folder(mf, tray_model, leaf_model, device, config)
        total_ok += ok
        total_fail += fail
    return total_ok, total_fail


def process_all_folders(tray_model, leaf_model, device, config):
    """Process all r folders in the base directory."""
    base = Path(config['coverage']['base_path'])
    if not base.exists():
        print(f"Error: Base path not found: {base}")
        return

    r_folders = sorted([f for f in base.iterdir()
                        if f.is_dir() and f.name.startswith('r')])
    print(f"Processing ALL folders in: {base.name} ({len(r_folders)} r folders)")

    total_ok, total_fail = 0, 0
    for rf in r_folders:
        ok, fail = process_r_folder(rf, tray_model, leaf_model, device, config)
        total_ok += ok
        total_fail += fail

    print(f"\nDone! Processed: {total_ok}, Failed: {total_fail}")
    if total_ok + total_fail > 0:
        print(f"Success rate: {total_ok / (total_ok + total_fail) * 100:.1f}%")


def run_batch(config, path=None):
    """Entry point for batch processing."""
    tray_model, leaf_model, device = load_models(config)

    if path is None:
        process_all_folders(tray_model, leaf_model, device, config)
        return

    p = Path(path)
    if not p.exists():
        print(f"Error: Path not found: {p}")
        return

    if p.is_file():
        process_single_image(p, tray_model, leaf_model, device, config)
    elif p.name.endswith('T') and p.name.upper().startswith('M'):
        process_m_folder(p, tray_model, leaf_model, device, config)
    elif p.name.startswith('r'):
        process_r_folder(p, tray_model, leaf_model, device, config)
    else:
        print(f"Error: Unrecognized path type: {p}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Batch coverage calculation')
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--path', type=str, default=None,
                        help='Image, M folder, or r folder path')
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_batch(cfg, args.path)
