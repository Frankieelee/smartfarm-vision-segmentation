import numpy as np
import torch
import os
import json
import cv2
import yaml
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2

from data.dataset import CustomImageDataset, build_transform
from models.efficient_unet3plus import UNet3Plus
from utils.device import get_device
from utils.metrics import calculate_multiclass_metrics, convert_to_native
from utils.visualization import save_predictions


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def evaluate_model(model, dataloader, device, save_dir=None):
    """Evaluate a single model on a dataloader."""
    model.eval()
    all_preds, all_gts, all_imgs = [], [], []

    with torch.no_grad():
        for img, mask in tqdm(dataloader, desc='Evaluating'):
            img, mask = img.to(device), mask.to(device)
            pred = model(img)
            pred = torch.softmax(pred, dim=1)
            pred = torch.argmax(pred, dim=1)
            all_preds.append(pred.cpu().numpy())
            all_gts.append(mask.cpu().numpy())
            all_imgs.append(img.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_gts = np.concatenate(all_gts, axis=0)
    all_imgs = np.concatenate(all_imgs, axis=0)

    avg_metrics, class_metrics = calculate_multiclass_metrics(all_preds, all_gts)

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        save_predictions(all_imgs, all_preds, all_gts, save_dir)

    return avg_metrics, class_metrics, all_preds, all_gts


def evaluate_kfold_models(config, target_name='leaf'):
    """Evaluate all K-fold models."""
    print(f"\n{'=' * 60}")
    print(f"Evaluating {config['training']['n_splits']}-Fold Models for {target_name.upper()}")
    print(f"{'=' * 60}\n")

    device = get_device(config.get('device', 'auto'))

    mask_path = config['data']['mask_path']
    model_dir = config['evaluation']['model_dir']

    image_size = config['data'].get('image_size')
    aug = config['data'].get('augmentation', {})
    transform = build_transform(
        image_size=image_size,
        h_flip=0.0,
        brightness_contrast=0.0,
    )

    full_dataset = CustomImageDataset(
        config['data']['image_path'], mask_path, transform=transform)
    total_samples = len(full_dataset)
    seed = config['project']['seed']
    n_splits = config['training']['n_splits']
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    all_fold_metrics = []
    n_cls = config['model']['n_classes']
    eval_dir = config['paths']['eval_dir']

    for fold, (train_idx, val_idx) in enumerate(kfold.split(range(total_samples)), 1):
        print(f"\n{'=' * 50}")
        print(f"Evaluating Fold {fold}")

        val_dataset = Subset(full_dataset, val_idx)
        val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
        print(f"Validation samples: {len(val_dataset)}")

        model = UNet3Plus(n_cls=n_cls).to(device)
        fold_dirs = list(Path(model_dir).glob(f'fold{fold}/*'))
        if not fold_dirs:
            print(f"Warning: No model found for fold {fold}")
            continue

        latest_fold_dir = max(fold_dirs, key=os.path.getmtime)
        model_path = os.path.join(latest_fold_dir, 'best.pth')
        if not os.path.exists(model_path):
            print(f"Warning: Best model not found at {model_path}")
            continue

        print(f"Loading model from: {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device))

        save_dir = None
        if config['evaluation']['save_predictions']:
            save_dir = os.path.join(eval_dir, target_name, f'fold{fold}')

        avg_metrics, class_metrics, _, _ = evaluate_model(
            model, val_loader, device, save_dir)

        print(f"\nFold {fold} Results:")
        print(f"  Precision: {avg_metrics['precision']:.4f}")
        print(f"  Recall:    {avg_metrics['recall']:.4f}")
        print(f"  F1 Score:  {avg_metrics['f1']:.4f}")
        print(f"  IoU:       {avg_metrics['iou']:.4f}")
        print(f"  Accuracy:  {avg_metrics['accuracy']:.4f}")

        avg_metrics = convert_to_native(avg_metrics)
        class_metrics = convert_to_native(class_metrics)
        all_fold_metrics.append({
            'fold': fold,
            'avg_metrics': avg_metrics,
            'class_metrics': class_metrics,
            'num_samples': len(val_dataset),
        })

    # Cross-fold summary
    print(f"\n{'=' * 60}")
    print(f"Average Results Across All Folds ({target_name.upper()})")
    print(f"{'=' * 60}")

    metric_names = ['precision', 'recall', 'f1', 'iou', 'accuracy']
    avg = {}
    std = {}
    for m in metric_names:
        vals = [f['avg_metrics'][m] for f in all_fold_metrics]
        avg[m] = float(np.mean(vals))
        std[m] = float(np.std(vals))
        print(f"{m.capitalize():>10}: {avg[m]:.4f} +/- {std[m]:.4f}")

    # Save summary
    summary_dir = os.path.join(eval_dir, target_name)
    os.makedirs(summary_dir, exist_ok=True)
    summary = {
        'target': target_name,
        'n_folds': n_splits,
        'fold_results': all_fold_metrics,
        'average_metrics': {
            m: {'mean': avg[m], 'std': std[m]} for m in metric_names
        },
    }
    summary_path = os.path.join(summary_dir, f'{target_name}_evaluation_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)
    print(f"\nResults saved to: {summary_path}")
    return summary


def test_on_new_images(model_path, image_dir, output_dir, device='auto',
                       target_name='leaf'):
    """Test a trained model on new unseen images."""
    device = get_device(device)
    model = UNet3Plus(n_cls=2).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    os.makedirs(output_dir, exist_ok=True)
    image_files = list(Path(image_dir).glob('*.jpg')) + \
                  list(Path(image_dir).glob('*.png'))
    print(f"Found {len(image_files)} images")

    transform = A.Compose([A.Resize(224, 224), ToTensorV2()])

    for img_path in tqdm(image_files, desc='Processing'):
        img = cv2.imread(str(img_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        augmented = transform(image=img_rgb)
        img_tensor = augmented['image'].unsqueeze(0).to(device).float()

        with torch.no_grad():
            pred = model(img_tensor)
            pred = torch.softmax(pred, dim=1)
            pred = torch.argmax(pred, dim=1)

        pred_mask = pred.squeeze().cpu().numpy().astype(np.uint8)
        pred_mask = cv2.resize(pred_mask, (img.shape[1], img.shape[0]),
                               interpolation=cv2.INTER_NEAREST)

        pred_color = np.zeros((*pred_mask.shape, 3), dtype=np.uint8)
        pred_color[pred_mask == 1] = [0, 0, 255]
        overlay = cv2.addWeighted(img, 0.7, pred_color, 0.3, 0)
        combined = np.hstack([img, overlay])
        cv2.imwrite(os.path.join(output_dir, img_path.name), combined)

    print(f"Results saved to: {output_dir}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='configs/leaf.yaml or configs/tray.yaml')
    parser.add_argument('--target', choices=['leaf', 'tray'], required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    torch.manual_seed(cfg['project']['seed'])
    np.random.seed(cfg['project']['seed'])
    evaluate_kfold_models(cfg, target_name=args.target)
