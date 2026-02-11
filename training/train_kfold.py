import numpy as np
import torch
import torch.nn as nn
import time
import os
import yaml
import json
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from tqdm import tqdm
from random import randint

from data.dataset import CustomImageDataset, build_transform
from models.efficient_unet3plus import UNet3Plus
from utils.device import get_device
from utils.visualization import to_rgb


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch,
                    writer, fold, target_name):
    """Train for one epoch."""
    model.train()
    epoch_loss = 0
    num_batches = 0

    for data in tqdm(dataloader, desc=f'Fold {fold} - Epoch {epoch} - Training'):
        optimizer.zero_grad()
        img, mask = data
        img, mask = img.to(device), mask.to(device)
        pred = model(img)
        loss = criterion(pred, mask)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        num_batches += 1

    avg_loss = epoch_loss / num_batches
    writer.add_scalar(f'{target_name}/Fold{fold}/Loss/train', avg_loss, epoch)
    return avg_loss


def validate(model, dataloader, criterion, device, epoch, writer, fold,
             target_name):
    """Validate model on validation set."""
    model.eval()
    val_loss = 0
    num_batches = 0

    with torch.no_grad():
        for data in tqdm(dataloader, desc=f'Fold {fold} - Epoch {epoch} - Validating'):
            img, mask = data
            img, mask = img.to(device), mask.to(device)
            pred = model(img)
            loss = criterion(pred, mask)
            val_loss += loss.item()
            num_batches += 1

    avg_val_loss = val_loss / num_batches
    writer.add_scalar(f'{target_name}/Fold{fold}/Loss/val', avg_val_loss, epoch)
    return avg_val_loss


def visualize_predictions(model, dataloader, device, epoch, writer, fold,
                          target_name):
    """Visualize predictions in TensorBoard."""
    model.eval()
    with torch.no_grad():
        for data in dataloader:
            img, mask = data
            img, mask = img.to(device), mask.to(device)
            pred = model(img)

            idx = randint(0, img.shape[0] - 1)
            vis_img = img[idx].float() / 255.0
            vis_pred = torch.softmax(pred[idx].float(), dim=0)
            vis_pred = torch.argmax(vis_pred, dim=0)
            vis_pred = to_rgb(vis_pred.unsqueeze(0))
            vis_mask = to_rgb(mask[idx].unsqueeze(0))

            writer.add_image(f'{target_name}/Fold{fold}/Prediction/img', vis_img, epoch)
            writer.add_image(f'{target_name}/Fold{fold}/Prediction/pred', vis_pred, epoch)
            writer.add_image(f'{target_name}/Fold{fold}/Prediction/mask', vis_mask, epoch)
            break


def train_single_fold(fold, train_idx, val_idx, full_dataset, config,
                      target_name, device):
    """Train a single fold."""
    print(f"\n{'=' * 60}")
    print(f"Training Fold {fold} for {target_name.upper()}")
    print(f"{'=' * 60}")

    train_dataset = Subset(full_dataset, train_idx)
    val_dataset = Subset(full_dataset, val_idx)
    train_loader = DataLoader(train_dataset,
                              batch_size=config['training']['batch_size'],
                              shuffle=True)
    val_loader = DataLoader(val_dataset,
                            batch_size=config['training']['batch_size'],
                            shuffle=False)

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    n_cls = config['model']['n_classes']
    model = UNet3Plus(n_cls=n_cls).to(device)
    criterion = nn.CrossEntropyLoss()
    # YAML may parse scientific notation as string in some environments.
    lr = float(config['training']['learning_rate'])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    log_dir = os.path.join(config['paths']['log_dir'], target_name,
                           f'fold{fold}', time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    best_val_loss = float('inf')
    history = {'train_loss': [], 'val_loss': [], 'best_epoch': 0,
               'best_val_loss': float('inf')}
    epochs = config['training']['epochs']
    save_interval = config['training']['save_interval']

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer,
                                     device, epoch, writer, fold, target_name)
        val_loss = validate(model, val_loader, criterion, device, epoch,
                            writer, fold, target_name)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            history['best_epoch'] = epoch + 1
            history['best_val_loss'] = val_loss
            torch.save(model.state_dict(), os.path.join(log_dir, 'best.pth'))
            print(f"Best model saved! Val Loss: {val_loss:.4f}")

        if (epoch + 1) % 5 == 0:
            visualize_predictions(model, val_loader, device, epoch, writer,
                                  fold, target_name)

        if (epoch + 1) % save_interval == 0:
            torch.save(model.state_dict(),
                       os.path.join(log_dir, f'epoch_{epoch + 1}.pth'))

    # Save final model and history
    torch.save(model.state_dict(), os.path.join(log_dir, 'final.pth'))
    with open(os.path.join(log_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=4)
    writer.close()
    return history


def train_kfold(config, target_name='leaf'):
    """Run K-Fold cross validation training."""
    print(f"\n{'#' * 60}")
    print(f"Starting {config['training']['n_splits']}-Fold CV for {target_name.upper()}")
    print(f"{'#' * 60}\n")

    device = get_device(config.get('device', 'auto'))

    mask_path = config['data']['mask_path']
    image_size = config['data'].get('image_size')  # None = original size
    aug = config['data'].get('augmentation', {})
    transform = build_transform(
        image_size=image_size,
        h_flip=aug.get('horizontal_flip', 0.5),
        brightness_contrast=aug.get('brightness_contrast', 0.2),
    )

    full_dataset = CustomImageDataset(
        config['data']['image_path'], mask_path, transform=transform)
    total_samples = len(full_dataset)
    print(f"Total samples: {total_samples}")
    if image_size:
        print(f"Image size: {image_size}x{image_size}")
    else:
        print(f"Image size: original (no resize)")

    n_splits = config['training']['n_splits']
    seed = config['project']['seed']
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    all_fold_results = []
    for fold, (train_idx, val_idx) in enumerate(kfold.split(range(total_samples)), 1):
        history = train_single_fold(fold, train_idx, val_idx, full_dataset,
                                    config, target_name, device)
        all_fold_results.append(history)

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"5-Fold CV Results for {target_name.upper()}")
    print(f"{'=' * 60}")

    avg_best = np.mean([r['best_val_loss'] for r in all_fold_results])
    std_best = np.std([r['best_val_loss'] for r in all_fold_results])

    for fold, result in enumerate(all_fold_results, 1):
        print(f"\nFold {fold}: Best Epoch {result['best_epoch']}, "
              f"Best Val Loss {result['best_val_loss']:.4f}")

    print(f"\nAverage Best Val Loss: {avg_best:.4f} +/- {std_best:.4f}")

    # Save summary
    summary_dir = os.path.join(config['paths']['log_dir'], target_name, 'summary')
    os.makedirs(summary_dir, exist_ok=True)
    summary = {
        'config': {k: v for k, v in config.items() if k != 'paths'},
        'fold_results': all_fold_results,
        'avg_best_val_loss': float(avg_best),
        'std_best_val_loss': float(std_best),
    }
    with open(os.path.join(summary_dir, f'{target_name}_kfold_summary.json'), 'w') as f:
        json.dump(summary, f, indent=4)

    return all_fold_results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='configs/leaf.yaml or configs/tray.yaml')
    parser.add_argument('--target', choices=['leaf', 'tray'], required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    torch.manual_seed(cfg['project']['seed'])
    np.random.seed(cfg['project']['seed'])
    train_kfold(cfg, target_name=args.target)
