"""SmartFarm Segmentation - Unified CLI entry point.

Usage:
  python main.py train --config configs/leaf.yaml --target leaf
  python main.py train --config configs/tray.yaml --target tray
  python main.py evaluate --config configs/leaf.yaml --target leaf
  python main.py coverage --config configs/leaf.yaml --image /path/to/image.jpg
  python main.py coverage --config configs/leaf.yaml --batch /path/to/base_dir
  python main.py ablation --config configs/ablation.yaml --model UNet
"""
import argparse
import yaml


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def cmd_train(args):
    import torch
    import numpy as np
    from training.train_kfold import train_kfold

    cfg = load_config(args.config)
    torch.manual_seed(cfg['project']['seed'])
    np.random.seed(cfg['project']['seed'])
    train_kfold(cfg, target_name=args.target)


def cmd_evaluate(args):
    import torch
    import numpy as np
    from training.evaluate_kfold import evaluate_kfold_models

    cfg = load_config(args.config)
    torch.manual_seed(cfg['project']['seed'])
    np.random.seed(cfg['project']['seed'])
    evaluate_kfold_models(cfg, target_name=args.target)


def cmd_coverage(args):
    cfg = load_config(args.config)
    if args.image:
        from coverage.single_image import run_single
        run_single(cfg, args.image)
    else:
        from coverage.batch_process import run_batch
        run_batch(cfg, args.batch)


def cmd_ablation(args):
    import subprocess
    import sys
    import os

    script = os.path.join(os.path.dirname(__file__), 'ablation', 'train.py')
    cfg = load_config(args.config)
    cfg['training']['model'] = args.model
    with open(args.config, 'w') as f:
        yaml.dump(cfg, f, default_flow_style=False)
    subprocess.run([sys.executable, script], check=True)


def main():
    parser = argparse.ArgumentParser(
        description="SmartFarm Segmentation CLI")
    subparsers = parser.add_subparsers(dest="command")

    # train
    p_train = subparsers.add_parser("train", help="K-Fold training")
    p_train.add_argument("--config", required=True,
                         help="configs/leaf.yaml or configs/tray.yaml")
    p_train.add_argument("--target", choices=["leaf", "tray"], required=True)

    # evaluate
    p_eval = subparsers.add_parser("evaluate", help="K-Fold evaluation")
    p_eval.add_argument("--config", required=True,
                        help="configs/leaf.yaml or configs/tray.yaml")
    p_eval.add_argument("--target", choices=["leaf", "tray"], required=True)

    # coverage
    p_cov = subparsers.add_parser("coverage", help="Coverage rate calculation")
    p_cov.add_argument("--config", required=True,
                       help="Config with coverage model paths set")
    cov_group = p_cov.add_mutually_exclusive_group(required=True)
    cov_group.add_argument("--image", help="Single image path")
    cov_group.add_argument("--batch", help="Batch processing directory")

    # ablation
    p_abl = subparsers.add_parser("ablation", help="TF ablation experiments")
    p_abl.add_argument("--config", default="configs/ablation.yaml")
    p_abl.add_argument("--model", choices=["UNet", "UNet3+"], required=True)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    dispatch = {
        "train": cmd_train,
        "evaluate": cmd_evaluate,
        "coverage": cmd_coverage,
        "ablation": cmd_ablation,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
