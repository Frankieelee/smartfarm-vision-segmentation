"""Legacy wrapper for ablation training.

Use `ablation/train_kfold.py` (or `python -m ablation.train_kfold`) instead.
"""
import argparse

from ablation.train_kfold import run_ablation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ablation training (legacy wrapper)")
    parser.add_argument("--config", default="configs/ablation.yaml")
    parser.add_argument("--model", choices=["UNet", "UNet3+"], required=True)
    args = parser.parse_args()
    run_ablation(args.config, args.model)
