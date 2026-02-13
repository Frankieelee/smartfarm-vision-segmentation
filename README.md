# SmartFarm Vision - Segmentation

Crop segmentation and coverage rate analysis for smart farming. Uses EfficientUNet3Plus (PyTorch) as the main model, with UNet/UNet3+ (TensorFlow) for ablation experiments.

## Project Structure

```
segmentation/
├── configs/
│   ├── leaf.yaml            # Leaf model config (original image size, no resize)
│   ├── tray.yaml            # Tray model config (resize to 224x224)
│   └── ablation.yaml        # TF ablation experiment config
├── models/                  # EfficientUNet3Plus (PyTorch)
├── data/                    # Dataset loader & mask preprocessing
├── losses/                  # Focal Loss
├── utils/                   # Device, metrics, visualization, mask export
├── training/                # K-Fold train & evaluate
├── coverage/                # Coverage rate calculation (single & batch)
├── ablation/                # TF ablation experiments (UNet, UNet3+)
├── outputs/                 # Runtime outputs (logs, checkpoints, results)
└── scripts/                 # Convenience shell scripts
```

## Setup

```bash
pip install -r requirements.txt
```

If you only need the main PyTorch model, you can skip installing `tensorflow`.

---

## Run Instructions

The full pipeline is: **Prepare Data → Generate Masks → Configure → Train → Evaluate → Calculate Coverage**.

Leaf and tray use separate config files because they have different image sizing requirements:

| Target | Config | Image Size | Batch Size |
|--------|--------|------------|------------|
| Leaf | `configs/leaf.yaml` | Original (no resize) | 4 |
| Tray | `configs/tray.yaml` | 224x224 | 16 |

### Step 1: Prepare Data

Organize your dataset as follows:

```
dataset/
├── images/          # Training images (.jpg)
├── annotations/     # Pascal VOC XML annotations
├── leaf_masks/      # (generated) Leaf masks (.png)
└── tray_masks/      # (generated) Tray masks (.png)
```

### Step 2: Generate Masks

`data/preprocessing.py` now runs directly (no CLI args).  
Open the file and set these three paths in `main()`:

- `annotation_dir`
- `leaf_output_dir`
- `tray_output_dir`

Then run:

```bash
python data/preprocessing.py
```

Each generated mask is a grayscale PNG where pixel value `1` = target object, `0` = background.

### Step 3: Configure

Edit the config files to point to your data paths.

**`configs/leaf.yaml`** — leaf model trains on original image size (no resize):

```yaml
data:
  image_path: "/path/to/images"
  mask_path: "/path/to/leaf_masks"
  image_size: null        # null = original size
```

**`configs/tray.yaml`** — tray model trains on resized 224x224 images:

```yaml
data:
  image_path: "/path/to/images"
  mask_path: "/path/to/tray_masks"
  image_size: 224         # resize to 224x224
```

### Step 4: Train

Train uses 5-Fold cross validation. Each target needs its own config:

```bash
# Train leaf segmentation model (original image size)
python training/train_kfold.py --config configs/leaf.yaml --target leaf

# Train tray segmentation model (224x224)
python training/train_kfold.py --config configs/tray.yaml --target tray
```

Or use the shell shortcuts:

```bash
./scripts/train.sh leaf
./scripts/train.sh tray
```

Checkpoints are saved to `outputs/logs/{target}/fold{n}/`. Each fold saves `best.pth` (best validation loss) and `final.pth`.

### Step 5: Evaluate

Evaluate the trained K-Fold models on the validation splits:

```bash
# Evaluate leaf model
python training/evaluate_kfold.py --config configs/leaf.yaml --target leaf

# Evaluate tray model
python training/evaluate_kfold.py --config configs/tray.yaml --target tray
```

Or use the shell shortcuts:

```bash
./scripts/evaluate.sh leaf
./scripts/evaluate.sh tray
```

The evaluator reports per-fold and averaged metrics (Precision, Recall, F1, IoU, Accuracy). Results are saved to:

- `outputs/evaluation_results/{target}/fold{n}/` — prediction visualization PNGs
- `outputs/evaluation_results/{target}/{target}_evaluation_summary.json` — metrics JSON

### Step 6: Calculate Coverage Rate

Coverage calculation requires both a trained leaf model and a trained tray model. First, set the model paths in your config:

```yaml
# In configs/leaf.yaml (or tray.yaml — both share the coverage section)
coverage:
  tray_model_path: "/path/to/tray/best.pth"
  leaf_model_path: "/path/to/leaf/best.pth"
```

Then run coverage calculation:

```bash
# Single image — opens interactive visualization windows
python coverage/single_image.py --config configs/leaf.yaml --image /path/to/image.jpg

# Batch processing — processes all images in a directory tree
python coverage/batch_process.py --config configs/leaf.yaml --path /path/to/base_dir
```

**How coverage works:**

1. The tray model predicts the tray region (resized to 224x224, then upscaled back)
2. The leaf model predicts leaf regions at original resolution
3. Connected component analysis finds the largest tray
4. Seed region growing assigns leaves to the main tray
5. Coverage rate = leaf pixels in tray / tray pixels

**Batch mode** expects a directory structure like:

```
base_dir/
├── r1/
│   ├── M1T/
│   │   ├── image1.jpg
│   │   └── image2.jpg
│   └── M2T/
└── r2/
```

Each image gets a `.txt` file with the coverage rate and an optional `_mask.jpg` visualization.

---

### Ablation Experiments (Optional)

Run TensorFlow-based ablation studies with UNet or UNet3+.
Use separate configs for leaf and tray:

- `configs/ablation_leaf.yaml`
- `configs/ablation_tray.yaml`

```bash
# Leaf ablation
python ablation/train_kfold.py --config configs/ablation_leaf.yaml --model UNet
python ablation/train_kfold.py --config configs/ablation_leaf.yaml --model "UNet3+"

# Tray ablation
python ablation/train_kfold.py --config configs/ablation_tray.yaml --model UNet
python ablation/train_kfold.py --config configs/ablation_tray.yaml --model "UNet3+"
```

Edit each ablation config before running:
- set `ablation.run_all_folds: true` to run all folds in one command
- or keep `ablation.run_all_folds: false` and choose `ablation.fold_index`

After training, run ablation evaluation separately:

```bash
# Leaf evaluation
python ablation/evaluate_kfold.py --config configs/ablation_leaf.yaml --model UNet
python ablation/evaluate_kfold.py --config configs/ablation_leaf.yaml --model "UNet3+"

# Tray evaluation
python ablation/evaluate_kfold.py --config configs/ablation_tray.yaml --model UNet
python ablation/evaluate_kfold.py --config configs/ablation_tray.yaml --model "UNet3+"
```

---

## License

See [LICENSE](LICENSE).
