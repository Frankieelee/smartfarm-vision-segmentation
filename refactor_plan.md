# SmartFarm Vision Segmentation - 重构计划

## 1. 项目现状分析

### 1.1 当前问题

- **文件散乱**：所有脚本平铺在根目录，无模块化组织
- **大量冗余版本**：coverage_rate_calculation 有 v1-v5 共 5 个版本 + 3 个 batch 版本，逻辑高度重复
- **重复代码**：`get_largest_tray_mask()`、`get_leaves_belonging_to_main_tray_v4()`、`get_device()` 等函数在多个文件中复制粘贴
- **硬编码路径**：模型路径、数据路径、设备类型等散布在各脚本中
- **两套框架混杂**：主模型 (PyTorch) 和消融实验模型 (TensorFlow) 混在一起，没有清晰边界
- **无统一入口**：训练、评估、推理、coverage 计算各自独立，没有统一的 CLI 或配置管理
- **无用代码堆积**：Morphology/、PaperVisual/、PostCalculate/ 等实验性代码占据大量空间

### 1.2 需要保留的核心功能

| 功能 | 当前文件 | 框架 |
|------|---------|------|
| EfficientUNet3Plus 模型 | `EfficientUNet3Plus.py` | PyTorch |
| 5-Fold 训练 | `train_kfold.py` | PyTorch |
| 5-Fold 评估 | `evaluate_kfold.py` | PyTorch |
| Coverage Rate 计算 | `coverage_rate_calculation_v5_test.py`, `calculate_coverage_for_all_v3.py` | PyTorch |
| 数据集加载 | `mydataset.py` | PyTorch |
| Focal Loss | `loss/focal.py` | PyTorch |
| 消融实验 - UNet | `Crop_Segmentation/Model/Unet.py` | TensorFlow |
| 消融实验 - UNet3Plus | `Crop_Segmentation/Model/UNet3Plus.py` | TensorFlow |
| 消融实验 - 训练/评估 | `Crop_Segmentation/train.py`, `evaluation.py` | TensorFlow |
| 数据预处理工具 | `utils/polygon_*.py`, `coco2mask.py` | - |
| Mask 导出工具 | `utils/mask2PascalVOC.py` | - |

### 1.3 删除清单

以下文件/目录在重构后删除：

**根目录冗余脚本：**
- `coverage_rate_calculation.py` (v1)
- `coverage_rate_calculation_v2.py` (v2)
- `coverage_rate_calculation_v2_test.py`
- `coverage_rate_calculation_v3_test.py`
- `coverage_rate_calculation_v4_test.py`
- `calculate_coverage_for_all.py` (v1 batch)
- `calculate_coverage_for_all_v2.py` (v2 batch)
- `train.py` (被 train_kfold.py 取代)
- `evaluation.py` (被 evaluate_kfold.py 取代)
- `evaluationv2.py` (被 evaluate_kfold.py 取代)
- `prediction_single.py` (合并到推理模块)
- `prediction_file.py` (合并到推理模块)
- `height_calculation.py` (side-view 功能，非核心)
- `delete_redundent_result.py` (一次性清理脚本)
- `backbone/EfficientNet.py` (未使用，主模型用 torchvision)

**Crop_Segmentation 中删除：**
- `Morphology/` (全部)
- `Utils/PaperVisual/` (全部)
- `Utils/RemoveBackground/` (全部)
- `Utils/DatasetUnify/` (全部)
- `Utils/VegetationIndices.py`
- `Utils/SplitHighResolutionPic.py`
- `PostCalculate/` (全部)
- `History/` (全部)
- `predict.py`
- `train_Effi_Att_Unet3Plus_Det.py`
- `Model/` 中不需要的模型：FCN, SegNet, RefineNet, RefineNet2, DeeplabV3, DeeplabV3Plus, SETR, EfficientUnet, EfficientUnet3Plus_5, EfficientUnet3Plus_7, Effi_Att_Unet3Plus_Det
- `Model/Backbone/` (全部)
- `Model/Module/` 中的 ASPP.py, Anchor.py, BiFPN.py (仅保留 UNet/UNet3Plus 依赖的模块)
- `Model/Model_Pic/` (全部)

---

## 2. 重构后的目标目录结构

```
segmentation/
├── configs/
│   ├── default.yaml              # 主模型默认配置 (PyTorch)
│   └── ablation.yaml             # 消融实验配置 (TensorFlow)
│
├── models/
│   └── efficient_unet3plus.py    # EfficientUNet3Plus (PyTorch, 来自 EfficientUNet3Plus.py)
│
├── data/
│   ├── dataset.py                # PyTorch Dataset (来自 mydataset.py)
│   └── preprocessing.py          # COCO/VOC mask 生成工具 (来自 coco2mask.py + utils/polygon_*.py)
│
├── losses/
│   └── focal.py                  # Focal Loss (来自 loss/focal.py)
│
├── utils/
│   ├── device.py                 # get_device() 自动设备选择
│   ├── metrics.py                # 评估指标计算 (来自 evaluate_kfold.py 中的 calculate_metrics 等)
│   ├── visualization.py          # 可视化工具 (来自 coverage v5 中的 visualize_* 函数)
│   └── mask_export.py            # mask 导出为 Pascal VOC (来自 utils/mask2PascalVOC.py)
│
├── training/
│   ├── train_kfold.py            # 5-Fold 训练 (重构自 train_kfold.py)
│   └── evaluate_kfold.py         # 5-Fold 评估 (重构自 evaluate_kfold.py)
│
├── coverage/
│   ├── calculator.py             # 核心 coverage 计算逻辑 (来自 v5: get_largest_tray_mask, seed_region_growing 等)
│   ├── batch_process.py          # 批量处理 CLI (来自 calculate_coverage_for_all_v3.py)
│   └── single_image.py           # 单图处理 + 可视化 (来自 coverage_rate_calculation_v5_test.py)
│
├── ablation/                     # 消融实验 (TensorFlow)
│   ├── config.yml                # TF 训练配置 (来自 Crop_Segmentation/config.yml)
│   ├── train.py                  # TF 训练脚本 (来自 Crop_Segmentation/train.py)
│   ├── evaluate.py               # TF 评估 (来自 Crop_Segmentation/evaluation.py)
│   ├── loss.py                   # TF Focal Loss (来自 Crop_Segmentation/loss.py)
│   ├── metrics.py                # TF mIoU (来自 Crop_Segmentation/metrics.py)
│   ├── dataloader.py             # TF DataLoader (来自 Crop_Segmentation/DataLoader/TestPoolDataloader.py)
│   └── models/
│       ├── unet.py               # TF UNet (来自 Crop_Segmentation/Model/Unet.py)
│       ├── unet3plus.py          # TF UNet3Plus (来自 Crop_Segmentation/Model/UNet3Plus.py)
│       └── modules/
│           ├── attention.py      # Attention 模块 (如果 UNet/UNet3Plus 依赖)
│           └── convolution.py    # Conv 模块 (如果 UNet/UNet3Plus 依赖)
│
├── outputs/                      # 运行时输出 (gitignore)
│   ├── logs/                     # TensorBoard 日志
│   ├── checkpoints/              # 模型权重
│   └── evaluation_results/       # 评估结果
│
├── scripts/                      # 便捷运行脚本
│   ├── train.sh                  # 训练快捷脚本
│   └── evaluate.sh               # 评估快捷脚本
│
├── main.py                       # 统一 CLI 入口
├── requirements.txt              # Python 依赖
├── .gitignore
└── LICENSE
```

---

## 3. 统一配置管理

### 3.1 主模型配置 `configs/default.yaml`

将所有硬编码参数集中到 YAML 配置文件中：

```yaml
# configs/default.yaml
project:
  name: "smartfarm-segmentation"
  seed: 42

device: "auto"  # auto / mps / cuda / cpu

data:
  image_path: ""          # 训练图片目录
  leaf_mask_path: ""      # leaf mask 目录
  tray_mask_path: ""      # tray mask 目录
  image_size: 224
  augmentation:
    horizontal_flip: 0.5
    brightness_contrast: 0.2

training:
  batch_size: 16
  epochs: 300
  learning_rate: 1e-4
  n_splits: 5             # K-Fold
  save_interval: 10
  loss: "cross_entropy"   # cross_entropy / focal
  focal_gamma: 2.0
  focal_alpha: [0.25, 0.75]

model:
  name: "efficient_unet3plus"
  n_classes: 2
  backbone: "efficientnet_b0"  # b0-b7

evaluation:
  save_predictions: true
  max_visualization_samples: 20

coverage:
  tray_model_path: ""
  leaf_model_path: ""
  tray_input_size: 224    # tray 检测分辨率
  leaf_use_original: true # leaf 使用原始分辨率
  min_coverage: 0.02
  seed_growth_iterations: 8
  erosion_kernel_size: 2
  save_visualization: true

paths:
  output_dir: "./outputs"
  log_dir: "./outputs/logs"
  checkpoint_dir: "./outputs/checkpoints"
  eval_dir: "./outputs/evaluation_results"
```

### 3.2 消融实验配置 `configs/ablation.yaml`

精简现有 `Crop_Segmentation/config.yml`，只保留 UNet 和 UNet3Plus：

```yaml
# configs/ablation.yaml
data:
  image_path: ""
  label_path: ""
  image_width: 320
  image_height: 224
  class_map:
    Background: [0, 0, 0]
    Leaf: [0, 255, 0]

training:
  epoch: 200
  batch_size: 8
  model: "UNet3+"        # "UNet" 或 "UNet3+"
  pre_trained_weights: ""

models_detail:
  Unet:
    Attention: ""         # CBAM / SE / 空
```

---

## 4. 统一 CLI 入口 `main.py`

创建一个统一的命令行入口，支持所有核心操作：

```python
# main.py - 统一 CLI 入口
"""
用法:
  python main.py train --config configs/default.yaml --target leaf
  python main.py train --config configs/default.yaml --target tray
  python main.py evaluate --config configs/default.yaml --target leaf
  python main.py coverage --image /path/to/image.jpg
  python main.py coverage --batch /path/to/base_dir
  python main.py ablation --config configs/ablation.yaml --model UNet
"""
import argparse

def main():
    parser = argparse.ArgumentParser(description="SmartFarm Segmentation")
    subparsers = parser.add_subparsers(dest="command")

    # train 子命令
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--config", default="configs/default.yaml")
    train_parser.add_argument("--target", choices=["leaf", "tray"], required=True)

    # evaluate 子命令
    eval_parser = subparsers.add_parser("evaluate")
    eval_parser.add_argument("--config", default="configs/default.yaml")
    eval_parser.add_argument("--target", choices=["leaf", "tray"], required=True)

    # coverage 子命令
    cov_parser = subparsers.add_parser("coverage")
    cov_parser.add_argument("--config", default="configs/default.yaml")
    cov_group = cov_parser.add_mutually_exclusive_group(required=True)
    cov_group.add_argument("--image", help="单张图片路径")
    cov_group.add_argument("--batch", help="批量处理目录路径")

    # ablation 子命令
    abl_parser = subparsers.add_parser("ablation")
    abl_parser.add_argument("--config", default="configs/ablation.yaml")
    abl_parser.add_argument("--model", choices=["UNet", "UNet3+"], required=True)

    args = parser.parse_args()
    # ... dispatch to corresponding module
```

---

## 5. 各模块重构详细说明

### 5.1 `models/efficient_unet3plus.py`

**来源**: `EfficientUNet3Plus.py`

**改动**:
- 文件重命名为 snake_case
- 保持模型架构代码不变 (`ConvWithActivation`, `ModifiedEfficientNet`, `UNet3Plus`)
- 移除文件顶部的硬编码测试代码（如果有）
- 确保 `n_cls` 和 `backbone_version` 可通过参数传入，不依赖全局变量

### 5.2 `data/dataset.py`

**来源**: `mydataset.py`

**改动**:
- 重命名为 `dataset.py`
- 将 augmentation 参数从硬编码改为从配置文件读取
- 保持 `CustomImageDataset` 类的核心逻辑不变
- 添加 `create_dataloaders()` 工厂函数，封装 KFold 分割 + DataLoader 创建逻辑（当前散落在 `train_kfold.py` 和 `evaluate_kfold.py` 中）

### 5.3 `data/preprocessing.py`

**来源**: `coco2mask.py` + `utils/polygon_top_leaf.py` + `utils/polygon_top_tray.py` + `utils/polygon_side.py`

**改动**:
- 合并所有 mask 生成工具到一个文件
- 提供统一接口：`generate_masks(annotation_dir, output_dir, target="leaf"|"tray"|"side", format="voc"|"coco")`
- 消除三个 `polygon_*.py` 之间的重复代码（它们逻辑几乎相同，只是过滤的 label name 不同）

### 5.4 `utils/device.py`

**来源**: `coverage_rate_calculation_v5_test.py` 和 `calculate_coverage_for_all_v3.py` 中重复的 `get_device()`

**改动**:
- 提取为独立模块，全项目统一调用
- 支持配置文件中的 `device: "auto"` 选项

```python
# utils/device.py
import torch

def get_device(preference: str = "auto") -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
```

### 5.5 `utils/metrics.py`

**来源**: `evaluate_kfold.py` 中的 `calculate_metrics()` 和 `calculate_multiclass_metrics()`

**改动**:
- 提取为独立模块
- 保持现有指标计算逻辑 (precision, recall, F1, IoU, accuracy, specificity)
- 添加 `convert_to_native()` 工具函数（当前在 evaluate_kfold.py 的 evaluate_kfold_models 函数内部定义）

### 5.6 `utils/visualization.py`

**来源**: `coverage_rate_calculation_v5_test.py` 中的 `visualize_leaf_only()`、`visualize_tray_only()`、`visualize_all_trays()`、`create_visualization()` (from v3 batch)、`put_text_with_shadow()` 以及 `evaluate_kfold.py` 中的 `save_predictions()`

**改动**:
- 将所有可视化函数集中到一个模块
- 消除 `put_text_with_shadow()` 在多处的重复定义
- 提供统一的可视化接口：
  - `visualize_coverage(original, tray_mask, leaf_mask, coverage_info) -> np.ndarray`
  - `visualize_segmentation_predictions(imgs, preds, gts, save_dir)`
  - `visualize_leaf_only(...)`, `visualize_tray_only(...)`, `visualize_all_trays(...)`

### 5.7 `utils/mask_export.py`

**来源**: `utils/mask2PascalVOC.py`

**改动**:
- 直接迁移，重命名为 snake_case
- 保持 mask-to-polygon 和 VOC XML 生成逻辑不变

### 5.8 `training/train_kfold.py`

**来源**: `train_kfold.py`

**改动**:
- 移除顶部的 `CONFIG` 硬编码字典，改为从 `configs/default.yaml` 读取
- 将 `to_rgb()`、`visualize_predictions()` 移到 `utils/visualization.py`
- 将 KFold 数据分割逻辑移到 `data/dataset.py` 的工厂函数中
- 保持核心训练逻辑不变：`train_one_epoch()`, `validate()`, `train_single_fold()`, `train_kfold()`
- 使用 `utils/device.py` 的 `get_device()`
- 输出路径改为 `outputs/checkpoints/{target}/fold{n}/` 和 `outputs/logs/{target}/fold{n}/`

### 5.9 `training/evaluate_kfold.py`

**来源**: `evaluate_kfold.py`

**改动**:
- 移除顶部的 `EVAL_CONFIG` 硬编码字典，改为从配置文件读取
- 将 `calculate_metrics()` 和 `calculate_multiclass_metrics()` 移到 `utils/metrics.py`
- 将 `save_predictions()` 移到 `utils/visualization.py`
- 将 `convert_to_native()` 移到 `utils/metrics.py`
- 保持核心评估逻辑不变：`evaluate_model()`, `evaluate_kfold_models()`, `test_on_new_images()`
- 输出路径改为 `outputs/evaluation_results/{target}/`

### 5.10 `coverage/calculator.py`

**来源**: `coverage_rate_calculation_v5_test.py` 和 `calculate_coverage_for_all_v3.py` 中的核心算法

**改动**:
- 提取以下核心函数为独立模块（消除两个文件间的重复）：
  - `get_largest_tray_mask(tray_mask, remove_overlapping=True)` — 连通域分析 + 最大 tray 提取 + 重叠区域移除
  - `get_leaves_belonging_to_main_tray(tray_mask, leaf_mask, growth_iterations=8)` — 种子区域生长算法
  - `calculate_coverage(image, tray_model, leaf_model, config) -> dict` — 完整的单图 coverage 计算流程
- 所有参数（erosion kernel size、growth iterations、min coverage 等）从配置文件读取
- 模型加载逻辑提取为 `load_models(config) -> (tray_model, leaf_model)`

### 5.11 `coverage/batch_process.py`

**来源**: `calculate_coverage_for_all_v3.py`

**改动**:
- 保持批量处理逻辑不变：`process_single_image()`, `process_m_folder()`, `process_r_folder()`, `process_all_folders()`
- 移除重复的 `get_largest_tray_mask()`、`get_leaves_belonging_to_main_tray_v4()`、`create_visualization()`、`get_device()`，改为从 `coverage/calculator.py`、`utils/visualization.py`、`utils/device.py` 导入
- 移除硬编码的模型路径和 base_path，改为从配置文件读取
- 保持 argparse CLI 接口，但也支持从 `main.py` 调用

### 5.12 `coverage/single_image.py`

**来源**: `coverage_rate_calculation_v5_test.py`

**改动**:
- 保留单图处理 + 交互式可视化 (cv2.imshow) 的功能
- 移除重复函数，改为从 `coverage/calculator.py` 和 `utils/visualization.py` 导入
- 移除硬编码路径，改为 CLI 参数或配置文件

### 5.13 `ablation/` 消融实验模块

**来源**: `Crop_Segmentation/` 中的核心文件

**改动**:
- 保持 TensorFlow/Keras 框架不变
- `train.py`: 精简自 `Crop_Segmentation/train.py`，移除不需要的模型分支（只保留 UNet 和 UNet3+ 的 import 逻辑）
- `evaluate.py`: 来自 `Crop_Segmentation/evaluation.py`，保持 `sorensen_dices()` 和 `Evaluation()` 不变
- `config.yml`: 精简自 `Crop_Segmentation/config.yml`，移除不需要的模型配置
- `models/unet.py`: 来自 `Crop_Segmentation/Model/Unet.py`，修改 `config.yml` 的读取路径为相对于 `ablation/` 目录
- `models/unet3plus.py`: 来自 `Crop_Segmentation/Model/UNet3Plus.py`，同样修改配置路径
- `models/modules/`: 仅保留 UNet 和 UNet3Plus 实际依赖的模块文件（Attention.py, Convolution.py）
- `dataloader.py`: 来自 `Crop_Segmentation/DataLoader/TestPoolDataloader.py`
- `loss.py`: 来自 `Crop_Segmentation/loss.py`
- `metrics.py`: 来自 `Crop_Segmentation/metrics.py`

**关键修改**: 所有 TF 模型文件中的 `with open('config.yml')` 路径需要更新为 `ablation/config.yml` 或使用相对路径

---

## 6. 文件迁移映射表

| 原文件 | 目标位置 | 操作 |
|--------|---------|------|
| `EfficientUNet3Plus.py` | `models/efficient_unet3plus.py` | 移动+重命名 |
| `mydataset.py` | `data/dataset.py` | 移动+重构 |
| `coco2mask.py` | `data/preprocessing.py` | 合并 |
| `utils/polygon_top_leaf.py` | `data/preprocessing.py` | 合并 |
| `utils/polygon_top_tray.py` | `data/preprocessing.py` | 合并 |
| `utils/polygon_side.py` | `data/preprocessing.py` | 合并 |
| `utils/mask2PascalVOC.py` | `utils/mask_export.py` | 移动+重命名 |
| `loss/focal.py` | `losses/focal.py` | 移动 |
| `train_kfold.py` | `training/train_kfold.py` | 移动+重构 |
| `evaluate_kfold.py` | `training/evaluate_kfold.py` | 移动+重构 |
| `coverage_rate_calculation_v5_test.py` | `coverage/calculator.py` + `coverage/single_image.py` | 拆分 |
| `calculate_coverage_for_all_v3.py` | `coverage/calculator.py` + `coverage/batch_process.py` | 拆分 |
| `Crop_Segmentation/train.py` | `ablation/train.py` | 移动+精简 |
| `Crop_Segmentation/evaluation.py` | `ablation/evaluate.py` | 移动+重命名 |
| `Crop_Segmentation/config.yml` | `ablation/config.yml` | 移动+精简 |
| `Crop_Segmentation/loss.py` | `ablation/loss.py` | 移动 |
| `Crop_Segmentation/metrics.py` | `ablation/metrics.py` | 移动 |
| `Crop_Segmentation/DataLoader/TestPoolDataloader.py` | `ablation/dataloader.py` | 移动+重命名 |
| `Crop_Segmentation/Model/Unet.py` | `ablation/models/unet.py` | 移动+修改路径 |
| `Crop_Segmentation/Model/UNet3Plus.py` | `ablation/models/unet3plus.py` | 移动+修改路径 |
| `Crop_Segmentation/Model/Module/Attention.py` | `ablation/models/modules/attention.py` | 移动(如需要) |
| `Crop_Segmentation/Model/Module/Convolution.py` | `ablation/models/modules/convolution.py` | 移动(如需要) |
| — | `utils/device.py` | 新建 |
| — | `utils/metrics.py` | 新建(提取) |
| — | `utils/visualization.py` | 新建(提取) |
| — | `configs/default.yaml` | 新建 |
| — | `configs/ablation.yaml` | 新建(精简) |
| — | `main.py` | 新建 |

---

## 7. 执行步骤（按顺序）

### Phase 1: 准备工作

1. **初始化 git 仓库**（如果还没有的话），创建初始 commit 保存当前状态
2. **创建目标目录结构**：
   ```
   mkdir -p configs models data losses utils training coverage ablation/models/modules outputs scripts
   ```

### Phase 2: 创建基础设施文件（新建）

3. **创建 `configs/default.yaml`** — 主模型配置（参见第 3.1 节）
4. **创建 `configs/ablation.yaml`** — 消融实验配置（参见第 3.2 节）
5. **创建 `utils/device.py`** — 设备选择工具（参见第 5.4 节）
6. **创建 `utils/metrics.py`** — 从 `evaluate_kfold.py` 提取 `calculate_metrics()`、`calculate_multiclass_metrics()`、`convert_to_native()`
7. **创建 `utils/visualization.py`** — 从 `coverage_rate_calculation_v5_test.py` 和 `evaluate_kfold.py` 提取所有可视化函数

### Phase 3: 迁移核心模块

8. **迁移模型**: `EfficientUNet3Plus.py` → `models/efficient_unet3plus.py`
   - 重命名文件，移除硬编码，确保 import 路径正确
9. **迁移数据集**: `mydataset.py` → `data/dataset.py`
   - 添加 `create_kfold_dataloaders()` 工厂函数
10. **合并预处理工具**: `coco2mask.py` + `utils/polygon_*.py` → `data/preprocessing.py`
11. **迁移 Loss**: `loss/focal.py` → `losses/focal.py`
12. **迁移 mask 导出**: `utils/mask2PascalVOC.py` → `utils/mask_export.py`

### Phase 4: 迁移训练和评估模块

13. **重构训练脚本**: `train_kfold.py` → `training/train_kfold.py`
    - 移除 CONFIG 硬编码，改为加载 `configs/default.yaml`
    - 替换内联的 `to_rgb()`、`visualize_predictions()` 为 `utils/visualization.py` 的导入
    - 替换内联的设备选择为 `utils/device.py` 的导入
    - 更新所有 import 路径（`from models.efficient_unet3plus import UNet3Plus` 等）
    - 更新输出路径为 `outputs/` 下的子目录

14. **重构评估脚本**: `evaluate_kfold.py` → `training/evaluate_kfold.py`
    - 移除 EVAL_CONFIG 硬编码，改为加载配置文件
    - 替换内联的 `calculate_metrics()`、`calculate_multiclass_metrics()` 为 `utils/metrics.py` 的导入
    - 替换内联的 `save_predictions()` 为 `utils/visualization.py` 的导入
    - 替换内联的 `convert_to_native()` 为 `utils/metrics.py` 的导入
    - 更新所有 import 路径

### Phase 5: 迁移 Coverage 模块

15. **创建 `coverage/calculator.py`** — 核心算法模块
    - 从 `coverage_rate_calculation_v5_test.py` 和 `calculate_coverage_for_all_v3.py` 提取共享函数：
      - `load_models(config) -> (tray_model, leaf_model)`
      - `get_largest_tray_mask(tray_mask, remove_overlapping=True)`
      - `get_leaves_belonging_to_main_tray(tray_mask, leaf_mask, growth_iterations)`
      - `predict_tray(model, image, device, input_size=224) -> mask`
      - `predict_leaf(model, image, device, use_original_size=True) -> mask`
      - `calculate_coverage(image_path, tray_model, leaf_model, config) -> dict`
    - 所有参数从 config 读取，不再硬编码

16. **创建 `coverage/single_image.py`** — 单图交互式处理
    - 从 `coverage_rate_calculation_v5_test.py` 保留交互式可视化逻辑 (cv2.imshow)
    - 调用 `coverage/calculator.py` 和 `utils/visualization.py`
    - 支持 CLI 参数指定图片路径

17. **创建 `coverage/batch_process.py`** — 批量处理
    - 从 `calculate_coverage_for_all_v3.py` 保留批量遍历逻辑
    - `process_single_image()`, `process_m_folder()`, `process_r_folder()`, `process_all_folders()`
    - 调用 `coverage/calculator.py` 的 `calculate_coverage()`
    - 保持 argparse CLI 接口

### Phase 6: 迁移消融实验模块

18. **迁移消融实验配置**: `Crop_Segmentation/config.yml` → `ablation/config.yml`
    - 精简配置，只保留 UNet 和 UNet3+ 相关选项
    - 移除所有注释掉的旧配置

19. **迁移消融实验模型**:
    - `Crop_Segmentation/Model/Unet.py` → `ablation/models/unet.py`
    - `Crop_Segmentation/Model/UNet3Plus.py` → `ablation/models/unet3plus.py`
    - 修改 `config.yml` 读取路径（从 `with open('config.yml')` 改为相对于 ablation 目录）
    - 检查 `Module/Attention.py` 和 `Module/Convolution.py` 的依赖关系，按需迁移到 `ablation/models/modules/`

20. **迁移消融实验训练脚本**: `Crop_Segmentation/train.py` → `ablation/train.py`
    - 精简模型 import 分支，只保留 UNet 和 UNet3+
    - 更新 import 路径

21. **迁移消融实验辅助文件**:
    - `Crop_Segmentation/evaluation.py` → `ablation/evaluate.py`
    - `Crop_Segmentation/loss.py` → `ablation/loss.py`
    - `Crop_Segmentation/metrics.py` → `ablation/metrics.py`
    - `Crop_Segmentation/DataLoader/TestPoolDataloader.py` → `ablation/dataloader.py`

### Phase 7: 创建统一入口和清理

22. **创建 `main.py`** — 统一 CLI 入口（参见第 4 节）

23. **创建 `__init__.py` 文件** — 在每个 Python 包目录下添加：
    - `models/__init__.py`
    - `data/__init__.py`
    - `losses/__init__.py`
    - `utils/__init__.py`
    - `training/__init__.py`
    - `coverage/__init__.py`
    - `ablation/__init__.py`
    - `ablation/models/__init__.py`
    - `ablation/models/modules/__init__.py`

24. **创建 `.gitignore`**:
    ```
    outputs/
    __pycache__/
    *.pyc
    .DS_Store
    *.h5
    *.pth
    ```

25. **创建 `requirements.txt`**:
    ```
    # PyTorch (主模型)
    torch
    torchvision
    albumentations
    scikit-learn
    opencv-python
    numpy
    scipy
    tensorboard
    tqdm
    pyyaml
    pycocotools

    # TensorFlow (消融实验)
    tensorflow
    ```

### Phase 8: 删除旧文件

26. **删除根目录冗余文件**（参见第 1.3 节的删除清单）
27. **删除 `Crop_Segmentation/` 整个目录**（所有需要的文件已迁移到 `ablation/`）
28. **删除 `backbone/` 目录**（未使用的自定义 EfficientNet）
29. **删除旧的 `utils/` 目录**（内容已合并到新的 `data/preprocessing.py` 和 `utils/mask_export.py`）
30. **删除旧的 `loss/` 目录**（已迁移到 `losses/`）
31. **删除 `evaluation_results/` 目录**（运行时输出，重构后会生成到 `outputs/evaluation_results/`）

### Phase 9: 验证

32. **验证 import 路径**：确保所有模块间的 import 正确
33. **验证训练流程**：`python main.py train --config configs/default.yaml --target leaf` 能正常启动
34. **验证评估流程**：`python main.py evaluate --config configs/default.yaml --target leaf` 能正常运行
35. **验证 coverage 流程**：`python main.py coverage --image /path/to/test.jpg` 能正常计算
36. **验证消融实验**：`python main.py ablation --config configs/ablation.yaml --model UNet` 能正常启动