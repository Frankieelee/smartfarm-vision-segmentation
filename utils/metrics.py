import numpy as np


def calculate_metrics(pred, gt):
    """
    Calculate segmentation metrics for binary masks.
    pred, gt: numpy arrays, shape (H, W), values in {0, 1}
    """
    pred = pred.astype(int)
    gt = gt.astype(int)

    TP = np.sum((pred == 1) & (gt == 1))
    TN = np.sum((pred == 0) & (gt == 0))
    FP = np.sum((pred == 1) & (gt == 0))
    FN = np.sum((pred == 0) & (gt == 1))

    epsilon = 1e-7

    precision = TP / (TP + FP + epsilon)
    recall = TP / (TP + FN + epsilon)
    f1 = 2 * precision * recall / (precision + recall + epsilon)
    iou = TP / (TP + FP + FN + epsilon)
    accuracy = (TP + TN) / (TP + TN + FP + FN + epsilon)
    specificity = TN / (TN + FP + epsilon)

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'iou': iou,
        'accuracy': accuracy,
        'specificity': specificity,
        'TP': TP,
        'TN': TN,
        'FP': FP,
        'FN': FN,
    }


def calculate_multiclass_metrics(pred, gt, num_classes=2):
    """
    Calculate per-class and averaged metrics.
    pred, gt: numpy arrays, shape (H, W), values in {0, ..., num_classes-1}
    """
    metrics_per_class = []

    for c in range(num_classes):
        pred_binary = (pred == c).astype(int)
        gt_binary = (gt == c).astype(int)
        metrics = calculate_metrics(pred_binary, gt_binary)
        metrics['class'] = c
        metrics_per_class.append(metrics)

    # Average metrics (excluding background class 0)
    avg_metrics = {
        'precision': np.mean([m['precision'] for m in metrics_per_class[1:]]),
        'recall': np.mean([m['recall'] for m in metrics_per_class[1:]]),
        'f1': np.mean([m['f1'] for m in metrics_per_class[1:]]),
        'iou': np.mean([m['iou'] for m in metrics_per_class[1:]]),
        'accuracy': metrics_per_class[0]['accuracy'],
    }

    return avg_metrics, metrics_per_class


def convert_to_native(obj):
    """Recursively convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_native(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_native(item) for item in obj]
    return obj
