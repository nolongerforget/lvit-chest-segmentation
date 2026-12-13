"""Declared binary-mask metrics; pixel distances on the saved 224 x 224 grid."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure

METRICS = ("DSC", "IoU", "95HD", "ASD")


def segmentation_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred, truth = np.asarray(prediction, dtype=bool), np.asarray(target, dtype=bool)
    if pred.shape != truth.shape or pred.ndim != 2:
        raise ValueError("Metrics require equal two-dimensional masks")
    intersection = int((pred & truth).sum())
    total, union = int(pred.sum()+truth.sum()), int((pred | truth).sum())
    dice = 2*intersection/total if total else 1.0
    iou = intersection/union if union else 1.0
    if not pred.any() or not truth.any():
        distance = float(np.hypot(pred.shape[0]-1, pred.shape[1]-1)) if total else 0.0
        return {"DSC": dice, "IoU": iou, "95HD": distance, "ASD": distance}
    connectivity = generate_binary_structure(2, 1)
    pred_surface = pred ^ binary_erosion(pred, connectivity, border_value=0)
    true_surface = truth ^ binary_erosion(truth, connectivity, border_value=0)
    pred_to_truth = distance_transform_edt(~true_surface)[pred_surface]
    truth_to_pred = distance_transform_edt(~pred_surface)[true_surface]
    distances = np.concatenate((pred_to_truth, truth_to_pred))
    return {"DSC": dice, "IoU": iou,
            "95HD": float(np.percentile(distances, 95, method="linear")),
            "ASD": float(distances.mean())}
