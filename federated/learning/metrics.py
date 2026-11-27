"""Classification metrics implemented without scikit-learn."""
from __future__ import annotations

import numpy as np


def classification_metrics(y_true: list[int], y_pred: list[int], num_classes: int) -> dict:
    if len(y_true) != len(y_pred):
        raise ValueError("truth and prediction arrays must have equal length")
    if num_classes <= 0:
        raise ValueError("num_classes must be positive")
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for truth, prediction in zip(y_true, y_pred):
        matrix[int(truth), int(prediction)] += 1
    support = matrix.sum(axis=1)
    true_positive = np.diag(matrix)
    recall = np.divide(true_positive, support, out=np.zeros(num_classes, dtype=float), where=support > 0)
    predicted = matrix.sum(axis=0)
    precision = np.divide(true_positive, predicted, out=np.zeros(num_classes, dtype=float), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(num_classes, dtype=float), where=(precision + recall) > 0)
    present = support > 0
    return {
        "accuracy": float(true_positive.sum() / max(1, support.sum())),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "per_class_recall": recall.tolist(),
        "per_class_support": support.tolist(),
        "confusion_matrix": matrix.tolist(),
    }


def round_stability(validation_accuracies: list[float]) -> float | None:
    """Population standard deviation of consecutive validation-accuracy changes."""
    if len(validation_accuracies) < 2:
        return None
    changes = np.diff(np.asarray(validation_accuracies, dtype=float))
    return float(np.std(changes, ddof=0))
