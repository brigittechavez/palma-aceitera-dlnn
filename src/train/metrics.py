"""Metrics for imbalanced binary classification, implemented from first principles with NumPy.

scikit-learn is deliberately not a dependency: implementing the metrics explicitly keeps
the computation transparent and auditable, and avoids a heavy native dependency in the
inference environment.

Every function operates on the probability of the positive class (``oil_palm``).
"""
from __future__ import annotations

import numpy as np


def confusion(labels: np.ndarray, preds: np.ndarray) -> tuple[int, int, int, int]:
    """Binary confusion matrix as ``(tn, fp, fn, tp)``."""
    labels = labels.astype(bool)
    preds = preds.astype(bool)
    tp = int(np.sum(labels & preds))
    tn = int(np.sum(~labels & ~preds))
    fp = int(np.sum(~labels & preds))
    fn = int(np.sum(labels & ~preds))
    return tn, fp, fn, tp


def _safe_div(numerator: float, denominator: float) -> float:
    """Division that returns 0.0 when the denominator is 0 (absent class)."""
    return float(numerator / denominator) if denominator else 0.0


def roc_auc(labels: np.ndarray, probs: np.ndarray) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic.

    Equals the probability that a random positive receives a higher score than a random
    negative. Averaged ranks are used so that ties are handled correctly.

    Args:
        labels: ground-truth labels (0/1).
        probs: positive-class probabilities.

    Returns:
        ROC-AUC, or NaN if only one class is present.
    """
    positives = labels == 1
    n_pos, n_neg = int(positives.sum()), int((~positives).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(probs, kind="mergesort")
    sorted_probs = probs[order]
    ranks = np.empty(len(probs), dtype=np.float64)
    i = 0
    while i < len(sorted_probs):
        j = i
        while j + 1 < len(sorted_probs) and sorted_probs[j + 1] == sorted_probs[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0  # average rank, 1-based
        i = j + 1
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(labels: np.ndarray, probs: np.ndarray) -> float:
    """Average precision (area under the precision-recall curve).

    Computed as ``sum_n (R_n - R_{n-1}) * P_n`` over predictions sorted by decreasing
    probability; this is the standard, non-interpolated estimator.

    Args:
        labels: ground-truth labels (0/1).
        probs: positive-class probabilities.

    Returns:
        Average precision, or NaN if there are no positives.
    """
    if labels.sum() == 0:
        return float("nan")
    order = np.argsort(-probs, kind="mergesort")
    sorted_labels = labels[order]
    tp_cum = np.cumsum(sorted_labels)
    precision = tp_cum / np.arange(1, len(labels) + 1)
    recall = tp_cum / labels.sum()
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - recall_prev) * precision))


def compute_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute the metric set reported throughout the project.

    Args:
        labels: ground-truth labels (0/1).
        probs: positive-class probabilities.
        threshold: decision threshold.

    Returns:
        Accuracy, per-class and macro F1, precision/recall of the positive class, the
        confusion counts and, when both classes are present, ROC-AUC and PR-AUC.
    """
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion(labels, preds)

    precision_pos = _safe_div(tp, tp + fp)
    recall_pos = _safe_div(tp, tp + fn)
    f1_pos = _safe_div(2 * precision_pos * recall_pos, precision_pos + recall_pos)
    # F1 of the negative class, required for the macro average.
    precision_neg = _safe_div(tn, tn + fn)
    recall_neg = _safe_div(tn, tn + fp)
    f1_neg = _safe_div(2 * precision_neg * recall_neg, precision_neg + recall_neg)

    out = {
        "threshold": float(threshold),
        "accuracy": _safe_div(tp + tn, len(labels)),
        "f1_pos": f1_pos,
        "f1_neg": f1_neg,
        "f1_macro": (f1_pos + f1_neg) / 2,
        "precision_pos": precision_pos,
        "recall_pos": recall_pos,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
    if len(np.unique(labels)) > 1:
        out["roc_auc"] = roc_auc(labels, probs)
        out["pr_auc"] = average_precision(labels, probs)
    return out


def best_threshold(labels: np.ndarray, probs: np.ndarray, metric: str = "f1_pos") -> tuple[float, float]:
    """Search the decision threshold that maximises ``metric``.

    Intended for the validation split only; the selected threshold is then applied
    unchanged to the test split. Candidates are the observed probability values, which
    cover every distinguishable cut-off; if there are too many they are subsampled by
    quantiles.

    Args:
        labels: ground-truth labels (0/1).
        probs: positive-class probabilities.
        metric: key of :func:`compute_metrics` to maximise.

    Returns:
        ``(best_threshold, best_metric_value)``.
    """
    candidates = np.unique(np.round(np.asarray(probs, dtype=np.float64), 4))
    if len(candidates) > 500:
        candidates = np.unique(np.quantile(candidates, np.linspace(0, 1, 500)))
    best_value, best_score = 0.5, -1.0
    for threshold in candidates:
        score = compute_metrics(labels, probs, float(threshold))[metric]
        if score > best_score:
            best_value, best_score = float(threshold), score
    return best_value, best_score


def metrics_by_group(labels: np.ndarray, probs: np.ndarray, groups: np.ndarray, threshold: float) -> dict:
    """Compute :func:`compute_metrics` separately for each group (e.g. annotator score band).

    Args:
        labels: ground-truth labels (0/1).
        probs: positive-class probabilities.
        groups: group identifier of each sample.
        threshold: decision threshold.

    Returns:
        Mapping ``group -> {"n": size, **metrics}``.
    """
    labels, probs, groups = np.asarray(labels), np.asarray(probs), np.asarray(groups)
    out = {}
    for group in sorted(set(groups.tolist())):
        mask = groups == group
        if mask.sum() == 0:
            continue
        out[str(group)] = {"n": int(mask.sum()), **compute_metrics(labels[mask], probs[mask], threshold)}
    return out
