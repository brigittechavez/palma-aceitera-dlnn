"""Statistical evaluation: confidence intervals, paired significance tests and calibration.

A single test-set point estimate does not say whether a 1-point F1 difference between
two models is real. This module provides the tools used in the report to answer that:

* :func:`bootstrap_ci` -- percentile bootstrap confidence intervals for any metric;
* :func:`paired_bootstrap_diff` -- CI of the difference between two models evaluated on
  the same images (the pairing removes the variance shared by both models);
* :func:`mcnemar_test` -- exact McNemar test on the discordant predictions;
* :func:`expected_calibration_error`, :func:`reliability_bins` -- calibration diagnostics;
* :func:`fit_temperature` -- post-hoc temperature scaling (Guo et al., 2017), fitted on
  the validation split only.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

MetricFn = Callable[[np.ndarray, np.ndarray], float]
EPS = 1e-7


def bootstrap_ci(labels: np.ndarray, scores: np.ndarray, metric: MetricFn, n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 0) -> dict[str, float]:
    """Percentile bootstrap confidence interval of ``metric(labels, scores)``.

    Resampling is stratified by class, so every replicate keeps the original prevalence;
    with ~11 % positives an unstratified resample could contain very few positives and
    inflate the interval artificially.

    Returns:
        ``{"estimate", "low", "high", "std"}``.
    """
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    values = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        values[b] = metric(labels[idx], scores[idx])
    low, high = np.nanpercentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"estimate": float(metric(labels, scores)), "low": float(low), "high": float(high),
            "std": float(np.nanstd(values))}


def paired_bootstrap_diff(labels: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray, metric: MetricFn,
                          n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict[str, float]:
    """Confidence interval of ``metric(B) - metric(A)`` on the same resampled images.

    Returns:
        ``{"diff", "low", "high", "p_b_not_better"}``, where the last entry is the
        fraction of replicates in which B does not beat A (a one-sided bootstrap p-value).
    """
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        diffs[b] = metric(labels[idx], scores_b[idx]) - metric(labels[idx], scores_a[idx])
    low, high = np.nanpercentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"diff": float(metric(labels, scores_b) - metric(labels, scores_a)), "low": float(low),
            "high": float(high), "p_b_not_better": float(np.mean(diffs <= 0))}


def mcnemar_test(labels: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float]:
    """Exact (binomial) McNemar test for two classifiers on the same samples.

    Only the discordant pairs carry information: ``b01`` = A right and B wrong,
    ``b10`` = A wrong and B right. Under H0 (equal error rates) each discordant pair is a
    fair coin flip, so the two-sided p-value is a binomial tail probability.
    """
    correct_a, correct_b = pred_a == labels, pred_b == labels
    b01 = int(np.sum(correct_a & ~correct_b))
    b10 = int(np.sum(~correct_a & correct_b))
    n = b01 + b10
    if n == 0:
        return {"a_right_b_wrong": 0, "a_wrong_b_right": 0, "p_value": 1.0}
    k = min(b01, b10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"a_right_b_wrong": b01, "a_wrong_b_right": b10, "p_value": float(min(1.0, 2 * tail))}


def reliability_bins(labels: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    """Per-bin confidence and accuracy of the predicted class (reliability diagram data).

    The predicted-class confidence ``max(p, 1 - p)`` is binned on [0.5, 1.0]; a perfectly
    calibrated model has accuracy equal to confidence in every bin.
    """
    confidence = np.maximum(probs, 1 - probs)
    correct = ((probs >= 0.5).astype(int) == labels).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence >= lo) & ((confidence < hi) if hi < 1.0 else (confidence <= hi))
        if mask.any():
            bins.append({"low": float(lo), "high": float(hi), "count": int(mask.sum()),
                         "confidence": float(confidence[mask].mean()), "accuracy": float(correct[mask].mean())})
    return bins


def expected_calibration_error(labels: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """ECE: bin-size-weighted mean of |accuracy - confidence| over the reliability bins."""
    bins = reliability_bins(labels, probs, n_bins)
    total = sum(b["count"] for b in bins)
    return float(sum(b["count"] * abs(b["accuracy"] - b["confidence"]) for b in bins) / total)


def brier_score(labels: np.ndarray, probs: np.ndarray) -> float:
    """Mean squared error between the positive-class probability and the label."""
    return float(np.mean((probs - labels) ** 2))


def _logit(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Rescale probabilities by a temperature.

    With two classes, ``softmax(z / T)[1] = sigmoid((z1 - z0) / T)`` and
    ``z1 - z0 = logit(p)``, so the stored probabilities are sufficient: the logits are
    not needed.
    """
    return 1.0 / (1.0 + np.exp(-_logit(probs) / temperature))


def fit_temperature(labels: np.ndarray, probs: np.ndarray) -> float:
    """Temperature minimising the negative log-likelihood (golden-section search on log T).

    Temperature scaling is a single monotone transformation, so it changes calibration
    but never the ranking of the samples: ROC-AUC and PR-AUC are unaffected.
    """
    logits = _logit(probs)

    def nll(log_t: float) -> float:
        p = np.clip(1.0 / (1.0 + np.exp(-logits / math.exp(log_t))), EPS, 1 - EPS)
        return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))

    lo, hi = math.log(0.05), math.log(20.0)
    ratio = (math.sqrt(5) - 1) / 2
    for _ in range(100):
        a, b = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
        if nll(a) < nll(b):
            hi = b
        else:
            lo = a
    return float(math.exp((lo + hi) / 2))
