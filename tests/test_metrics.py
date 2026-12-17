"""Tests of the NumPy metric implementations against brute-force definitions and known cases.

Because the metrics are implemented from first principles, these tests are what
guarantees that the reported numbers are correct.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.train.metrics import average_precision, best_threshold, compute_metrics, confusion, roc_auc


def brute_force_auc(labels: np.ndarray, probs: np.ndarray) -> float:
    """Direct definition of the AUC: fraction of correctly ordered (positive, negative) pairs."""
    pos = probs[labels == 1]
    neg = probs[labels == 0]
    wins = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


@pytest.mark.parametrize("seed", range(8))
def test_roc_auc_matches_brute_force(seed: int) -> None:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, 60)
    if labels.sum() in (0, len(labels)):
        pytest.skip("both classes are required")
    # Probabilities rounded to one decimal to force ties.
    probs = np.round(rng.random(60), 1)
    assert roc_auc(labels, probs) == pytest.approx(brute_force_auc(labels, probs), abs=1e-9)


def test_roc_auc_perfect_and_inverted() -> None:
    labels = np.array([0, 0, 1, 1])
    assert roc_auc(labels, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert roc_auc(labels, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
    # Constant score: every pair is tied, so the AUC is 0.5.
    assert roc_auc(labels, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)


def test_average_precision_known_case() -> None:
    # Descending order: 1, 0, 1, 1 -> precision at each hit: 1/1, 2/3, 3/4
    labels = np.array([1, 0, 1, 1])
    probs = np.array([0.9, 0.8, 0.7, 0.6])
    expected = (1 / 1 + 2 / 3 + 3 / 4) / 3
    assert average_precision(labels, probs) == pytest.approx(expected)


def test_average_precision_perfect_equals_one() -> None:
    labels = np.array([1, 1, 0, 0])
    assert average_precision(labels, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(1.0)


def test_average_precision_baseline_is_prevalence() -> None:
    """With random scores the PR-AUC converges to the positive-class prevalence."""
    rng = np.random.default_rng(0)
    labels = (rng.random(20000) < 0.11).astype(int)
    probs = rng.random(20000)
    assert average_precision(labels, probs) == pytest.approx(labels.mean(), abs=0.015)


def test_confusion_and_f1_hand_computed() -> None:
    labels = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    probs = np.array([0.9, 0.8, 0.2, 0.7, 0.1, 0.1, 0.1, 0.1])
    out = compute_metrics(labels, probs, threshold=0.5)
    assert (out["tn"], out["fp"], out["fn"], out["tp"]) == (4, 1, 1, 2)
    assert out["precision_pos"] == pytest.approx(2 / 3)
    assert out["recall_pos"] == pytest.approx(2 / 3)
    assert out["f1_pos"] == pytest.approx(2 / 3)
    assert out["accuracy"] == pytest.approx(6 / 8)
    # Negative-class F1: precision 4/5, recall 4/5 -> 0.8; macro = (2/3 + 0.8) / 2
    assert out["f1_macro"] == pytest.approx((2 / 3 + 0.8) / 2)


def test_threshold_extremes() -> None:
    """Threshold 0 predicts everything positive; a threshold above 1 predicts everything negative."""
    labels = np.array([1, 0, 1, 0])
    probs = np.array([0.6, 0.4, 0.7, 0.2])
    all_positive = compute_metrics(labels, probs, 0.0)
    assert all_positive["recall_pos"] == pytest.approx(1.0)
    assert all_positive["tn"] == 0
    all_negative = compute_metrics(labels, probs, 1.1)
    assert all_negative["tp"] == 0 and all_negative["f1_pos"] == 0.0


def test_best_threshold_separates_perfectly_separable_scores() -> None:
    """On perfectly separable scores the selected threshold must reach F1 = 1."""
    labels = np.array([0, 0, 0, 1, 1])
    probs = np.array([0.1, 0.2, 0.3, 0.7, 0.9])
    threshold, f1 = best_threshold(labels, probs, "f1_pos")
    assert f1 == pytest.approx(1.0)
    assert 0.3 < threshold <= 0.7


def test_confusion_sums_to_total() -> None:
    rng = np.random.default_rng(3)
    labels = rng.integers(0, 2, 500)
    preds = rng.integers(0, 2, 500)
    assert sum(confusion(labels, preds)) == 500
