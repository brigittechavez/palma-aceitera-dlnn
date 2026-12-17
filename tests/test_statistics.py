"""Tests for the statistical evaluation utilities against known values and synthetic data."""
from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.statistics import (
    apply_temperature, bootstrap_ci, expected_calibration_error, fit_temperature,
    mcnemar_test, paired_bootstrap_diff,
)
from src.train.metrics import roc_auc


def test_mcnemar_matches_binomial_reference() -> None:
    # 1 vs 9 discordant pairs: two-sided exact p = 2 * P(X <= 1 | n=10, p=0.5) = 22/1024.
    labels = np.ones(10, dtype=int)
    pred_a = np.array([1] + [0] * 9)
    pred_b = np.array([0] + [1] * 9)
    result = mcnemar_test(labels, pred_a, pred_b)
    assert result["a_right_b_wrong"] == 1 and result["a_wrong_b_right"] == 9
    assert result["p_value"] == pytest.approx(22 / 1024)


def test_mcnemar_identical_models_is_not_significant() -> None:
    labels = np.array([0, 1, 1, 0])
    preds = np.array([0, 1, 0, 0])
    assert mcnemar_test(labels, preds, preds)["p_value"] == 1.0


def test_temperature_recovers_the_true_temperature() -> None:
    rng = np.random.default_rng(0)
    true_logits = rng.normal(0, 2, 20000)
    labels = (rng.random(20000) < 1 / (1 + np.exp(-true_logits))).astype(int)
    overconfident = 1 / (1 + np.exp(-3.0 * true_logits))  # logits inflated 3x
    assert fit_temperature(labels, overconfident) == pytest.approx(3.0, rel=0.05)


def test_temperature_scaling_reduces_ece_and_preserves_ranking() -> None:
    rng = np.random.default_rng(1)
    logits = rng.normal(0, 2, 5000)
    labels = (rng.random(5000) < 1 / (1 + np.exp(-logits))).astype(int)
    probs = 1 / (1 + np.exp(-4.0 * logits))
    calibrated = apply_temperature(probs, fit_temperature(labels, probs))
    assert expected_calibration_error(labels, calibrated) < expected_calibration_error(labels, probs)
    # Equal up to the probability clipping at 1e-7, which merges a few saturated scores.
    assert roc_auc(labels, calibrated) == pytest.approx(roc_auc(labels, probs), abs=1e-4)


def test_bootstrap_interval_contains_the_estimate() -> None:
    rng = np.random.default_rng(2)
    labels = (rng.random(500) < 0.1).astype(int)
    scores = labels * 0.6 + rng.random(500) * 0.5
    ci = bootstrap_ci(labels, scores, roc_auc, n_boot=300)
    assert ci["low"] <= ci["estimate"] <= ci["high"]


def test_paired_difference_of_a_model_with_itself_is_zero() -> None:
    rng = np.random.default_rng(3)
    labels = (rng.random(300) < 0.2).astype(int)
    scores = rng.random(300)
    diff = paired_bootstrap_diff(labels, scores, scores, roc_auc, n_boot=200)
    assert diff["diff"] == 0.0 and diff["low"] == 0.0 and diff["high"] == 0.0
