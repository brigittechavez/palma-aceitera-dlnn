"""Verifica las métricas propias contra definiciones por fuerza bruta y casos conocidos.

Como no se usa scikit-learn (su DLL está bloqueada en este equipo), estas pruebas son la
garantía de que los números del informe son correctos.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.train.metrics import average_precision, compute_metrics, confusion, roc_auc


def brute_force_auc(labels: np.ndarray, probs: np.ndarray) -> float:
    """Definición directa de la AUC: proporción de pares (positivo, negativo) bien ordenados."""
    pos = probs[labels == 1]
    neg = probs[labels == 0]
    wins = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


@pytest.mark.parametrize("seed", range(8))
def test_roc_auc_matches_brute_force(seed: int) -> None:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, 60)
    if labels.sum() in (0, len(labels)):
        pytest.skip("se necesita una clase de cada")
    # Probabilidades redondeadas a 1 decimal para forzar empates.
    probs = np.round(rng.random(60), 1)
    assert roc_auc(labels, probs) == pytest.approx(brute_force_auc(labels, probs), abs=1e-9)


def test_roc_auc_perfect_and_inverted() -> None:
    labels = np.array([0, 0, 1, 1])
    assert roc_auc(labels, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert roc_auc(labels, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
    # Puntuación constante: todos los pares empatan, la AUC es 0.5.
    assert roc_auc(labels, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)


def test_average_precision_known_case() -> None:
    # Orden descendente: 1, 0, 1, 1 -> precisiones en los aciertos: 1/1, 2/3, 3/4
    labels = np.array([1, 0, 1, 1])
    probs = np.array([0.9, 0.8, 0.7, 0.6])
    expected = (1 / 1 + 2 / 3 + 3 / 4) / 3
    assert average_precision(labels, probs) == pytest.approx(expected)


def test_average_precision_perfect_equals_one() -> None:
    labels = np.array([1, 1, 0, 0])
    assert average_precision(labels, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(1.0)


def test_average_precision_baseline_is_prevalence() -> None:
    """Con puntuaciones aleatorias, la PR-AUC tiende a la prevalencia de la clase positiva."""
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
    # F1 de la negativa: precisión 4/5, recall 4/5 -> 0.8; macro = (2/3 + 0.8)/2
    assert out["f1_macro"] == pytest.approx((2 / 3 + 0.8) / 2)


def test_threshold_extremes() -> None:
    """Umbral 0 predice todo positivo; umbral mayor que 1 predice todo negativo."""
    labels = np.array([1, 0, 1, 0])
    probs = np.array([0.6, 0.4, 0.7, 0.2])
    todo_pos = compute_metrics(labels, probs, 0.0)
    assert todo_pos["recall_pos"] == pytest.approx(1.0)
    assert todo_pos["tn"] == 0
    todo_neg = compute_metrics(labels, probs, 1.1)
    assert todo_neg["tp"] == 0 and todo_neg["f1_pos"] == 0.0


def test_confusion_sums_to_total() -> None:
    rng = np.random.default_rng(3)
    labels = rng.integers(0, 2, 500)
    preds = rng.integers(0, 2, 500)
    assert sum(confusion(labels, preds)) == 500
