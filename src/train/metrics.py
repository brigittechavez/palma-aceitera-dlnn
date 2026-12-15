"""Métricas de clasificación binaria desbalanceada, implementadas desde cero con NumPy.

No se usa scikit-learn: la política de control de aplicaciones de Windows de este equipo
bloquea una de sus DLL. Implementarlas a mano evita la dependencia y hace explícito el
cálculo, que es justamente lo que hay que defender ante el panel.

Todas las funciones trabajan sobre la probabilidad de la clase positiva (``con_palma``).
"""
from __future__ import annotations

import numpy as np


def confusion(labels: np.ndarray, preds: np.ndarray) -> tuple[int, int, int, int]:
    """Matriz de confusión binaria como ``(tn, fp, fn, tp)``."""
    labels = labels.astype(bool)
    preds = preds.astype(bool)
    tp = int(np.sum(labels & preds))
    tn = int(np.sum(~labels & ~preds))
    fp = int(np.sum(~labels & preds))
    fn = int(np.sum(labels & ~preds))
    return tn, fp, fn, tp


def _safe_div(numerator: float, denominator: float) -> float:
    """División que devuelve 0.0 cuando el denominador es 0 (clase ausente)."""
    return float(numerator / denominator) if denominator else 0.0


def roc_auc(labels: np.ndarray, probs: np.ndarray) -> float:
    """Área bajo la curva ROC mediante el estadístico de Mann-Whitney U.

    Equivale a la probabilidad de que un positivo al azar reciba mayor puntuación que un
    negativo al azar. Se usan rangos promediados para tratar correctamente los empates.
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
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0  # rango promedio, base 1
        i = j + 1
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(labels: np.ndarray, probs: np.ndarray) -> float:
    """Precisión promedio (área bajo la curva precisión-recall).

    Se calcula como ``sum_n (R_n - R_{n-1}) * P_n`` recorriendo las predicciones ordenadas
    de mayor a menor probabilidad, que es el estimador estándar y no interpola.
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
    """Conjunto de métricas que se reporta en todas las fases del proyecto.

    Args:
        labels: etiquetas verdaderas (0/1).
        probs: probabilidad de la clase positiva.
        threshold: umbral de decisión.
    """
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion(labels, preds)

    precision_pos = _safe_div(tp, tp + fp)
    recall_pos = _safe_div(tp, tp + fn)
    f1_pos = _safe_div(2 * precision_pos * recall_pos, precision_pos + recall_pos)
    # F1 de la clase negativa, para poder promediar (macro).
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
    """Busca en validación el umbral que maximiza la métrica indicada.

    Se recorren como candidatos los valores observados de probabilidad, que cubren todos
    los puntos de corte distinguibles; si son demasiados se submuestrean por cuantiles.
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
    """Métricas desglosadas por grupo (por ejemplo, por tramo de confianza del anotador)."""
    labels, probs, groups = np.asarray(labels), np.asarray(probs), np.asarray(groups)
    out = {}
    for group in sorted(set(groups.tolist())):
        mask = groups == group
        if mask.sum() == 0:
            continue
        out[str(group)] = {"n": int(mask.sum()), **compute_metrics(labels[mask], probs[mask], threshold)}
    return out
