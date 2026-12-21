"""Platt scaling evaluated out of fold."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def cross_fit_platt(
    scores: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int = 5
) -> np.ndarray:
    """Calibrated probabilities where no question is scored by a model that saw it."""
    out = np.empty(len(y))
    x = scores.reshape(-1, 1)
    for train, test in GroupKFold(folds).split(x, y, groups):
        out[test] = LogisticRegression().fit(x[train], y[train]).predict_proba(x[test])[:, 1]
    return out
