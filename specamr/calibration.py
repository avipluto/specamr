"""Per-drug Platt scaling fitted on the validation part, and expected calibration error (Section IV-E)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def fit_platt(logit, y) -> tuple[float, float]:
    """p = sigmoid(a * logit + c) with a > 0. Falls back to the identity map if that is not possible."""
    logit, y = np.asarray(logit, dtype=np.float64), np.asarray(y)
    if y.size == 0 or y.min() == y.max():
        return 1.0, 0.0
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit.reshape(-1, 1), y)
    a, c = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    if a <= 0:
        warnings.warn("Platt slope <= 0; using uncalibrated scores for this drug")
        return 1.0, 0.0
    return a, c


def calibrate(preds: pd.DataFrame, fit_part: str = "val") -> tuple[pd.DataFrame, dict]:
    """Add column `p` (calibrated probability). One Platt map per drug, fitted on rows of `fit_part`."""
    out = preds.copy()
    out["p"] = np.nan
    maps = {}
    for drug, g in out.groupby("drug"):
        fit_rows = g[g["part"] == fit_part]
        a, c = fit_platt(fit_rows["logit"], fit_rows["y"])
        maps[drug] = (a, c)
        out.loc[g.index, "p"] = sigmoid(a * g["logit"].to_numpy() + c)
    return out, maps


def ece(p, y, n_bins: int = 15) -> float:
    """Expected calibration error with equal-width bins (eq. 10)."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    if p.size == 0:
        return float("nan")
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for k in range(n_bins):
        sel = b == k
        if sel.any():
            total += sel.mean() * abs(y[sel].mean() - p[sel].mean())
    return float(total)
