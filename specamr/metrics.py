"""Discrimination metrics with case-grouped bootstrap intervals and a paired bootstrap test (Section V-D)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _two_classes(y) -> bool:
    y = np.asarray(y)
    return y.size > 0 and y.min() != y.max()


def auroc(y, score, sample_weight=None) -> float:
    return float(roc_auc_score(y, score, sample_weight=sample_weight)) if _two_classes(y) else float("nan")


def auprc(y, score, sample_weight=None) -> float:
    return float(average_precision_score(y, score, sample_weight=sample_weight)) if _two_classes(y) else float("nan")


METRICS = {"auroc": auroc, "auprc": auprc}


def _group_weights(groups, n_boot: int, seed: int):
    """Yield, per bootstrap replicate, how many times each row's group was drawn."""
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = inverse.max() + 1
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        draws = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
        yield draws[inverse]


def bootstrap_ci(y, score, groups, metric: str = "auroc", n_boot: int = 1000, seed: int = 0, level: float = 0.95):
    """Percentile interval from resampling groups (cases on DRIAMS-A, isolates on DRIAMS-B)."""
    f = METRICS[metric]
    y, score = np.asarray(y), np.asarray(score)
    vals = []
    for w in _group_weights(groups, n_boot, seed):
        keep = w > 0
        if _two_classes(y[keep]):
            vals.append(f(y[keep], score[keep], sample_weight=w[keep]))
    if not vals:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


def paired_bootstrap_test(y, score_a, score_b, groups, metric: str = "auroc", n_boot: int = 1000, seed: int = 0):
    """Observed metric(a) - metric(b) and a two-sided bootstrap p-value for 'no difference'."""
    f = METRICS[metric]
    y, a, b = np.asarray(y), np.asarray(score_a), np.asarray(score_b)
    observed = f(y, a) - f(y, b)
    diffs = []
    for w in _group_weights(groups, n_boot, seed):
        keep = w > 0
        if _two_classes(y[keep]):
            diffs.append(f(y[keep], a[keep], sample_weight=w[keep]) - f(y[keep], b[keep], sample_weight=w[keep]))
    diffs = np.asarray(diffs)
    if diffs.size == 0:
        return observed, float("nan")
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(observed), float(min(1.0, max(p, 1.0 / diffs.size)))
