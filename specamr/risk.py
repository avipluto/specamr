"""Risk-controlled two-threshold rule (Sections III and IV-F).

For one species-drug pair, the susceptible threshold t_S is chosen on calibration isolates with
Learn-then-Test fixed-sequence testing so that Pr[VME(t_S) <= alpha] >= 1 - delta, and the resistant
threshold t_R so that Pr[ME(t_R) <= beta] >= 1 - delta. Both hold per pair, for exchangeable data only.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binom

# Fixed grid, chosen before seeing any data (required for the guarantee).
GRID = np.round(np.linspace(0.001, 1.0, 1000), 6)


def min_calibration_size(alpha: float, delta: float) -> int:
    """Smallest n that allows any call: (1 - alpha)^n <= delta (eq. 12)."""
    return math.ceil(math.log(delta) / math.log(1 - alpha))


def susceptible_threshold(p_resistant, alpha: float, delta: float, grid=GRID) -> float:
    """Largest t_S on the ascending grid reached before the first non-rejection; 0.0 = no S calls."""
    p = np.sort(np.asarray(p_resistant, dtype=float))
    n = p.size
    if n == 0:
        return 0.0
    k = np.searchsorted(p, grid, side="left")           # resistant isolates with p < t  (VME count)
    pval = binom.cdf(k, n, alpha)
    fails = np.nonzero(pval > delta)[0]
    stop = fails[0] if fails.size else len(grid)
    return float(grid[stop - 1]) if stop > 0 else 0.0


def resistant_threshold(p_susceptible, beta: float, delta: float, grid=GRID) -> float:
    """Smallest t_R on the descending grid reached before the first non-rejection; 1.0 = no R calls."""
    p = np.sort(np.asarray(p_susceptible, dtype=float))
    n = p.size
    if n == 0:
        return 1.0
    g = grid[::-1]
    k = n - np.searchsorted(p, g, side="right")         # susceptible isolates with p > t  (ME count)
    pval = binom.cdf(k, n, beta)
    fails = np.nonzero(pval > delta)[0]
    stop = fails[0] if fails.size else len(g)
    return float(g[stop - 1]) if stop > 0 else 1.0


def select_thresholds(p, y, alpha: float, delta_vme: float, beta: float, delta_me: float) -> dict:
    p, y = np.asarray(p, dtype=float), np.asarray(y)
    t_s = susceptible_threshold(p[y == 1], alpha, delta_vme)
    t_r = max(resistant_threshold(p[y == 0], beta, delta_me), t_s)
    n_r, n_s = int((y == 1).sum()), int((y == 0).sum())
    return {"t_S": t_s, "t_R": t_r, "n_R_cal": n_r, "n_S_cal": n_s,
            "reportable_S": n_r >= min_calibration_size(alpha, delta_vme),
            "reportable_R": n_s >= min_calibration_size(beta, delta_me)}


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta_dist.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - a, k + 1, n - k))
    return lo, hi


def decide(p, t_s: float, t_r: float) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return np.where(p < t_s, "S", np.where(p > t_r, "R", "abstain"))


def evaluate(p, y, t_s: float, t_r: float) -> dict:
    """VME, ME (abstained isolates stay in the denominators, eqs. 2-3), coverage (eq. 4), NPV, PPV."""
    p, y = np.asarray(p, dtype=float), np.asarray(y)
    call = decide(p, t_s, t_r)
    n_r, n_s = int((y == 1).sum()), int((y == 0).sum())
    k_vme = int(((y == 1) & (call == "S")).sum())
    k_me = int(((y == 0) & (call == "R")).sum())
    n_call_s, n_call_r = int((call == "S").sum()), int((call == "R").sum())
    vme_ci, me_ci = clopper_pearson(k_vme, n_r), clopper_pearson(k_me, n_s)
    return {
        "n_R": n_r, "n_S": n_s,
        "VME": k_vme / n_r if n_r else float("nan"), "VME_lo": vme_ci[0], "VME_hi": vme_ci[1], "VME_k": k_vme,
        "ME": k_me / n_s if n_s else float("nan"), "ME_lo": me_ci[0], "ME_hi": me_ci[1], "ME_k": k_me,
        "coverage": float((call != "abstain").mean()) if p.size else float("nan"),
        "n_called_S": n_call_s, "n_called_R": n_call_r,
        "NPV": float(((call == "S") & (y == 0)).sum() / n_call_s) if n_call_s else float("nan"),
        "PPV": float(((call == "R") & (y == 1)).sum() / n_call_r) if n_call_r else float("nan"),
    }


def fda_acceptable(vme_lo: float, vme_hi: float, me: float) -> bool:
    """FDA AST criteria [8]: ME < 3 %, exact 95 % VME interval lower < 1.5 % and upper < 7.5 %."""
    return bool(me < 0.03 and vme_lo < 0.015 and vme_hi < 0.075)
