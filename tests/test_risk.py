import numpy as np
import pytest

from specamr.calibration import ece, fit_platt
from specamr.risk import (clopper_pearson, evaluate, min_calibration_size, resistant_threshold, select_thresholds,
                          susceptible_threshold)


def test_minimum_calibration_sizes_match_table_ii():
    assert min_calibration_size(0.015, 0.05) == 199
    assert min_calibration_size(0.075, 0.025) == 48
    assert min_calibration_size(0.03, 0.05) == 99


def test_too_few_resistant_isolates_means_no_susceptible_calls():
    p = np.random.default_rng(0).uniform(0.5, 1, 198)
    assert susceptible_threshold(p, 0.015, 0.05) == 0.0
    assert susceptible_threshold(np.r_[p, 0.9], 0.015, 0.05) > 0.0


def test_too_few_susceptible_isolates_means_no_resistant_calls():
    p = np.random.default_rng(0).uniform(0, 0.5, 98)
    assert resistant_threshold(p, 0.03, 0.05) == 1.0
    assert resistant_threshold(np.r_[p, 0.1], 0.03, 0.05) < 1.0


def test_learn_then_test_bound_holds_by_simulation():
    """Over many calibration draws, true VME exceeds alpha in at most ~delta of them."""
    rng = np.random.default_rng(1)
    alpha, delta, n_r, n_sim = 0.05, 0.1, 300, 400
    big = rng.beta(4, 2, 200_000)                      # 'population' scores of resistant isolates
    big.sort()
    fails = 0
    for _ in range(n_sim):
        t = susceptible_threshold(rng.choice(big, n_r), alpha, delta)
        true_vme = np.searchsorted(big, t, side="left") / big.size
        fails += true_vme > alpha
    assert fails / n_sim <= delta + 0.04


def test_thresholds_ordered_and_metrics():
    rng = np.random.default_rng(2)
    y = rng.random(2000) < 0.3
    p = np.clip(np.where(y, rng.beta(5, 2, y.size), rng.beta(2, 5, y.size)), 0, 1)
    th = select_thresholds(p, y.astype(int), alpha=0.05, delta_vme=0.05, beta=0.05, delta_me=0.05)
    assert th["t_S"] <= th["t_R"]
    ev = evaluate(p, y.astype(int), th["t_S"], th["t_R"])
    assert 0 <= ev["coverage"] <= 1
    assert ev["VME_lo"] <= ev["VME"] <= ev["VME_hi"]


def test_clopper_pearson_known_values():
    lo, hi = clopper_pearson(0, 48)
    assert lo == 0.0 and hi == pytest.approx(0.0740, abs=1e-3)
    lo, hi = clopper_pearson(5, 100)
    assert lo == pytest.approx(0.0164, abs=1e-3) and hi == pytest.approx(0.1128, abs=1e-3)


def test_platt_and_ece():
    rng = np.random.default_rng(3)
    u = rng.normal(0, 2, 5000)
    y = (rng.random(5000) < 1 / (1 + np.exp(-(0.5 * u - 1)))).astype(int)
    a, c = fit_platt(u, y)
    assert a == pytest.approx(0.5, abs=0.1) and c == pytest.approx(-1, abs=0.15)
    p = 1 / (1 + np.exp(-(a * u + c)))
    assert ece(p, y) < 0.03
