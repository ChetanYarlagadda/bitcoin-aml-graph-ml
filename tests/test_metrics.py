import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score

from amlgraph.metrics import (
    average_precision, bootstrap_ap, bootstrap_f1, holm, paired_p, per_timestep, prf, summary, timestep_draws,
)


def test_average_precision_matches_scikit_learn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.random(500) < 0.1
    score = np.round(rng.random(500) + 0.3 * y, 2)  # rounding creates ties
    assert average_precision(y, score) == pytest.approx(average_precision_score(y, score), abs=1e-12)


def test_summary_counts_and_illicit_f1():
    y = np.array([1, 1, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.6, 0.2, 0.7, 0.1, 0.0, 0.3])
    out = summary(y, s)
    assert (out["tp"], out["fp"], out["fn"]) == (2, 1, 1)
    assert out["f1"] == pytest.approx(f1_score(y, s >= 0.5))
    assert prf(0, 0, 3) == (0.0, 0.0, 0.0)


def test_per_timestep_pools_to_the_overall_counts():
    rng = np.random.default_rng(1)
    y, s, ts = (rng.random(300) < 0.2).astype(int), rng.random(300), rng.integers(35, 40, 300)
    pt = per_timestep(y, s, ts)
    total = summary(y, s)
    assert pt[["tp", "fp", "fn"]].sum().tolist() == [total["tp"], total["fp"], total["fn"]]


def test_bootstrap_f1_with_identity_draw_is_the_pooled_f1_and_averages_seeds():
    counts = np.array([[[5, 1, 2], [3, 3, 0]], [[4, 0, 3], [2, 1, 1]]], dtype=float)  # 2 seeds x 2 steps x (tp, fp, fn)
    draws = np.array([[0, 1]])
    f1_seed0 = prf(8, 4, 2)[2]
    f1_seed1 = prf(6, 1, 4)[2]
    assert bootstrap_f1(counts, draws)[0] == pytest.approx((f1_seed0 + f1_seed1) / 2)
    assert timestep_draws(15, 7).shape == (7, 15)


def test_holm_and_paired_p():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert paired_p(np.full(1000, 0.1)) == pytest.approx(0.001)  # floored at 1 / n
    assert paired_p(np.r_[np.full(500, -1.0), np.full(500, 1.0)]) == pytest.approx(1.0)


def test_vectorised_bootstrap_ap_equals_ap_of_the_concatenated_resample():
    rng = np.random.default_rng(2)
    ts = rng.integers(35, 42, 400)
    y = (rng.random(400) < 0.15).astype(int)
    scores = [np.round(rng.random(400) + 0.4 * y, 2), rng.random(400)]
    draws = timestep_draws(7, 25, seed=3)
    fast = bootstrap_ap(y, scores, ts, draws, chunk=10)
    steps = np.unique(ts)
    for b, d in enumerate(draws):
        idx = np.concatenate([np.flatnonzero(ts == steps[k]) for k in d])
        naive = np.mean([average_precision(y[idx] == 1, s[idx]) for s in scores])
        assert fast[b] == pytest.approx(naive, abs=1e-12)
