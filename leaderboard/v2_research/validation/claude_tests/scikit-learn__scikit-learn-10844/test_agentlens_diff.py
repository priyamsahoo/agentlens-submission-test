import math
import warnings
from collections import Counter

import numpy as np
from numpy.testing import assert_allclose

from sklearn.metrics.cluster import fowlkes_mallows_score


def _overflow_labels():
    x = np.array([1] * (52632 + 2529) + [2] * (14660 + 793) +
                 [3] * (3271 + 204) + [4] * (814 + 39) + [5] * (316 + 20))
    y = np.array([0] * 52632 + [1] * 2529 + [0] * 14660 + [1] * 793 +
                 [0] * 3271 + [1] * 204 + [0] * 814 + [1] * 39 +
                 [0] * 316 + [1] * 20)
    return x, y


def _exact_fmi(labels_true, labels_pred):
    # Reference computation with arbitrary-precision Python integers.
    labels_true = list(np.asarray(labels_true).tolist())
    labels_pred = list(np.asarray(labels_pred).tolist())
    n = len(labels_true)
    pairs = Counter(zip(labels_true, labels_pred))
    true_sizes = Counter(labels_true)
    pred_sizes = Counter(labels_pred)
    tk = sum(v * v for v in pairs.values()) - n
    pk = sum(v * v for v in pred_sizes.values()) - n
    qk = sum(v * v for v in true_sizes.values()) - n
    if tk == 0:
        return 0.0
    return tk / math.sqrt(pk * qk)


def test_overflow_case_is_finite():
    x, y = _overflow_labels()
    score = fowlkes_mallows_score(x, y)
    assert np.isfinite(score)


def test_overflow_case_emits_no_runtime_warning():
    x, y = _overflow_labels()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        score = fowlkes_mallows_score(x, y)
    assert np.isfinite(score)


def test_overflow_case_matches_exact_computation():
    x, y = _overflow_labels()
    assert_allclose(fowlkes_mallows_score(x, y), _exact_fmi(x, y), rtol=1e-10)


def test_overflow_case_in_unit_interval():
    x, y = _overflow_labels()
    score = fowlkes_mallows_score(x, y)
    assert 0.0 <= score <= 1.0


def test_large_identical_labelings_score_one():
    labels = np.array([0] * 100000 + [1] * 100000)
    assert_allclose(fowlkes_mallows_score(labels, labels), 1.0)


def test_large_permuted_labelings_score_one():
    labels_true = np.array([0] * 120000 + [1] * 80000 + [2] * 50000)
    labels_pred = np.array([7] * 120000 + [3] * 80000 + [5] * 50000)
    assert_allclose(fowlkes_mallows_score(labels_true, labels_pred), 1.0)


def test_large_single_cluster_both_score_one():
    labels = np.zeros(150000, dtype=int)
    assert_allclose(fowlkes_mallows_score(labels, labels), 1.0)


def test_large_single_cluster_vs_singletons_score_zero():
    n = 100000
    labels_true = np.zeros(n, dtype=int)
    labels_pred = np.arange(n)
    assert_allclose(fowlkes_mallows_score(labels_true, labels_pred), 0.0)


def test_small_known_value_unchanged():
    score = fowlkes_mallows_score([0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 2, 2])
    assert_allclose(score, 4. / np.sqrt(12. * 6.))
    assert_allclose(fowlkes_mallows_score([0, 0, 1, 1], [1, 1, 0, 0]), 1.0)
    assert_allclose(fowlkes_mallows_score([0, 0, 0, 0], [0, 1, 2, 3]), 0.0)


def test_large_score_is_symmetric():
    x, y = _overflow_labels()
    assert_allclose(fowlkes_mallows_score(x, y), fowlkes_mallows_score(y, x),
                    rtol=1e-12)


def test_large_score_returns_float_scalar():
    x, y = _overflow_labels()
    score = fowlkes_mallows_score(x, y)
    assert isinstance(score, (float, np.floating))
    assert not np.isnan(score)


def test_large_random_labelings_match_exact_computation():
    rng = np.random.RandomState(42)
    n = 300000
    labels_true = rng.randint(0, 5, size=n)
    labels_pred = rng.randint(0, 7, size=n)
    score = fowlkes_mallows_score(labels_true, labels_pred)
    assert np.isfinite(score)
    assert_allclose(score, _exact_fmi(labels_true, labels_pred), rtol=1e-10)
