import warnings

import numpy as np
import pytest

from sklearn.base import clone
from sklearn.decomposition import (DictionaryLearning,
                                   MiniBatchDictionaryLearning, SparseCoder,
                                   dict_learning)
from sklearn.exceptions import ConvergenceWarning


def _ricker_function(resolution, center, width):
    x = np.linspace(0, resolution - 1, resolution)
    x = ((2 / (np.sqrt(3 * width) * np.pi ** .25))
         * (1 - (x - center) ** 2 / width ** 2)
         * np.exp(-(x - center) ** 2 / (2 * width ** 2)))
    return x


def _ricker_matrix(width, resolution, n_components):
    centers = np.linspace(0, resolution - 1, n_components)
    D = np.empty((n_components, resolution))
    for i, center in enumerate(centers):
        D[i] = _ricker_function(resolution, center, width)
    D /= np.sqrt(np.sum(D ** 2, axis=1))[:, np.newaxis]
    return D


def _wavelet_problem():
    resolution = 1024
    subsampling = 3
    n_components = resolution // subsampling
    D_multi = np.r_[tuple(_ricker_matrix(width=w, resolution=resolution,
                                         n_components=n_components // 5)
                          for w in (10, 50, 100, 500, 1000))]
    X = np.linspace(0, resolution - 1, resolution)
    first_quarter = X < resolution / 4
    X[first_quarter] = 3.
    X[np.logical_not(first_quarter)] = -1.
    X = X.reshape(1, -1)
    return D_multi, X


def _lasso_objective(X, code, D, alpha=1.0):
    residual = X - np.dot(code, D)
    return 0.5 * np.sum(residual ** 2) + alpha * np.sum(np.abs(code))


def _convergence_warnings(func):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = func()
    conv = [w for w in record if issubclass(w.category, ConvergenceWarning)]
    return result, conv


def test_sparse_coder_default_transform_max_iter():
    D, _ = _wavelet_problem()
    coder = SparseCoder(D, transform_algorithm='lasso_cd')
    assert coder.transform_max_iter == 1000


def test_sparse_coder_stores_transform_max_iter():
    D, _ = _wavelet_problem()
    coder = SparseCoder(D, transform_algorithm='lasso_cd',
                        transform_max_iter=7)
    assert coder.transform_max_iter == 7


def test_sparse_coder_low_max_iter_does_not_converge():
    D, X = _wavelet_problem()
    coder = SparseCoder(D, transform_algorithm='lasso_cd',
                        transform_max_iter=1)
    with pytest.warns(ConvergenceWarning):
        coder.fit_transform(X)


def test_sparse_coder_high_max_iter_converges_without_warning():
    D, X = _wavelet_problem()
    coder = SparseCoder(D, transform_algorithm='lasso_cd',
                        transform_max_iter=2000)
    code, conv = _convergence_warnings(lambda: coder.transform(X))
    assert conv == []
    assert code.shape == (X.shape[0], D.shape[0])


def test_transform_max_iter_changes_the_code():
    D, X = _wavelet_problem()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        code_short = SparseCoder(D, transform_algorithm='lasso_cd',
                                 transform_max_iter=1).transform(X)
        code_long = SparseCoder(D, transform_algorithm='lasso_cd',
                                transform_max_iter=2000).transform(X)
    assert code_short.shape == code_long.shape == (1, D.shape[0])
    assert not np.allclose(code_short, code_long)


def test_more_iterations_give_better_lasso_objective():
    D, X = _wavelet_problem()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        code_short = SparseCoder(D, transform_algorithm='lasso_cd',
                                 transform_max_iter=1).transform(X)
        code_long = SparseCoder(D, transform_algorithm='lasso_cd',
                                transform_max_iter=2000).transform(X)
    obj_short = _lasso_objective(X, code_short, D)
    obj_long = _lasso_objective(X, code_long, D)
    assert obj_long < obj_short


def test_transform_max_iter_with_split_sign():
    D, X = _wavelet_problem()
    coder = SparseCoder(D, transform_algorithm='lasso_cd',
                        transform_max_iter=2000, split_sign=True)
    code, conv = _convergence_warnings(lambda: coder.transform(X))
    assert conv == []
    assert code.shape == (X.shape[0], 2 * D.shape[0])
    assert np.all(code >= 0)


def test_dictionary_learning_accepts_transform_max_iter():
    dl = DictionaryLearning(n_components=3, transform_algorithm='lasso_cd',
                            transform_max_iter=11)
    assert dl.get_params()['transform_max_iter'] == 11
    assert clone(dl).get_params()['transform_max_iter'] == 11
    assert DictionaryLearning().get_params()['transform_max_iter'] == 1000

    rng = np.random.RandomState(0)
    X = rng.randn(10, 6)
    dl = DictionaryLearning(n_components=3, transform_algorithm='lasso_cd',
                            transform_max_iter=50, max_iter=5,
                            random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        code = dl.fit_transform(X)
    assert code.shape == (10, 3)


def test_dictionary_learning_transform_honours_transform_max_iter():
    D, X = _wavelet_problem()
    dl = DictionaryLearning(n_components=D.shape[0],
                            transform_algorithm='lasso_cd',
                            transform_max_iter=1)
    dl.components_ = D
    with pytest.warns(ConvergenceWarning):
        dl.transform(X)

    dl.set_params(transform_max_iter=2000)
    code, conv = _convergence_warnings(lambda: dl.transform(X))
    assert conv == []
    assert code.shape == (1, D.shape[0])


def test_minibatch_dictionary_learning_accepts_transform_max_iter():
    mbdl = MiniBatchDictionaryLearning(n_components=3,
                                       transform_algorithm='lasso_cd',
                                       transform_max_iter=13)
    assert mbdl.get_params()['transform_max_iter'] == 13
    assert clone(mbdl).get_params()['transform_max_iter'] == 13
    assert (MiniBatchDictionaryLearning().get_params()['transform_max_iter']
            == 1000)

    rng = np.random.RandomState(0)
    X = rng.randn(12, 6)
    mbdl = MiniBatchDictionaryLearning(n_components=3, n_iter=5,
                                       transform_algorithm='lasso_cd',
                                       transform_max_iter=50,
                                       random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        code = mbdl.fit(X).transform(X)
    assert code.shape == (12, 3)


def test_dict_learning_function_accepts_method_max_iter():
    rng = np.random.RandomState(0)
    X = rng.randn(10, 6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        code, dictionary, errors = dict_learning(
            X, n_components=3, alpha=1, max_iter=3, method='cd',
            method_max_iter=5, random_state=0)
    assert code.shape == (10, 3)
    assert dictionary.shape == (3, 6)
