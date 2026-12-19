import numpy as np
import pytest

from sklearn.base import clone
from sklearn.linear_model import RidgeClassifierCV


def _binary_data():
    x = np.array([[-1.0, -1.0], [-1.0, 0], [-.8, -1.0],
                  [1.0, 1.0], [1.0, 0.0]])
    y = np.array([1, 1, 1, -1, -1])
    return x, y


def _random_classification(n_samples=40, n_features=5, n_classes=2, seed=0):
    rng = np.random.RandomState(seed)
    x = rng.randn(n_samples, n_features)
    y = rng.randint(0, n_classes, size=n_samples)
    # make sure every class is present
    y[:n_classes] = np.arange(n_classes)
    return x, y


def test_store_cv_values_is_a_constructor_parameter():
    default = RidgeClassifierCV()
    assert default.get_params()["store_cv_values"] is False

    r = RidgeClassifierCV(store_cv_values=True)
    assert r.get_params()["store_cv_values"] is True


def test_store_cv_values_survives_clone_and_set_params():
    r = RidgeClassifierCV(alphas=[0.1, 1.0], store_cv_values=True)
    cloned = clone(r)
    assert cloned.get_params()["store_cv_values"] is True

    r2 = RidgeClassifierCV(alphas=[0.1, 1.0])
    r2.set_params(store_cv_values=True)
    assert r2.get_params()["store_cv_values"] is True
    x, y = _binary_data()
    r2.fit(x, y)
    assert r2.cv_values_.shape == (x.shape[0], 1, 2)


def test_binary_cv_values_shape():
    x, y = _binary_data()
    alphas = [1e-1, 1e0, 1e1]
    r = RidgeClassifierCV(alphas=alphas, store_cv_values=True).fit(x, y)
    assert r.cv_values_.shape == (x.shape[0], 1, len(alphas))


def test_multiclass_cv_values_shape():
    x, y = _random_classification(n_samples=30, n_classes=3, seed=1)
    alphas = [0.01, 0.1, 1.0, 10.0]
    r = RidgeClassifierCV(alphas=alphas, store_cv_values=True).fit(x, y)
    assert r.cv_values_.shape == (x.shape[0], 3, len(alphas))


def test_multilabel_cv_values_shape():
    x, _ = _binary_data()
    y = np.array([[1, 1, 1, -1, -1],
                  [1, -1, 1, -1, 1],
                  [-1, -1, 1, -1, -1]]).transpose()
    alphas = [1e-1, 1e0, 1e1]
    r = RidgeClassifierCV(alphas=alphas, store_cv_values=True).fit(x, y)
    assert r.cv_values_.shape == (x.shape[0], y.shape[1], len(alphas))


def test_issue_example_with_normalize_and_many_alphas():
    rng = np.random.RandomState(0)
    n = 100
    x = rng.randn(n, 30)
    y = np.where(rng.normal(size=n) > 0, 1, -1)
    alphas = np.arange(0.1, 10, 0.5)
    r = RidgeClassifierCV(alphas=alphas, normalize=True,
                          store_cv_values=True).fit(x, y)
    assert r.cv_values_.shape == (n, 1, len(alphas))
    assert r.predict(x).shape == (n,)


def test_no_cv_values_attribute_when_flag_is_false():
    x, y = _binary_data()
    r = RidgeClassifierCV(alphas=[0.1, 1.0, 10.0]).fit(x, y)
    assert not hasattr(r, "cv_values_")

    r = RidgeClassifierCV(alphas=[0.1, 1.0, 10.0],
                          store_cv_values=False).fit(x, y)
    assert not hasattr(r, "cv_values_")


def test_store_cv_values_incompatible_with_explicit_cv():
    x, y = _random_classification(n_samples=30, seed=2)
    r = RidgeClassifierCV(alphas=[0.1, 1.0], cv=3, store_cv_values=True)
    with pytest.raises(ValueError):
        r.fit(x, y)


def test_store_cv_values_does_not_change_fitted_model():
    x, y = _random_classification(n_samples=40, n_classes=3, seed=3)
    alphas = [0.01, 0.1, 1.0, 10.0]
    plain = RidgeClassifierCV(alphas=alphas).fit(x, y)
    stored = RidgeClassifierCV(alphas=alphas, store_cv_values=True).fit(x, y)
    assert plain.alpha_ == stored.alpha_
    np.testing.assert_allclose(plain.coef_, stored.coef_)
    np.testing.assert_allclose(plain.intercept_, stored.intercept_)
    np.testing.assert_array_equal(plain.predict(x), stored.predict(x))


def test_cv_values_are_finite_nonnegative_errors():
    x, y = _random_classification(n_samples=40, seed=4)
    r = RidgeClassifierCV(alphas=[0.01, 0.1, 1.0, 10.0],
                          store_cv_values=True).fit(x, y)
    assert np.all(np.isfinite(r.cv_values_))
    assert np.all(r.cv_values_ >= 0)


def test_selected_alpha_minimises_mean_stored_cv_error():
    x, y = _random_classification(n_samples=50, n_features=8, seed=5)
    alphas = [0.001, 0.1, 10.0, 1000.0]
    r = RidgeClassifierCV(alphas=alphas, store_cv_values=True).fit(x, y)
    mean_err = r.cv_values_.reshape(-1, len(alphas)).mean(axis=0)
    assert r.alpha_ == pytest.approx(alphas[int(np.argmin(mean_err))])


def test_store_cv_values_with_class_weight():
    x, y = _random_classification(n_samples=30, seed=6)
    alphas = [0.1, 1.0, 10.0]
    r = RidgeClassifierCV(alphas=alphas, class_weight="balanced",
                          store_cv_values=True).fit(x, y)
    assert r.cv_values_.shape == (x.shape[0], 1, len(alphas))
    assert np.all(np.isfinite(r.cv_values_))
