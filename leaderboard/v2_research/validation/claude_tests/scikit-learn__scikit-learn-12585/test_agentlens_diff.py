import numpy as np

from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class MyEstimator(BaseEstimator):

    def __init__(self, l1=0, empty=None):
        self.l1 = l1
        self.empty = empty


class ClassWrapper(BaseEstimator, RegressorMixin):
    """Estimator that stores another estimator's class as a parameter."""

    def __init__(self, estimator_cls=LinearRegression, kwargs=None):
        self.estimator_cls = estimator_cls
        self.kwargs = kwargs

    def fit(self, X, y):
        self.estimator_ = self.estimator_cls(**(self.kwargs or {}))
        self.estimator_.fit(X, y)
        return self

    def predict(self, X):
        return self.estimator_.predict(X)


class PlainClass(object):
    pass


def test_clone_issue_example():
    est = StandardScaler(with_mean=StandardScaler)
    cloned = clone(est)
    assert cloned is not est
    assert cloned.with_mean is StandardScaler


def test_clone_estimator_type_param_identity():
    clf = MyEstimator(empty=MyEstimator)
    clf2 = clone(clf)
    assert clf2 is not clf
    assert clf2.empty is MyEstimator
    assert clf.empty is clf2.empty


def test_clone_estimator_type_get_params():
    clf = MyEstimator(l1=3, empty=LinearRegression)
    params = clone(clf).get_params(deep=False)
    assert params['empty'] is LinearRegression
    assert params['l1'] == 3


def test_clone_list_of_estimator_types():
    clf = MyEstimator(empty=[StandardScaler, LinearRegression])
    clf2 = clone(clf)
    assert isinstance(clf2.empty, list)
    assert len(clf2.empty) == 2
    assert clf2.empty[0] is StandardScaler
    assert clf2.empty[1] is LinearRegression


def test_clone_tuple_of_estimator_types():
    clf = MyEstimator(empty=(StandardScaler, MyEstimator))
    clf2 = clone(clf)
    assert isinstance(clf2.empty, tuple)
    assert clf2.empty[0] is StandardScaler
    assert clf2.empty[1] is MyEstimator


def test_clone_nested_estimator_with_type_param():
    inner = MyEstimator(empty=StandardScaler)
    outer = MyEstimator(empty=inner)
    outer2 = clone(outer)
    assert outer2.empty is not inner
    assert isinstance(outer2.empty, MyEstimator)
    assert outer2.empty.empty is StandardScaler


def test_clone_non_estimator_type_param():
    clf = MyEstimator(empty=PlainClass)
    clf2 = clone(clf)
    assert clf2.empty is PlainClass


def test_clone_estimator_type_unsafe_returns_same_class():
    assert clone(StandardScaler, safe=False) is StandardScaler
    assert clone(MyEstimator, safe=False) is MyEstimator


def test_clone_wrapper_then_fit():
    rng = np.random.RandomState(0)
    X = rng.rand(20, 2)
    y = X.dot([1.0, 2.0]) + 0.5
    wrapper = ClassWrapper(estimator_cls=LinearRegression)
    cloned = clone(wrapper)
    assert cloned.estimator_cls is LinearRegression
    cloned.fit(X, y)
    np.testing.assert_allclose(cloned.predict(X), y, rtol=1e-6)
    assert not hasattr(wrapper, 'estimator_')


def test_clone_pipeline_with_type_params():
    pipe = Pipeline([('scale', StandardScaler()),
                     ('reg', ClassWrapper(estimator_cls=LinearRegression))])
    pipe2 = clone(pipe)
    assert pipe2.steps[1][1] is not pipe.steps[1][1]
    assert pipe2.steps[1][1].estimator_cls is LinearRegression


def test_cross_val_score_with_type_param():
    rng = np.random.RandomState(0)
    X = rng.rand(30, 2)
    y = X.dot([1.0, -1.0]) + 2.0
    scores = cross_val_score(ClassWrapper(estimator_cls=LinearRegression),
                             X, y, cv=3)
    assert len(scores) == 3
    np.testing.assert_allclose(scores, 1.0, rtol=1e-6)
