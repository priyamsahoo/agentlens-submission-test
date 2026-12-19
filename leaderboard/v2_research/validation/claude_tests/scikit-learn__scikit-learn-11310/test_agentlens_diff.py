import time

import numpy as np

from sklearn.base import BaseEstimator
from sklearn.datasets import make_classification
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier


X_CLF, Y_CLF = make_classification(n_samples=60, n_features=5,
                                   random_state=0)


class SleepingEstimator(BaseEstimator):
    """Sleeps in ``fit`` depending on whether it sees the full dataset."""

    def __init__(self, full_size=0, sleep_full=0.0, sleep_partial=0.0,
                 dummy=0):
        self.full_size = full_size
        self.sleep_full = sleep_full
        self.sleep_partial = sleep_partial
        self.dummy = dummy

    def fit(self, X, y=None, **fit_params):
        if len(X) == self.full_size:
            time.sleep(self.sleep_full)
        else:
            time.sleep(self.sleep_partial)
        self.fit_params_seen_ = sorted(fit_params)
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)

    def score(self, X, y=None):
        return 1.0


def _check_refit_time(search):
    assert hasattr(search, "refit_time_")
    assert isinstance(search.refit_time_, float)
    assert np.isfinite(search.refit_time_)
    assert search.refit_time_ >= 0


def test_grid_search_has_refit_time():
    search = GridSearchCV(DecisionTreeClassifier(random_state=0),
                          {"max_depth": [1, 2, 3]}, cv=3)
    search.fit(X_CLF, Y_CLF)
    _check_refit_time(search)


def test_randomized_search_has_refit_time():
    search = RandomizedSearchCV(DecisionTreeClassifier(random_state=0),
                                {"max_depth": [1, 2, 3]}, n_iter=2, cv=3,
                                random_state=0)
    search.fit(X_CLF, Y_CLF)
    _check_refit_time(search)


def test_grid_search_no_refit_has_no_refit_time():
    search = GridSearchCV(DecisionTreeClassifier(random_state=0),
                          {"max_depth": [1, 2]}, cv=3, refit=False)
    search.fit(X_CLF, Y_CLF)
    assert not hasattr(search, "refit_time_")


def test_randomized_search_no_refit_has_no_refit_time():
    search = RandomizedSearchCV(DecisionTreeClassifier(random_state=0),
                                {"max_depth": [1, 2, 3]}, n_iter=2, cv=3,
                                refit=False, random_state=0)
    search.fit(X_CLF, Y_CLF)
    assert not hasattr(search, "refit_time_")


def test_multimetric_refit_string_has_refit_time():
    search = GridSearchCV(DecisionTreeClassifier(random_state=0),
                          {"max_depth": [1, 2]}, cv=3,
                          scoring={"acc": "accuracy", "f1": "f1_macro"},
                          refit="acc")
    search.fit(X_CLF, Y_CLF)
    _check_refit_time(search)


def test_multimetric_no_refit_has_no_refit_time():
    search = GridSearchCV(DecisionTreeClassifier(random_state=0),
                          {"max_depth": [1, 2]}, cv=3,
                          scoring={"acc": "accuracy", "f1": "f1_macro"},
                          refit=False)
    search.fit(X_CLF, Y_CLF)
    assert not hasattr(search, "refit_time_")


def test_refit_time_measures_final_refit_only():
    X = np.zeros((20, 2))
    y = np.arange(20) % 2
    est = SleepingEstimator(full_size=20, sleep_full=0.2)
    search = GridSearchCV(est, {"dummy": [0, 1]}, cv=2)
    search.fit(X, y)
    _check_refit_time(search)
    # Only the refit on the full data sleeps.
    assert search.refit_time_ >= 0.15
    assert np.all(search.cv_results_["mean_fit_time"] < 0.15)


def test_refit_time_excludes_cross_validation_fits():
    X = np.zeros((20, 2))
    y = np.arange(20) % 2
    est = SleepingEstimator(full_size=20, sleep_partial=0.1)
    search = GridSearchCV(est, {"dummy": [0]}, cv=2)
    search.fit(X, y)
    _check_refit_time(search)
    assert np.all(search.cv_results_["mean_fit_time"] >= 0.08)
    assert search.refit_time_ < 0.08


def test_refit_time_unsupervised_fit_without_y():
    X = np.zeros((20, 2))
    est = SleepingEstimator(full_size=20, sleep_full=0.1)
    search = GridSearchCV(est, {"dummy": [0, 1]}, cv=2)
    search.fit(X)
    _check_refit_time(search)
    assert search.refit_time_ >= 0.08


def test_randomized_search_refit_time_measures_refit():
    X = np.zeros((20, 2))
    y = np.arange(20) % 2
    est = SleepingEstimator(full_size=20, sleep_full=0.15)
    search = RandomizedSearchCV(est, {"dummy": [0, 1, 2]}, n_iter=2, cv=2,
                                random_state=0)
    search.fit(X, y)
    _check_refit_time(search)
    assert search.refit_time_ >= 0.1


def test_refit_time_less_than_total_search_time():
    X = np.zeros((20, 2))
    y = np.arange(20) % 2
    est = SleepingEstimator(full_size=20, sleep_full=0.05,
                            sleep_partial=0.05)
    search = GridSearchCV(est, {"dummy": [0, 1]}, cv=2)
    start = time.time()
    search.fit(X, y)
    total = time.time() - start
    _check_refit_time(search)
    assert search.refit_time_ <= total
    assert search.refit_time_ >= 0.04


def test_refit_time_present_alongside_cv_timings():
    search = GridSearchCV(DecisionTreeClassifier(random_state=0),
                          {"max_depth": [1, 2]}, cv=3)
    search.fit(X_CLF, Y_CLF)
    _check_refit_time(search)
    for key in ("mean_fit_time", "std_fit_time",
                "mean_score_time", "std_score_time"):
        assert key in search.cv_results_
