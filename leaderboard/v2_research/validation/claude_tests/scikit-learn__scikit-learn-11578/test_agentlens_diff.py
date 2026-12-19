import numpy as np
import pytest

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import get_scorer, log_loss, make_scorer
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.testing import assert_almost_equal


def _data(n_classes=3, n_samples=150, random_state=0):
    X, y = make_classification(n_samples=n_samples, n_features=8,
                               n_informative=6, n_redundant=0,
                               n_classes=n_classes,
                               random_state=random_state)
    return X, y


def _folds(X, y, n_splits=5):
    return list(StratifiedKFold(n_splits=n_splits).split(X, y))


def _params(**kwargs):
    params = dict(solver='lbfgs', multi_class='multinomial', tol=1e-8,
                  max_iter=1000)
    params.update(kwargs)
    return params


def _cv_scores(X, y, folds, scoring, C=1.0, **kwargs):
    clf = LogisticRegressionCV(Cs=[C], cv=folds, scoring=scoring,
                               **_params(**kwargs))
    clf.fit(X, y)
    return clf


def _multinomial_scores(clf):
    # with multi_class='multinomial', every class maps to the same scores
    return list(clf.scores_.values())[0]


def _reference_score(X, y, train, test, scoring, C=1.0, **kwargs):
    lr = LogisticRegression(C=C, **_params(**kwargs))
    lr.fit(X[train], y[train])
    return get_scorer(scoring)(lr, X[test], y[test]) if isinstance(
        scoring, str) else scoring(lr, X[test], y[test])


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def test_neg_log_loss_matches_multinomial_estimator():
    X, y = _data()
    train, test = _folds(X, y)[0]
    clf = _cv_scores(X, y, [(train, test)], 'neg_log_loss')
    expected = _reference_score(X, y, train, test, 'neg_log_loss')
    assert_almost_equal(_multinomial_scores(clf)[0, 0], expected, decimal=5)


def test_neg_log_loss_is_not_ovr_normalised():
    X, y = _data()
    train, test = _folds(X, y)[0]
    clf = _cv_scores(X, y, [(train, test)], 'neg_log_loss')
    score = _multinomial_scores(clf)[0, 0]

    lr = LogisticRegression(C=1.0, **_params())
    lr.fit(X[train], y[train])
    decision = lr.decision_function(X[test])
    ovr = 1. / (1. + np.exp(-decision))
    ovr /= ovr.sum(axis=1)[:, np.newaxis]
    ovr_score = -log_loss(y[test], ovr)
    softmax_score = -log_loss(y[test], _softmax(decision))

    assert abs(softmax_score - ovr_score) > 1e-4
    assert_almost_equal(score, softmax_score, decimal=5)
    assert abs(score - ovr_score) > 1e-4


def test_probability_scorer_receives_softmax_probabilities():
    X, y = _data()
    train, test = _folds(X, y)[0]

    def proba_gap(estimator, X_, y_):
        proba = estimator.predict_proba(X_)
        expected = _softmax(estimator.decision_function(X_))
        return -np.abs(proba - expected).max()

    clf = _cv_scores(X, y, [(train, test)], proba_gap)
    assert _multinomial_scores(clf)[0, 0] > -1e-8


def test_neg_log_loss_matches_on_every_fold():
    X, y = _data()
    folds = _folds(X, y, n_splits=3)
    clf = _cv_scores(X, y, folds, 'neg_log_loss')
    scores = _multinomial_scores(clf)
    assert scores.shape == (3, 1)
    for i, (train, test) in enumerate(folds):
        expected = _reference_score(X, y, train, test, 'neg_log_loss')
        assert_almost_equal(scores[i, 0], expected, decimal=5)


def test_neg_log_loss_with_string_labels():
    X, y = _data()
    y_str = np.array(['a', 'b', 'c'])[y]
    train, test = _folds(X, y_str)[0]
    clf = _cv_scores(X, y_str, [(train, test)], 'neg_log_loss')
    expected = _reference_score(X, y_str, train, test, 'neg_log_loss')
    assert_almost_equal(_multinomial_scores(clf)[0, 0], expected, decimal=5)


def test_neg_log_loss_with_four_classes():
    X, y = _data(n_classes=4, n_samples=200, random_state=1)
    train, test = _folds(X, y)[0]
    clf = _cv_scores(X, y, [(train, test)], 'neg_log_loss')
    expected = _reference_score(X, y, train, test, 'neg_log_loss')
    assert_almost_equal(_multinomial_scores(clf)[0, 0], expected, decimal=5)


def test_neg_log_loss_without_intercept():
    X, y = _data()
    train, test = _folds(X, y)[0]
    clf = _cv_scores(X, y, [(train, test)], 'neg_log_loss',
                     fit_intercept=False)
    expected = _reference_score(X, y, train, test, 'neg_log_loss',
                                fit_intercept=False)
    assert_almost_equal(_multinomial_scores(clf)[0, 0], expected, decimal=5)


def test_neg_log_loss_with_newton_cg_solver():
    X, y = _data()
    train, test = _folds(X, y)[0]
    clf = _cv_scores(X, y, [(train, test)], 'neg_log_loss',
                     solver='newton-cg')
    expected = _reference_score(X, y, train, test, 'neg_log_loss',
                                solver='newton-cg')
    assert_almost_equal(_multinomial_scores(clf)[0, 0], expected, decimal=5)


def test_make_scorer_log_loss_with_probabilities():
    X, y = _data()
    train, test = _folds(X, y)[0]
    scorer = make_scorer(log_loss, greater_is_better=False, needs_proba=True)
    clf = _cv_scores(X, y, [(train, test)], scorer)
    expected = _reference_score(X, y, train, test, scorer)
    assert_almost_equal(_multinomial_scores(clf)[0, 0], expected, decimal=5)


def test_accuracy_matches_multinomial_estimator():
    X, y = _data()
    train, test = _folds(X, y)[0]
    clf = _cv_scores(X, y, [(train, test)], 'accuracy')
    expected = _reference_score(X, y, train, test, 'accuracy')
    assert_almost_equal(_multinomial_scores(clf)[0, 0], expected, decimal=5)


def test_ovr_neg_log_loss_uses_binary_estimators():
    X, y = _data()
    train, test = _folds(X, y)[0]
    clf = _cv_scores(X, y, [(train, test)], 'neg_log_loss',
                     multi_class='ovr')
    scorer = get_scorer('neg_log_loss')
    for cls in np.unique(y):
        y_bin = (y == cls).astype(int)
        lr = LogisticRegression(C=1.0, **_params(multi_class='ovr'))
        lr.fit(X[train], y_bin[train])
        expected = scorer(lr, X[test], y_bin[test])
        assert_almost_equal(clf.scores_[cls][0, 0], expected, decimal=5)
