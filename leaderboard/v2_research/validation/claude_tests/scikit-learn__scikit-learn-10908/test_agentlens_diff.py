import pytest

from sklearn.exceptions import NotFittedError
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


CORPUS = [
    'This is the first document.',
    'This is the second second document.',
    'And the third one.',
    'Is this the first document?',
]

VOCAB = ['and', 'document', 'first', 'is', 'one', 'second', 'the',
         'third', 'this']


def test_get_feature_names_with_list_vocabulary_without_fit():
    cv = CountVectorizer(vocabulary=VOCAB)
    assert list(cv.get_feature_names()) == VOCAB


def test_get_feature_names_with_dict_vocabulary_ordered_by_index():
    vocab = {'zebra': 0, 'apple': 2, 'mango': 1}
    cv = CountVectorizer(vocabulary=vocab)
    assert list(cv.get_feature_names()) == ['zebra', 'mango', 'apple']


def test_get_feature_names_with_set_vocabulary_without_fit():
    vocab = {'beer', 'pizza', 'burger', 'coke'}
    cv = CountVectorizer(vocabulary=vocab)
    assert list(cv.get_feature_names()) == sorted(vocab)


def test_get_feature_names_with_tuple_vocabulary_without_fit():
    vocab = ('water', 'beer', 'coke')
    cv = CountVectorizer(vocabulary=vocab)
    assert list(cv.get_feature_names()) == list(vocab)


def test_get_feature_names_matches_vocabulary_mapping():
    cv = CountVectorizer(vocabulary=VOCAB)
    names = cv.get_feature_names()
    assert hasattr(cv, 'vocabulary_')
    for idx, name in enumerate(names):
        assert cv.vocabulary_[name] == idx


def test_get_feature_names_same_as_after_fit_and_transform():
    names_unfitted = CountVectorizer(vocabulary=VOCAB).get_feature_names()
    names_fitted = CountVectorizer(vocabulary=VOCAB).fit(CORPUS) \
        .get_feature_names()
    cv = CountVectorizer(vocabulary=VOCAB)
    cv.transform(CORPUS)
    names_transformed = cv.get_feature_names()
    assert list(names_unfitted) == list(names_fitted)
    assert list(names_unfitted) == list(names_transformed)


def test_transform_after_get_feature_names_is_consistent():
    cv = CountVectorizer(vocabulary=VOCAB)
    names = cv.get_feature_names()
    X = cv.transform(CORPUS).toarray()
    assert X.shape == (len(CORPUS), len(VOCAB))
    # second document has "second" twice
    assert X[1, names.index('second')] == 2
    assert X[2, names.index('third')] == 1
    assert X[2, names.index('document')] == 0
    expected = CountVectorizer(vocabulary=VOCAB).transform(CORPUS).toarray()
    assert (X == expected).all()


def test_get_feature_names_is_repeatable():
    cv = CountVectorizer(vocabulary=VOCAB)
    first = list(cv.get_feature_names())
    second = list(cv.get_feature_names())
    assert first == second == VOCAB


def test_unfitted_without_vocabulary_still_raises_not_fitted():
    cv = CountVectorizer()
    with pytest.raises(NotFittedError):
        cv.get_feature_names()
    with pytest.raises(NotFittedError):
        cv.transform(CORPUS)


def test_tfidf_vectorizer_get_feature_names_with_vocabulary():
    tv = TfidfVectorizer(vocabulary=VOCAB)
    assert list(tv.get_feature_names()) == VOCAB


def test_ngram_vocabulary_get_feature_names_without_fit():
    vocab = ['first document', 'the first', 'document']
    cv = CountVectorizer(vocabulary=vocab, ngram_range=(1, 2))
    assert list(cv.get_feature_names()) == vocab
    X = cv.transform(CORPUS).toarray()
    assert X[0, 0] == 1
    assert X[0, 1] == 1


def test_invalid_vocabulary_get_feature_names_raises_value_error():
    with pytest.raises(ValueError):
        CountVectorizer(vocabulary=[]).get_feature_names()
    with pytest.raises(ValueError):
        CountVectorizer(vocabulary=['a', 'a']).get_feature_names()
