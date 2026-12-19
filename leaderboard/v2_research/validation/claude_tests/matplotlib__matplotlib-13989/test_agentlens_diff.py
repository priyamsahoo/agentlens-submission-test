import numpy as np
import matplotlib.pyplot as plt


def _data(n=50, seed=0, low=0.0, high=1.0):
    rng = np.random.RandomState(seed)
    return rng.uniform(low, high, n)


def test_auto_bins_respect_range_with_density():
    _, bins, _ = plt.hist(_data(10), "auto", range=(0, 1), density=True)
    assert bins[0] == 0
    assert bins[-1] == 1
    plt.close("all")


def test_integer_bins_respect_range_with_density():
    _, bins, _ = plt.hist(_data(), bins=10, range=(0, 1), density=True)
    assert len(bins) == 11
    np.testing.assert_allclose(bins, np.linspace(0, 1, 11))
    plt.close("all")


def test_range_wider_than_data_with_density():
    data = _data(low=0.4, high=0.6)
    for bins_spec in ["auto", "sturges", 7]:
        _, bins, _ = plt.hist(data, bins_spec, range=(0, 1), density=True)
        assert bins[0] == 0
        assert bins[-1] == 1
    plt.close("all")


def test_negative_offset_range_with_density():
    _, bins, _ = plt.hist(_data(), bins=6, range=(-2.5, 3.5), density=True)
    assert bins[0] == -2.5
    assert bins[-1] == 3.5
    np.testing.assert_allclose(np.diff(bins), 1.0)
    plt.close("all")


def test_density_values_match_numpy_with_range():
    data = _data(low=0.2, high=0.7)
    n, bins, _ = plt.hist(data, bins=10, range=(0, 1), density=True)
    exp_n, exp_bins = np.histogram(data, bins=10, range=(0, 1), density=True)
    np.testing.assert_allclose(bins, exp_bins)
    np.testing.assert_allclose(n, exp_n)
    plt.close("all")


def test_density_with_range_excluding_data_integrates_to_one():
    data = _data(200, low=-1.0, high=2.0)
    n, bins, _ = plt.hist(data, bins=8, range=(0, 1), density=True)
    assert bins[0] == 0
    assert bins[-1] == 1
    assert np.isclose(np.sum(n * np.diff(bins)), 1.0)
    plt.close("all")


def test_bins_identical_for_density_true_and_false():
    data = _data(30, seed=3, low=0.1, high=0.9)
    _, bins_false, _ = plt.hist(data, "auto", range=(0, 1), density=False)
    plt.close("all")
    _, bins_true, _ = plt.hist(data, "auto", range=(0, 1), density=True)
    np.testing.assert_array_equal(bins_true, bins_false)
    plt.close("all")


def test_axes_method_respects_range_with_density():
    fig, ax = plt.subplots()
    _, bins, _ = ax.hist(_data(25, seed=5, low=0.3, high=0.5), 5,
                         range=(0, 2), density=True)
    assert bins[0] == 0
    assert bins[-1] == 2
    plt.close(fig)


def test_weighted_density_respects_range():
    data = _data(40, seed=7, low=0.25, high=0.75)
    weights = np.random.RandomState(8).uniform(0.5, 2.0, data.size)
    n, bins, _ = plt.hist(data, bins=5, range=(0, 1), density=True,
                          weights=weights)
    exp_n, exp_bins = np.histogram(data, bins=5, range=(0, 1),
                                   weights=weights, density=True)
    np.testing.assert_allclose(bins, exp_bins)
    np.testing.assert_allclose(n, exp_n)
    plt.close("all")


def test_step_histtype_respects_range_with_density():
    _, bins, _ = plt.hist(_data(low=0.4, high=0.5), bins=4, range=(0, 1),
                          density=True, histtype="step")
    assert bins[0] == 0
    assert bins[-1] == 1
    plt.close("all")


def test_cumulative_density_respects_range():
    n, bins, _ = plt.hist(_data(low=0.3, high=0.6), bins=10, range=(0, 1),
                          density=True, cumulative=True)
    assert bins[0] == 0
    assert bins[-1] == 1
    assert np.isclose(n[-1], 1.0)
    plt.close("all")


def test_multiple_datasets_respect_range_with_density():
    d1 = _data(20, seed=1, low=0.2, high=0.4)
    d2 = _data(20, seed=2, low=0.5, high=0.7)
    _, bins, _ = plt.hist([d1, d2], bins=5, range=(0, 1), density=True)
    assert bins[0] == 0
    assert bins[-1] == 1
    plt.close("all")
