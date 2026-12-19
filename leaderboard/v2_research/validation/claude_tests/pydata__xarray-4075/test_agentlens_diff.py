import numpy as np
import pytest

import xarray as xr
from xarray import DataArray, Dataset
from xarray.tests import assert_allclose, assert_equal


def test_issue_example_bool_weighted_mean():
    dta = DataArray([1.0, 1.0, 1.0])
    wgt = DataArray(np.array([1, 1, 0], dtype=bool))
    result = dta.weighted(wgt).mean()
    assert_allclose(DataArray(1.0), result)


def test_bool_sum_of_weights_counts_true():
    da = DataArray([1, 2])
    weights = DataArray([True, True])
    result = da.weighted(weights).sum_of_weights()
    assert_equal(DataArray(2), result)


def test_bool_sum_of_weights_partial():
    da = DataArray([1.0, 2.0, 3.0, 4.0])
    weights = DataArray([True, False, True, True])
    result = da.weighted(weights).sum_of_weights()
    assert float(result) == 3


def test_bool_weighted_mean_all_true_equals_plain_mean():
    da = DataArray([1.0, 2.0, 3.0, 6.0])
    weights = DataArray([True, True, True, True])
    result = da.weighted(weights).mean()
    assert_allclose(DataArray(3.0), result)


def test_bool_weighted_mean_selects_values():
    da = DataArray([2.0, 4.0, 100.0])
    weights = DataArray([True, True, False])
    result = da.weighted(weights).mean()
    assert_allclose(DataArray(3.0), result)


def test_bool_weights_match_int_weights():
    da = DataArray([1.5, 2.5, 7.0, -3.0, 4.0])
    mask = np.array([True, False, True, True, False])
    res_bool = da.weighted(DataArray(mask)).mean()
    res_int = da.weighted(DataArray(mask.astype(int))).mean()
    assert_allclose(res_int, res_bool)
    sow_bool = da.weighted(DataArray(mask)).sum_of_weights()
    sow_int = da.weighted(DataArray(mask.astype(int))).sum_of_weights()
    assert_allclose(sow_int, sow_bool)


def test_bool_weighted_mean_with_nan_skipna():
    da = DataArray([1.0, np.nan, 3.0, 5.0])
    weights = DataArray([True, True, True, False])
    assert float(da.weighted(weights).sum_of_weights()) == 2
    assert_allclose(DataArray(2.0), da.weighted(weights).mean())
    assert np.isnan(float(da.weighted(weights).mean(skipna=False)))


def test_bool_weights_all_false_gives_nan():
    da = DataArray([1.0, 2.0, 3.0])
    weights = DataArray([False, False, False])
    assert np.isnan(float(da.weighted(weights).sum_of_weights()))
    assert np.isnan(float(da.weighted(weights).mean()))


def test_bool_weighted_mean_along_dim():
    da = DataArray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dims=("y", "x"))
    weights = DataArray([True, True, False], dims="x")
    result = da.weighted(weights).mean(dim="x")
    expected = DataArray([1.5, 4.5], dims="y")
    assert_allclose(expected, result)

    sow = da.weighted(weights).sum_of_weights(dim="x")
    assert_allclose(DataArray([2.0, 2.0], dims="y"), sow.astype(float))


def test_bool_weighted_mean_over_all_dims_2d():
    da = DataArray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dims=("y", "x"))
    weights = DataArray([True, True, False], dims="x")
    result = da.weighted(weights).mean()
    assert_allclose(DataArray(3.0), result)


def test_bool_weighted_mean_dataset():
    ds = Dataset(
        {"a": ("x", [1.0, 2.0, 3.0]), "b": ("x", [4.0, 5.0, 6.0])}
    )
    weights = DataArray([True, False, True], dims="x")
    result = ds.weighted(weights).mean()
    expected = Dataset({"a": 2.0, "b": 5.0})
    assert_allclose(expected, result)


def test_bool_weighted_sum_unchanged():
    da = DataArray([1.0, 2.0, 3.0])
    weights = DataArray([True, True, False])
    result = da.weighted(weights).sum()
    assert_allclose(DataArray(3.0), result)
