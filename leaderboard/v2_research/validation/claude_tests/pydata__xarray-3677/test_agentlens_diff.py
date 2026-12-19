import numpy as np
import pytest

import xarray as xr
from xarray.testing import assert_equal, assert_identical


def test_merge_scalar_dataarray_matches_top_level_merge():
    ds = xr.Dataset({"a": 0})
    da = xr.DataArray(1, name="b")
    assert_identical(ds.merge(da), xr.merge([ds, da]))


def test_merge_dataarray_adds_named_variable():
    ds = xr.Dataset({"a": 0})
    da = xr.DataArray(1, name="b")
    actual = ds.merge(da)
    assert isinstance(actual, xr.Dataset)
    assert set(actual.data_vars) == {"a", "b"}
    assert actual["a"].item() == 0
    assert actual["b"].item() == 1


def test_merge_dataarray_with_shared_dimension_coords():
    ds = xr.Dataset({"a": ("x", [1, 2, 3])}, coords={"x": [10, 20, 30]})
    da = xr.DataArray([4, 5, 6], dims="x", coords={"x": [10, 20, 30]}, name="b")
    actual = ds.merge(da)
    expected = xr.Dataset(
        {"a": ("x", [1, 2, 3]), "b": ("x", [4, 5, 6])}, coords={"x": [10, 20, 30]}
    )
    assert_identical(actual, expected)
    assert_identical(actual, xr.merge([ds, da]))


def test_merge_dataarray_outer_join_on_misaligned_coords():
    ds = xr.Dataset({"a": ("x", [1.0, 2.0])}, coords={"x": [0, 1]})
    da = xr.DataArray([3.0, 4.0], dims="x", coords={"x": [1, 2]}, name="b")
    actual = ds.merge(da)
    np.testing.assert_array_equal(actual["x"].values, [0, 1, 2])
    np.testing.assert_array_equal(actual["a"].values, [1.0, 2.0, np.nan])
    np.testing.assert_array_equal(actual["b"].values, [np.nan, 3.0, 4.0])
    assert_identical(actual, xr.merge([ds, da]))


def test_merge_dataarray_respects_join_argument():
    ds = xr.Dataset({"a": ("x", [1.0, 2.0])}, coords={"x": [0, 1]})
    da = xr.DataArray([3.0, 4.0], dims="x", coords={"x": [1, 2]}, name="b")

    inner = ds.merge(da, join="inner")
    np.testing.assert_array_equal(inner["x"].values, [1])
    assert inner["a"].values.tolist() == [2.0]
    assert inner["b"].values.tolist() == [3.0]

    left = ds.merge(da, join="left")
    np.testing.assert_array_equal(left["x"].values, [0, 1])
    np.testing.assert_array_equal(left["b"].values, [np.nan, 3.0])


def test_merge_dataarray_fill_value():
    ds = xr.Dataset({"a": ("x", [1, 2])}, coords={"x": [0, 1]})
    da = xr.DataArray([3, 4], dims="x", coords={"x": [1, 2]}, name="b")
    actual = ds.merge(da, fill_value=-1)
    np.testing.assert_array_equal(actual["a"].values, [1, 2, -1])
    np.testing.assert_array_equal(actual["b"].values, [-1, 3, 4])
    assert_identical(actual, xr.merge([ds, da], fill_value=-1))


def test_merge_conflicting_dataarray_raises_merge_error():
    ds = xr.Dataset({"a": 0})
    da = xr.DataArray(1, name="a")
    with pytest.raises(xr.MergeError):
        ds.merge(da)


def test_merge_identical_dataarray_is_noop():
    ds = xr.Dataset({"a": ("x", [1, 2])}, coords={"x": [0, 1]})
    da = ds["a"].copy()
    actual = ds.merge(da)
    assert_identical(actual, ds)


def test_merge_dataarray_overwrite_vars():
    ds = xr.Dataset({"a": 0, "c": 5})
    da = xr.DataArray(1, name="a")
    actual = ds.merge(da, overwrite_vars="a")
    assert actual["a"].item() == 1
    assert actual["c"].item() == 5


def test_merge_dataarray_preserves_attrs_and_nondim_coords():
    ds = xr.Dataset({"a": ("x", [1, 2])}, coords={"x": [0, 1]})
    da = xr.DataArray(
        [3, 4],
        dims="x",
        coords={"x": [0, 1], "label": ("x", ["p", "q"])},
        name="b",
        attrs={"units": "m"},
    )
    actual = ds.merge(da)
    assert actual["b"].attrs == {"units": "m"}
    assert "label" in actual.coords
    assert actual["label"].values.tolist() == ["p", "q"]
    assert_identical(actual, xr.merge([ds, da]))


def test_merge_dataarray_does_not_modify_inputs():
    ds = xr.Dataset({"a": 0})
    da = xr.DataArray(1, name="b")
    ds_copy = ds.copy(deep=True)
    da_copy = da.copy(deep=True)
    ds.merge(da)
    assert_identical(ds, ds_copy)
    assert_identical(da, da_copy)
    assert "b" not in ds


def test_chained_dataarray_merges():
    ds = xr.Dataset({"a": ("x", [1, 2])})
    da1 = xr.DataArray([3, 4], dims="x", name="b")
    da2 = xr.DataArray(7, name="c")
    actual = ds.merge(da1).merge(da2)
    expected = xr.merge([ds, da1, da2])
    assert_equal(actual, expected)
    assert set(actual.data_vars) == {"a", "b", "c"}
