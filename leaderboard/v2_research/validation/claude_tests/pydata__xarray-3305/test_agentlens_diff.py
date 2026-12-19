import numpy as np
import pytest

import xarray as xr
from xarray import DataArray, Dataset, Variable


def test_dataarray_quantile_keep_attrs_true_issue_example():
    da = DataArray([0, 0], dims="x", attrs={"units": "K"})
    out = da.quantile(0.9, dim="x", keep_attrs=True)
    assert dict(out.attrs) == {"units": "K"}
    np.testing.assert_allclose(out.values, 0.0)


def test_dataarray_quantile_keep_attrs_false_drops_attrs():
    da = DataArray([1.0, 2.0, 3.0], dims="x", attrs={"units": "K"})
    out = da.quantile(0.5, dim="x", keep_attrs=False)
    assert dict(out.attrs) == {}
    np.testing.assert_allclose(out.values, 2.0)


def test_dataarray_quantile_default_drops_attrs():
    da = DataArray([1.0, 2.0, 3.0], dims="x", attrs={"units": "K"})
    out = da.quantile(0.5, dim="x")
    assert dict(out.attrs) == {}


def test_dataarray_quantile_global_keep_attrs_option():
    da = DataArray([1.0, 2.0, 3.0], dims="x", attrs={"units": "K"})
    with xr.set_options(keep_attrs=True):
        out = da.quantile(0.5, dim="x")
    assert dict(out.attrs) == {"units": "K"}


def test_dataarray_quantile_explicit_false_overrides_global_option():
    da = DataArray([1.0, 2.0, 3.0], dims="x", attrs={"units": "K"})
    with xr.set_options(keep_attrs=True):
        out = da.quantile(0.5, dim="x", keep_attrs=False)
    assert dict(out.attrs) == {}


@pytest.mark.parametrize("q", [0.25, [0.5], [0.25, 0.75]])
def test_dataarray_quantile_keep_attrs_array_q(q):
    data = np.arange(12, dtype=float).reshape(3, 4)
    attrs = {"units": "m", "long_name": "length"}
    da = DataArray(data, dims=("x", "y"), attrs=attrs)
    out = da.quantile(q, dim="x", keep_attrs=True)
    expected = np.nanpercentile(data, np.array(q) * 100, axis=0)
    np.testing.assert_allclose(out.values, expected)
    assert dict(out.attrs) == attrs
    if np.ndim(q) == 0:
        assert "quantile" not in out.dims
    else:
        assert "quantile" in out.dims


def test_dataarray_quantile_keep_attrs_all_dims():
    data = np.arange(12, dtype=float).reshape(3, 4)
    da = DataArray(data, dims=("x", "y"), attrs={"units": "s"})
    out = da.quantile(0.5, keep_attrs=True)
    np.testing.assert_allclose(out.values, np.nanpercentile(data, 50))
    assert dict(out.attrs) == {"units": "s"}
    assert out.ndim == 0


def test_dataarray_quantile_keep_attrs_multiple_dims_list():
    data = np.arange(24, dtype=float).reshape(2, 3, 4)
    da = DataArray(data, dims=("x", "y", "z"), attrs={"units": "K"})
    out = da.quantile([0.1, 0.9], dim=["x", "y"], keep_attrs=True)
    expected = np.nanpercentile(
        data.reshape(6, 4), np.array([0.1, 0.9]) * 100, axis=0
    )
    np.testing.assert_allclose(out.values, expected)
    assert dict(out.attrs) == {"units": "K"}
    assert set(out.dims) == {"quantile", "z"}


def test_dataset_quantile_keep_attrs_true_keeps_variable_attrs():
    ds = Dataset(
        {
            "a": ("x", [1.0, 2.0, 3.0], {"units": "K"}),
            "b": (("x", "y"), np.ones((3, 2)), {"units": "m"}),
        },
        attrs={"title": "test"},
    )
    out = ds.quantile(0.5, dim="x", keep_attrs=True)
    assert dict(out.attrs) == {"title": "test"}
    assert dict(out["a"].attrs) == {"units": "K"}
    assert dict(out["b"].attrs) == {"units": "m"}
    np.testing.assert_allclose(out["a"].values, 2.0)


def test_dataset_quantile_keep_attrs_false_drops_variable_attrs():
    ds = Dataset(
        {"a": ("x", [1.0, 2.0, 3.0], {"units": "K"})}, attrs={"title": "test"}
    )
    out = ds.quantile(0.5, dim="x", keep_attrs=False)
    assert dict(out.attrs) == {}
    assert dict(out["a"].attrs) == {}


def test_variable_quantile_keep_attrs():
    var = Variable("x", [1.0, 2.0, 3.0, 4.0], attrs={"units": "K"})
    kept = var.quantile(0.5, dim="x", keep_attrs=True)
    dropped = var.quantile(0.5, dim="x")
    np.testing.assert_allclose(kept.values, 2.5)
    assert dict(kept.attrs) == {"units": "K"}
    assert dict(dropped.attrs) == {}


def test_dataarray_quantile_keep_attrs_does_not_alias_original():
    da = DataArray([1.0, 2.0, 3.0], dims="x", attrs={"units": "K"})
    out = da.quantile(0.5, dim="x", keep_attrs=True)
    out.attrs["units"] = "C"
    assert da.attrs["units"] == "K"
