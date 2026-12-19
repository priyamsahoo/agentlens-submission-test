import warnings

import numpy as np
import pandas as pd
import pytest

import xarray as xr
from xarray.testing import assert_allclose, assert_equal


X = np.array([0.0, 0.1, 1.1, 1.2])
Y = np.array([0.0, 1.0, 2.5])
DATA = np.arange(12, dtype=float).reshape(4, 3)


def _make_da():
    return xr.DataArray(
        DATA,
        dims=("x", "y"),
        coords={"x": X, "y": Y, "x2": ("x", X ** 2)},
        name="var",
    )


def test_dataarray_integrate_accepts_coord_keyword():
    da = _make_da()
    result = da.integrate(coord="x")
    assert result.dims == ("y",)
    np.testing.assert_allclose(result.values, np.trapz(DATA, X, axis=0))


def test_dataarray_integrate_positional_matches_coord_keyword():
    da = _make_da()
    assert_equal(da.integrate("x"), da.integrate(coord="x"))


def test_coord_keyword_does_not_emit_future_warning():
    da = _make_da()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        da.integrate(coord="x")
    assert not [w for w in record if issubclass(w.category, FutureWarning)]


def test_dim_keyword_is_deprecated_with_future_warning():
    da = _make_da()
    with pytest.warns(FutureWarning):
        result = da.integrate(dim="x")
    assert_equal(result, da.integrate(coord="x"))


def test_passing_both_dim_and_coord_raises():
    da = _make_da()
    with pytest.raises((ValueError, TypeError)):
        da.integrate(coord="x", dim="x")


def test_dataarray_and_dataset_integrate_consistent():
    da = _make_da()
    ds = da.to_dataset()
    assert_allclose(da.integrate(coord="x"), ds.integrate(coord="x")["var"])
    assert_allclose(da.integrate(coord="y"), ds.integrate("y")["var"])


def test_integrate_multiple_coords_with_coord_keyword():
    da = _make_da()
    result = da.integrate(coord=["x", "y"])
    expected = da.integrate(coord="x").integrate(coord="y")
    assert_allclose(result, expected)
    assert result.dims == ()


def test_dim_keyword_with_sequence_warns_and_matches():
    da = _make_da()
    with pytest.warns(FutureWarning):
        result = da.integrate(dim=["x", "y"])
    assert_allclose(result, da.integrate(coord=["x", "y"]))


def test_integrate_non_index_coordinate_with_coord_keyword():
    da = _make_da()
    result = da.integrate(coord="x2")
    assert result.dims == ("y",)
    np.testing.assert_allclose(result.values, np.trapz(DATA, X ** 2, axis=0))


def test_integrate_datetime_coord_with_coord_keyword():
    time = pd.date_range("2000-01-01", periods=4, freq="D")
    da = xr.DataArray(
        np.array([1.0, 2.0, 3.0, 4.0]), dims="time", coords={"time": time}
    )
    by_keyword = da.integrate(coord="time", datetime_unit="D")
    by_position = da.integrate("time", "D")
    assert float(by_keyword) == pytest.approx(7.5)
    assert float(by_position) == pytest.approx(7.5)
    expected = da.to_dataset(name="v").integrate(coord="time", datetime_unit="D")
    assert float(expected["v"]) == pytest.approx(float(by_keyword))


def test_dataset_integrate_coord_keyword_still_works():
    ds = _make_da().to_dataset()
    result = ds.integrate(coord="x")
    assert "x" not in result.dims
    np.testing.assert_allclose(result["var"].values, np.trapz(DATA, X, axis=0))


def test_integrate_multidimensional_coord_raises():
    da = _make_da().assign_coords(x2d=(("x", "y"), DATA))
    with pytest.raises(ValueError):
        da.integrate(coord="x2d")
    with pytest.raises(ValueError):
        da.integrate("x2d")
