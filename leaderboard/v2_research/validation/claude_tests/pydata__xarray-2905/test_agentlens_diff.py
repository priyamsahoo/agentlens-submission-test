import numpy as np
import pandas as pd

import xarray as xr
from xarray import Variable


class HasValues:
    values = 5


class CustomWithValuesAttr:
    def __init__(self, array):
        self.values = array


def test_loc_assignment_stores_object_with_values_attribute():
    da = xr.DataArray([None])
    obj = HasValues()
    da.loc[{"dim_0": 0}] = obj
    assert da.values.dtype == object
    assert da.values[0] is obj


def test_loc_assignment_of_set_still_works():
    da = xr.DataArray([None])
    da.loc[{"dim_0": 0}] = set()
    assert da.values.dtype == object
    assert da.values[0] == set()


def test_zero_dim_variable_keeps_object_with_values_attribute():
    obj = CustomWithValuesAttr(np.arange(3))
    var = Variable(dims=(), data=obj)
    assert var.shape == ()
    assert var.dtype == object
    assert var.values.item() is obj


def test_positional_setitem_in_object_dataarray():
    da = xr.DataArray(np.array([None, None, None], dtype=object), dims="x")
    obj = CustomWithValuesAttr(np.arange(3))
    da[1] = obj
    assert da.values[1] is obj
    assert da.values[0] is None
    assert da.values[2] is None
    assert da.shape == (3,)


def test_variable_setitem_keeps_object():
    var = Variable("x", np.array([None, None], dtype=object))
    obj = HasValues()
    var[0] = obj
    assert var.values[0] is obj
    assert var.values[1] is None


def test_dict_with_values_method_is_stored():
    da = xr.DataArray(np.array([None, None], dtype=object), dims="x")
    value = {"a": 1}
    da[0] = value
    assert isinstance(da.values[0], dict)
    assert da.values[0] == {"a": 1}
    assert da.values[1] is None


def test_pandas_series_is_still_unwrapped():
    var = Variable("x", pd.Series([1, 2, 3]))
    assert var.dtype.kind == "i"
    np.testing.assert_array_equal(var.values, np.array([1, 2, 3]))


def test_pandas_dataframe_is_still_unwrapped():
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    var = Variable(("x", "y"), df)
    assert var.shape == (2, 2)
    assert var.dtype.kind == "f"
    np.testing.assert_array_equal(var.values, df.values)


def test_pandas_index_is_still_unwrapped():
    var = Variable("x", pd.Index([10, 20, 30]))
    assert var.shape == (3,)
    np.testing.assert_array_equal(var.values, np.array([10, 20, 30]))


def test_zero_dim_dataarray_from_object_with_values_attribute():
    obj = HasValues()
    da = xr.DataArray(obj)
    assert da.shape == ()
    assert da.dtype == object
    assert da.values.item() is obj


def test_dataset_loc_assignment_with_coordinate_label():
    ds = xr.Dataset(
        {"a": ("x", np.array([None, None], dtype=object))},
        coords={"x": [10, 20]},
    )
    obj = CustomWithValuesAttr([1, 2, 3])
    ds["a"].loc[{"x": 20}] = obj
    assert ds["a"].values[1] is obj
    assert ds["a"].values[0] is None


def test_values_attribute_list_not_expanded():
    obj = CustomWithValuesAttr([1, 2, 3])
    var = Variable(dims=(), data=obj)
    assert var.shape == ()
    assert var.values.item() is obj
    assert var.values.item().values == [1, 2, 3]
