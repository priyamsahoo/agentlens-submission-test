import numpy as np
import pytest

from xarray import Dataset, combine_by_coords
from xarray.testing import assert_identical


def _split_along_x(ycoord, x1=(1, 2, 3), x2=(4, 5, 6, 7), seed=0):
    rng = np.random.RandomState(seed)
    n1, n2 = len(x1), len(x2)
    data = rng.rand(n1 + n2, len(ycoord))
    ds1 = Dataset(data_vars=dict(data=(['x', 'y'], data[:n1, :])),
                  coords=dict(x=list(x1), y=ycoord))
    ds2 = Dataset(data_vars=dict(data=(['x', 'y'], data[n1:, :])),
                  coords=dict(x=list(x2), y=ycoord))
    expected = Dataset(data_vars=dict(data=(['x', 'y'], data)),
                       coords=dict(x=list(x1) + list(x2), y=ycoord))
    return ds1, ds2, expected


def test_issue_example_non_monotonic_string_bystander():
    ds1, ds2, expected = _split_along_x(['a', 'c', 'b'])
    actual = combine_by_coords((ds1, ds2))
    assert_identical(expected, actual)


def test_bystander_coordinate_order_is_preserved():
    ds1, ds2, _ = _split_along_x(['a', 'c', 'b'])
    actual = combine_by_coords((ds1, ds2))
    assert list(actual['y'].values) == ['a', 'c', 'b']
    assert list(actual['x'].values) == [1, 2, 3, 4, 5, 6, 7]


def test_non_monotonic_numeric_bystander():
    ds1, ds2, expected = _split_along_x([3, 1, 2])
    actual = combine_by_coords([ds1, ds2])
    assert_identical(expected, actual)


def test_reversed_input_order_with_non_monotonic_bystander():
    ds1, ds2, expected = _split_along_x(['a', 'c', 'b'])
    actual = combine_by_coords([ds2, ds1])
    assert_identical(expected, actual)


def test_multiple_non_monotonic_bystander_dimensions():
    rng = np.random.RandomState(1)
    ycoord = ['b', 'a', 'c']
    zcoord = [10, 30, 20, 0]
    data = rng.rand(5, 3, 4)
    ds1 = Dataset(data_vars=dict(data=(['x', 'y', 'z'], data[:2])),
                  coords=dict(x=[1, 2], y=ycoord, z=zcoord))
    ds2 = Dataset(data_vars=dict(data=(['x', 'y', 'z'], data[2:])),
                  coords=dict(x=[3, 4, 5], y=ycoord, z=zcoord))
    expected = Dataset(data_vars=dict(data=(['x', 'y', 'z'], data)),
                       coords=dict(x=[1, 2, 3, 4, 5], y=ycoord, z=zcoord))
    actual = combine_by_coords([ds1, ds2])
    assert_identical(expected, actual)


def test_decreasing_concat_dim_with_non_monotonic_bystander():
    ds1, ds2, expected = _split_along_x(['a', 'c', 'b'],
                                        x1=(7, 6, 5, 4), x2=(3, 2, 1))
    actual = combine_by_coords([ds2, ds1])
    assert_identical(expected, actual)


def test_non_monotonic_concat_dimension_still_raises():
    ycoord = ['a', 'c', 'b']
    ds1 = Dataset(data_vars=dict(data=(['x', 'y'], np.zeros((2, 3)))),
                  coords=dict(x=[1, 4], y=ycoord))
    ds2 = Dataset(data_vars=dict(data=(['x', 'y'], np.ones((2, 3)))),
                  coords=dict(x=[2, 3], y=ycoord))
    with pytest.raises(ValueError):
        combine_by_coords([ds1, ds2])


def test_two_concat_dims_with_non_monotonic_bystander():
    rng = np.random.RandomState(2)
    ycoord = ['z', 'a', 'm']
    data = rng.rand(4, 4, 3)
    xs = [[0, 1], [2, 3]]
    ts = [[10, 11], [12, 13]]
    pieces = []
    for i, x in enumerate(xs):
        for j, t in enumerate(ts):
            block = data[2 * i:2 * i + 2, 2 * j:2 * j + 2, :]
            pieces.append(Dataset(
                data_vars=dict(data=(['x', 't', 'y'], block)),
                coords=dict(x=x, t=t, y=ycoord)))
    expected = Dataset(data_vars=dict(data=(['x', 't', 'y'], data)),
                       coords=dict(x=[0, 1, 2, 3], t=[10, 11, 12, 13],
                                   y=ycoord))
    actual = combine_by_coords(pieces[::-1])
    assert_identical(expected, actual)


def test_single_dataset_with_non_monotonic_coordinate():
    ds = Dataset(data_vars=dict(data=(['x', 'y'], np.arange(6.).reshape(2, 3))),
                 coords=dict(x=[2, 1], y=['a', 'c', 'b']))
    actual = combine_by_coords([ds])
    assert_identical(ds, actual)


def test_multiple_data_variables_with_non_monotonic_bystander():
    rng = np.random.RandomState(3)
    ycoord = ['a', 'c', 'b']
    a = rng.rand(5, 3)
    b = rng.rand(5, 3)
    ds1 = Dataset(data_vars=dict(a=(['x', 'y'], a[:2]), b=(['x', 'y'], b[:2])),
                  coords=dict(x=[1, 2], y=ycoord))
    ds2 = Dataset(data_vars=dict(a=(['x', 'y'], a[2:]), b=(['x', 'y'], b[2:])),
                  coords=dict(x=[3, 4, 5], y=ycoord))
    expected = Dataset(data_vars=dict(a=(['x', 'y'], a), b=(['x', 'y'], b)),
                       coords=dict(x=[1, 2, 3, 4, 5], y=ycoord))
    actual = combine_by_coords([ds1, ds2])
    assert_identical(expected, actual)


def test_different_variable_groups_with_non_monotonic_bystander():
    rng = np.random.RandomState(4)
    ycoord = ['a', 'c', 'b']
    a = rng.rand(5, 3)
    b = rng.rand(5, 3)
    pieces = [
        Dataset(data_vars=dict(a=(['x', 'y'], a[:2])),
                coords=dict(x=[1, 2], y=ycoord)),
        Dataset(data_vars=dict(a=(['x', 'y'], a[2:])),
                coords=dict(x=[3, 4, 5], y=ycoord)),
        Dataset(data_vars=dict(b=(['x', 'y'], b[:2])),
                coords=dict(x=[1, 2], y=ycoord)),
        Dataset(data_vars=dict(b=(['x', 'y'], b[2:])),
                coords=dict(x=[3, 4, 5], y=ycoord)),
    ]
    expected = Dataset(data_vars=dict(a=(['x', 'y'], a), b=(['x', 'y'], b)),
                       coords=dict(x=[1, 2, 3, 4, 5], y=ycoord))
    actual = combine_by_coords(pieces)
    assert_identical(expected, actual)
