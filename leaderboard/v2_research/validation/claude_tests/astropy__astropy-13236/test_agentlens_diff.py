import numpy as np
import pytest

from astropy.table import Table, QTable, Column, MaskedColumn, NdarrayMixin


def _struct_array():
    return np.array([(1, 'a'), (2, 'b'), (3, 'c'), (4, 'd')],
                    dtype=[('x', 'i4'), ('y', 'U2')])


def test_structured_array_in_init_becomes_column():
    a = _struct_array()
    t = Table([a], names=['a'])
    assert isinstance(t['a'], Column)
    assert not isinstance(t['a'], NdarrayMixin)
    assert t['a'].dtype == a.dtype


def test_structured_array_setitem_becomes_column():
    a = _struct_array()
    t = Table()
    t['a'] = a
    assert isinstance(t['a'], Column)
    assert not isinstance(t['a'], NdarrayMixin)
    assert t['a'].dtype.names == ('x', 'y')


def test_structured_array_add_column_becomes_column():
    a = _struct_array()
    t = Table([[1, 2, 3, 4]], names=['n'])
    t.add_column(a, name='s')
    assert isinstance(t['s'], Column)
    assert not isinstance(t['s'], NdarrayMixin)
    assert t.colnames == ['n', 's']


def test_structured_array_values_preserved():
    a = _struct_array()
    t = Table()
    t['a'] = a
    assert np.all(t['a']['x'] == a['x'])
    assert np.all(t['a']['y'] == a['y'])
    assert t['a'][1]['x'] == 2
    assert t['a'][2]['y'] == 'c'
    assert t[3]['a']['x'] == 4
    assert t[3]['a']['y'] == 'd'


def test_unnamed_fields_structured_array_becomes_column():
    a = np.array([(1, 'a'), (2, 'b'), (3, 'c')], dtype='<i4,|U1')
    t = Table([a], names=['a'])
    assert isinstance(t['a'], Column)
    assert t['a'][1][1] == a[1][1]
    assert t['a'][2][0] == a[2][0]
    assert t[1]['a'][1] == a[1][1]


def test_recarray_becomes_column():
    c = np.rec.fromrecords([(100., 'raa'), (200., 'rbb'), (300., 'rcc')],
                           names=['rx', 'ry'])
    t = Table()
    t['c'] = c
    assert isinstance(t['c'], Column)
    assert not isinstance(t['c'], NdarrayMixin)
    assert t['c'][1]['rx'] == c[1]['rx']
    assert t['c'][1]['ry'] == c[1]['ry']


def test_explicit_ndarray_mixin_is_kept():
    a = _struct_array().view(NdarrayMixin)
    t = Table([a], names=['a'])
    t['b'] = _struct_array().view(NdarrayMixin)
    assert isinstance(t['a'], NdarrayMixin)
    assert isinstance(t['b'], NdarrayMixin)
    assert t['a'][1]['x'] == 2
    assert t['b'][2]['y'] == 'c'


def test_explicit_column_wrapping_unchanged():
    a = _struct_array()
    t = Table()
    t['a'] = Column(a)
    t['b'] = a
    assert type(t['a']) is type(t['b'])
    assert isinstance(t['b'], Column)
    assert np.all(t['a'] == t['b'])


def test_masked_structured_array_becomes_masked_column():
    dtype = np.dtype([('z', 'f8'), ('x', 'f8'), ('y', 'i4')])
    t = Table()
    t['a'] = np.ma.array([(1, 2, 3), (4, 5, 6)],
                         mask=[(False, False, True), (False, True, False)],
                         dtype=dtype)
    assert isinstance(t['a'], MaskedColumn)
    assert np.all(t['a']['z'].mask == [False, False])
    assert np.all(t['a']['x'].mask == [False, True])
    assert np.all(t['a']['y'].mask == [True, False])


def test_qtable_structured_array_becomes_column():
    a = _struct_array()
    t = QTable()
    t['a'] = a
    assert isinstance(t['a'], Column)
    assert not isinstance(t['a'], NdarrayMixin)
    assert np.all(t['a']['x'] == a['x'])


def test_structured_column_slicing_keeps_column():
    a = _struct_array()
    t = Table()
    t['a'] = a
    t2 = t[1:3]
    assert isinstance(t2['a'], Column)
    assert len(t2) == 2
    assert np.all(t2['a']['x'] == [2, 3])
    assert np.all(t2['a']['y'] == ['b', 'c'])


def test_plain_2d_array_still_column():
    d = np.arange(8, dtype='i8').reshape(4, 2)
    t = Table()
    t['d'] = d
    t['s'] = _struct_array()
    assert isinstance(t['d'], Column)
    assert t['d'].shape == (4, 2)
    assert t['d'][1][0] == d[1][0]
    assert t['d'][1][1] == d[1][1]
    assert isinstance(t['s'], Column)
