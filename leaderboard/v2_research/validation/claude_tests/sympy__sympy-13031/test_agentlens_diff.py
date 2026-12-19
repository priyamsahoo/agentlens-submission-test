from sympy.matrices import Matrix, SparseMatrix, ShapeError
from sympy.utilities.pytest import raises


def test_sparse_hstack_zero_row_matrices():
    mats = [SparseMatrix.zeros(0, n) for n in range(4)]
    result = SparseMatrix.hstack(*mats)
    assert result.shape == (0, 6)
    assert result == Matrix(0, 6, [])


def test_sparse_vstack_zero_col_matrices():
    mats = [SparseMatrix.zeros(n, 0) for n in range(4)]
    result = SparseMatrix.vstack(*mats)
    assert result.shape == (6, 0)
    assert result == Matrix(6, 0, [])


def test_sparse_hstack_one_row_matrices():
    mats = [SparseMatrix.zeros(1, n) for n in range(4)]
    result = SparseMatrix.hstack(*mats)
    assert result.shape == (1, 6)
    assert result == Matrix.zeros(1, 6)


def test_sparse_vstack_one_col_matrices():
    mats = [SparseMatrix.zeros(n, 1) for n in range(4)]
    result = SparseMatrix.vstack(*mats)
    assert result.shape == (6, 1)
    assert result == Matrix.zeros(6, 1)


def test_sparse_row_join_zero_row_matrices_adds_columns():
    a = SparseMatrix.zeros(0, 2)
    b = SparseMatrix.zeros(0, 3)
    assert a.row_join(b).shape == (0, 5)
    assert b.row_join(a).shape == (0, 5)


def test_sparse_col_join_zero_col_matrices_adds_rows():
    a = SparseMatrix.zeros(2, 0)
    b = SparseMatrix.zeros(3, 0)
    assert a.col_join(b).shape == (5, 0)
    assert b.col_join(a).shape == (5, 0)


def test_sparse_hstack_result_type_is_sparse():
    mats = [SparseMatrix.zeros(0, n) for n in range(4)]
    result = SparseMatrix.hstack(*mats)
    assert isinstance(result, SparseMatrix)
    mats = [SparseMatrix.zeros(n, 0) for n in range(4)]
    result = SparseMatrix.vstack(*mats)
    assert isinstance(result, SparseMatrix)


def test_sparse_null_matrix_row_join_with_data():
    m = SparseMatrix([[1, 2], [3, 4]])
    assert SparseMatrix.zeros(0, 0).row_join(m) == m
    assert SparseMatrix.zeros(2, 0).row_join(m) == m
    assert m.row_join(SparseMatrix.zeros(2, 0)) == m


def test_sparse_null_matrix_col_join_with_data():
    m = SparseMatrix([[1, 2, 3]])
    assert SparseMatrix.zeros(0, 0).col_join(m) == m
    assert SparseMatrix.zeros(0, 3).col_join(m) == m
    assert m.col_join(SparseMatrix.zeros(0, 3)) == m


def test_sparse_hstack_mixed_empty_and_data():
    result = SparseMatrix.hstack(
        SparseMatrix.zeros(2, 0),
        SparseMatrix([[1], [2]]),
        SparseMatrix.zeros(2, 0),
        SparseMatrix([[3], [4]]))
    assert result.shape == (2, 2)
    assert result == Matrix([[1, 3], [2, 4]])


def test_sparse_vstack_mixed_empty_and_data():
    result = SparseMatrix.vstack(
        SparseMatrix.zeros(0, 2),
        SparseMatrix([[1, 2]]),
        SparseMatrix.zeros(0, 2),
        SparseMatrix([[3, 4]]))
    assert result.shape == (2, 2)
    assert result == Matrix([[1, 2], [3, 4]])


def test_sparse_mismatched_nonempty_shapes_still_raise():
    raises(ShapeError,
           lambda: SparseMatrix.zeros(1, 2).row_join(SparseMatrix.zeros(2, 2)))
    raises(ShapeError,
           lambda: SparseMatrix.zeros(2, 1).col_join(SparseMatrix.zeros(2, 2)))
