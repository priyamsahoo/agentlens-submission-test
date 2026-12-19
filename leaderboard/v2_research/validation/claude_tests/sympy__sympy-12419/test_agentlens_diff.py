from sympy import (Identity, MatrixSymbol, Q, Sum, Symbol, assuming, eye,
                   refine, symbols)

n = Symbol('n', integer=True, positive=True)


def test_identity_symbolic_entry_not_zero():
    i, j = symbols('i j')
    In = Identity(n)
    assert In[i, j] != 0


def test_identity_concrete_entries():
    In = Identity(n)
    assert In[0, 0] == 1
    assert In[1, 1] == 1
    assert In[0, 1] == 0
    assert In[1, 0] == 0


def test_identity_symbolic_entry_substitution():
    i, j = symbols('i j')
    e = Identity(n)[i, j]
    assert e.subs({i: 1, j: 1}) == 1
    assert e.subs({i: 2, j: 2}) == 1
    assert e.subs({i: 1, j: 2}) == 0
    assert e.subs({i: 3, j: 0}) == 0
    assert e.subs(j, i) == 1


def test_identity_diagonal_symbolic_entry_is_one():
    i = symbols('i')
    assert Identity(n)[i, i] == 1


def test_identity_double_sum_combined_limits():
    i, j = symbols('i j')
    In = Identity(n)
    assert Sum(In[i, j], (i, 0, n - 1), (j, 0, n - 1)).subs(n, 3).doit() == 3


def test_identity_nested_sum():
    i, j = symbols('i j')
    In = Identity(n)
    assert Sum(Sum(In[i, j], (i, 0, n - 1)), (j, 0, n - 1)).subs(n, 3).doit() == 3
    assert Sum(Sum(In[i, j], (i, 0, n - 1)), (j, 0, n - 1)).subs(n, 5).doit() == 5


def test_numeric_identity_sum_of_symbolic_entries():
    i, j = symbols('i j')
    I4 = Identity(4)
    assert Sum(I4[i, j], (i, 0, 3), (j, 0, 3)).doit() == 4


def test_identity_row_sum():
    i, j = symbols('i j')
    In = Identity(n)
    assert Sum(In[i, j], (i, 0, n - 1)).subs({n: 3, j: 1}).doit() == 1
    assert Sum(In[i, j], (i, 0, n - 1)).subs({n: 3, j: 5}).doit() == 0


def test_identity_trace_sum_still_n():
    i = symbols('i', integer=True)
    In = Identity(n)
    assert Sum(In[i, i], (i, 0, n - 1)).doit() == n


def test_identity_transpose_entries():
    i, j = symbols('i j')
    In = Identity(n)
    assert In.T[i, j] != 0
    assert In.T[i, j].subs({i: 2, j: 2}) == 1
    assert In.T[i, j].subs({i: 2, j: 0}) == 0


def test_identity_explicit_matches_eye():
    assert Identity(3).as_explicit() == eye(3)


def test_issue_orthogonal_product_total_sum():
    i, j = symbols('i j', integer=True)
    M = MatrixSymbol('M', n, n)
    with assuming(Q.orthogonal(M)):
        e = refine((M.T * M).doit())
    assert e[0, 0] == 1
    assert e[0, 1] == 0
    assert e[i, j] != 0
    assert Sum(e[i, i], (i, 0, n - 1)).doit() == n
    total = Sum(Sum(e[i, j], (i, 0, n - 1)), (j, 0, n - 1))
    assert total.subs(n, 3).doit() == 3
