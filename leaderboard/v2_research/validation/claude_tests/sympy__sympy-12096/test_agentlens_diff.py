import math

from sympy import Float, N, Rational, Symbol, pi, sin
from sympy.utilities.lambdify import implemented_function

x = Symbol('x')

sq = implemented_function('sq_agentlens', lambda t: t**2)
dbl = implemented_function('dbl_agentlens', lambda t: 2*t)
third = implemented_function('third_agentlens', lambda t: t/3)
add2 = implemented_function('add2_agentlens', lambda a, b: a + b)
root = implemented_function('root_agentlens', lambda t: math.sqrt(t))


def test_composition_of_different_implemented_functions():
    assert sq(dbl(2)).evalf() == Float(16)


def test_implemented_function_nested_in_itself():
    assert sq(sq(2)).evalf() == Float(16)


def test_triple_nesting():
    assert sq(dbl(sq(2))).evalf() == Float(64)


def test_nested_result_is_float():
    result = sq(dbl(2)).evalf()
    assert isinstance(result, Float)


def test_nested_with_N():
    assert N(sq(dbl(2))) == Float(16)


def test_nested_after_subs():
    assert sq(dbl(x)).subs(x, 3).evalf() == Float(36)


def test_nested_rational_argument():
    assert sq(dbl(Rational(1, 2))).evalf() == Float(1)


def test_nested_high_precision():
    result = sq(third(1)).evalf(30)
    assert abs(result - Rational(1, 9)) < 1e-25


def test_implemented_function_of_pi():
    result = sq(pi).evalf()
    assert isinstance(result, Float)
    assert abs(result - (pi**2).evalf()) < 1e-12


def test_implemented_function_of_builtin_function():
    result = sq(sin(1)).evalf()
    assert isinstance(result, Float)
    assert abs(result - (sin(1)**2).evalf()) < 1e-12


def test_multiarg_implemented_function_with_nested_args():
    assert add2(sq(2), dbl(3)).evalf() == Float(10)


def test_builtin_wrapping_nested_implemented_functions():
    result = sin(sq(dbl(1))).evalf()
    assert abs(result - sin(4).evalf()) < 1e-12
    assert root(sq(3)).evalf() == Float(3)
