from sympy import (Add, Max, Min, Mul, N, Symbol, pi, sstr, sympify)
from sympy.abc import x, y


def NS(e, n=15, **options):
    return sstr(sympify(e).evalf(n, **options), full_prec=True)


def _value(expr, subs):
    return float(expr.subs(subs).evalf())


def test_mul_max_first_evalf():
    assert NS(Mul(Max(0, y), x, evaluate=False).evalf()) == 'x*Max(0, y)'


def test_mul_max_last_evalf():
    assert NS(Mul(x, Max(0, y), evaluate=False).evalf()) == 'x*Max(0, y)'


def test_mul_max_order_independent():
    a = Mul(Max(0, y), x, evaluate=False).evalf()
    b = Mul(x, Max(0, y), evaluate=False).evalf()
    assert a == b
    assert a == x*Max(0, y)


def test_mul_min_first_evalf():
    res = Mul(Min(0, y), x, evaluate=False).evalf()
    assert res.has(Min)
    assert res.has(x)
    assert abs(_value(res, {x: 2, y: -3}) - (-6.0)) < 1e-12
    assert abs(_value(res, {x: 2, y: 3}) - 0.0) < 1e-12


def test_mul_max_evalf_with_precision():
    expr = Mul(Max(0, y), x, evaluate=False)
    assert NS(expr.evalf(5), 5) == 'x*Max(0, y)'
    res = N(expr, 30)
    assert res.has(Max)
    assert abs(_value(res, {x: 3, y: 4}) - 12.0) < 1e-12


def test_mul_max_with_numeric_coefficient():
    res = Mul(Max(0, y), x, 3, evaluate=False).evalf()
    assert res.has(Max)
    assert abs(_value(res, {x: 2, y: 5}) - 30.0) < 1e-12
    assert abs(_value(res, {x: 2, y: -5}) - 0.0) < 1e-12


def test_mul_max_with_pi_evaluates_constant():
    res = Mul(Max(0, y), pi, evaluate=False).evalf()
    assert res.has(Max)
    assert abs(_value(res, {y: 1}) - 3.141592653589793) < 1e-12


def test_mul_max_nonzero_lower_bound():
    res = Mul(Max(1, y), x, evaluate=False).evalf()
    assert res.has(Max)
    assert abs(_value(res, {x: 2, y: 5}) - 10.0) < 1e-12
    assert abs(_value(res, {x: 2, y: -5}) - 2.0) < 1e-12


def test_unevaluated_mul_inside_add_evalf():
    res = Add(Mul(Max(0, y), x, evaluate=False), 1, evaluate=False).evalf()
    assert res.has(Max)
    assert abs(_value(res, {x: 2, y: 3}) - 7.0) < 1e-12


def test_mul_of_max_and_min_evalf():
    res = Mul(Max(0, y), Min(0, x), evaluate=False).evalf()
    assert res.has(Max)
    assert res.has(Min)
    assert abs(_value(res, {x: -2, y: 3}) - (-6.0)) < 1e-12


def test_mul_max_with_real_symbol_evalf():
    r = Symbol('r', real=True)
    res = Mul(Max(0, r), x, evaluate=False).evalf()
    assert abs(_value(res, {x: 4, r: 2}) - 8.0) < 1e-12
    assert abs(_value(res, {x: 4, r: -2}) - 0.0) < 1e-12


def test_power_of_unevaluated_mul_with_max_evalf():
    base = Mul(Max(0, y), x, evaluate=False)
    res = (base**2).evalf()
    assert abs(_value(res, {x: 2, y: 3}) - 36.0) < 1e-12
