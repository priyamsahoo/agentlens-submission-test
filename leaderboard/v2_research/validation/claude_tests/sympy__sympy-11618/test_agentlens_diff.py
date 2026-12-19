from sympy import Rational, S, Symbol, simplify, sqrt
from sympy.geometry import Point, Point2D, Point3D

x = Symbol('x', real=True)
y = Symbol('y', real=True)
z = Symbol('z', real=True)


def test_issue_example_2d_to_3d():
    assert Point(2, 0).distance(Point(1, 0, 2)) == sqrt(5)


def test_issue_example_3d_to_2d():
    assert Point3D(1, 0, 2).distance(Point2D(2, 0)) == sqrt(5)


def test_mixed_dimension_distance_is_symmetric():
    pairs = [
        (Point2D(2, 0), Point3D(1, 0, 2)),
        (Point2D(-1, 4), Point3D(3, 3, -2)),
        (Point2D(0, 0), Point3D(1, 1, 1)),
    ]
    for p, q in pairs:
        assert p.distance(q) == q.distance(p)


def test_third_coordinate_not_ignored():
    assert Point(2, 0).distance(Point(1, 0, 2)) != 1
    assert Point(0, 0).distance(Point(0, 0, 7)) == 7
    assert Point3D(0, 0, 7).distance(Point(0, 0)) == 7


def test_missing_coordinate_treated_as_zero():
    assert Point(1, 2).distance(Point(1, 2, 0)) == 0
    assert Point3D(1, 2, 0).distance(Point2D(1, 2)) == 0
    assert Point2D(2, 0).distance(Point3D(1, 0, 0)) == 1


def test_negative_coordinates_mixed_dimensions():
    assert Point3D(-1, -2, -3).distance(Point2D(1, 2)) == sqrt(29)
    assert Point2D(1, 2).distance(Point3D(-1, -2, -3)) == sqrt(29)


def test_rational_coordinates_mixed_dimensions():
    d = Point(Rational(1, 2), 0).distance(Point(0, 0, Rational(1, 2)))
    assert simplify(d - sqrt(2)/2) == 0


def test_symbolic_coordinates_mixed_dimensions():
    d = Point(x, y).distance(Point(0, 0, z))
    assert simplify(d - sqrt(x**2 + y**2 + z**2)) == 0
    d2 = Point3D(0, 0, z).distance(Point2D(x, y))
    assert simplify(d2 - sqrt(x**2 + y**2 + z**2)) == 0


def test_same_dimension_distances_unchanged():
    assert Point(0, 0).distance(Point(3, 4)) == 5
    assert Point2D(1, 1).distance(Point2D(4, 5)) == 5
    assert Point3D(1, 2, 3).distance(Point3D(4, 6, 3)) == 5
    assert Point3D(0, 0, 0).distance(Point3D(1, 2, 2)) == 3


def test_distance_to_same_length_sequence():
    assert Point(0, 0).distance((3, 4)) == 5
    assert Point3D(0, 0, 0).distance((1, 2, 2)) == 3


def test_higher_dimensional_point_against_2d():
    p = Point(1, 2, 3, 4)
    assert Point(0, 0).distance(p) == sqrt(30)
    assert p.distance(Point(0, 0)) == sqrt(30)


def test_mixed_dimension_distance_matches_padded_3d():
    p2 = Point2D(5, -3)
    q3 = Point3D(2, 1, 12)
    padded = Point3D(5, -3, 0)
    assert p2.distance(q3) == padded.distance(q3)
    assert p2.distance(q3) == 13
