from sympy.combinatorics.permutations import Permutation, Cycle
from sympy.utilities.pytest import raises


def test_same_transposition_twice_is_identity():
    p = Permutation([[0, 1], [0, 1]])
    assert p.array_form == [0, 1]
    assert p.is_Identity
    assert p.size == 2


def test_non_disjoint_transpositions_left_to_right():
    p = Permutation([[0, 1], [0, 2]])
    assert p == Permutation(0, 1, 2)
    assert p.array_form == [1, 2, 0]


def test_order_of_non_disjoint_cycles_matters():
    p = Permutation([[0, 1], [1, 2]])
    q = Permutation([[1, 2], [0, 1]])
    # (0 1) first, then (1 2): 0->1->2, 1->0, 2->1
    assert p.array_form == [2, 0, 1]
    # (1 2) first, then (0 1): 0->1, 1->2, 2->1->0
    assert q.array_form == [1, 2, 0]
    assert p != q


def test_matches_product_of_individual_cycles():
    cycles = [[0, 2, 1], [1, 3], [3, 0, 2]]
    p = Permutation(cycles)
    expected = Permutation(list(range(4)))
    for c in cycles:
        expected = expected * Permutation([c], size=4)
    assert p.array_form == expected.array_form


def test_matches_cycle_composition():
    p = Permutation([[1, 2], [2, 3]])
    assert p == Permutation(Cycle(1, 2)(2, 3))
    assert p.array_form == Cycle(1, 2)(2, 3).list()


def test_cycle_repeated_to_its_order_is_identity():
    p = Permutation([[0, 1, 2], [0, 1, 2], [0, 1, 2]])
    assert p.array_form == [0, 1, 2]
    assert p.is_Identity


def test_singleton_then_overlapping_cycle():
    p = Permutation([[1], [1, 2]])
    assert p.array_form == [0, 2, 1]


def test_non_disjoint_cycles_with_size_keyword():
    p = Permutation([[0, 1], [0, 1]], size=4)
    assert p.size == 4
    assert p.array_form == [0, 1, 2, 3]
    q = Permutation([[0, 1], [0, 2]], size=5)
    assert q.array_form == [1, 2, 0, 3, 4]


def test_mixed_disjoint_and_repeated_cycles():
    p = Permutation([[0, 1], [2, 3], [0, 1]])
    assert p.array_form == [0, 1, 3, 2]
    assert p == Permutation(2, 3)


def test_result_is_valid_permutation_and_callable():
    p = Permutation([[0, 3], [3, 1], [1, 4], [4, 0]])
    assert sorted(p.array_form) == list(range(p.size))
    assert [p(i) for i in range(p.size)] == p.array_form


def test_array_form_with_repeats_still_rejected():
    raises(ValueError, lambda: Permutation([1, 1, 0]))
    raises(ValueError, lambda: Permutation([0, 2, 2, 1]))


def test_inverse_of_non_disjoint_product():
    p = Permutation([[0, 1], [0, 2]])
    assert p * ~p == Permutation(list(range(3)))
    assert (~p).array_form == [2, 0, 1]
