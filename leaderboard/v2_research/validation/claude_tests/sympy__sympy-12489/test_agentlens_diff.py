from sympy.combinatorics.permutations import Cycle, Permutation


class MyPerm(Permutation):
    """A trivial subclass adding one extra method."""

    def tag(self):
        return 'mine'


def test_subclass_construction_from_array_form():
    p = MyPerm([1, 2, 0])
    assert type(p) is MyPerm
    assert p.array_form == [1, 2, 0]
    assert p.tag() == 'mine'


def test_subclass_construction_from_other_forms():
    cases = [
        (MyPerm(), []),
        (MyPerm(1, 2), [0, 2, 1]),
        (MyPerm([[0, 1], [2, 3]]), [1, 0, 3, 2]),
        (MyPerm(3), [0, 1, 2, 3]),
        (MyPerm(Cycle(0, 1)), [1, 0]),
        (MyPerm([1, 0], size=4), [1, 0, 2, 3]),
    ]
    for perm, array_form in cases:
        assert type(perm) is MyPerm
        assert perm.array_form == array_form


def test_subclass_construction_from_subclass_instance():
    p = MyPerm([1, 0, 2])
    same = MyPerm(p)
    assert type(same) is MyPerm
    assert same.array_form == [1, 0, 2]
    bigger = MyPerm(p, size=5)
    assert type(bigger) is MyPerm
    assert bigger.size == 5
    assert bigger.array_form == [1, 0, 2, 3, 4]


def test_group_operations_return_subclass():
    p = MyPerm([1, 2, 3, 0])
    q = MyPerm([0, 2, 1, 3])
    results = [
        p * q,
        ~p,
        p ** 2,
        p ** -1,
        p ^ q,
        p.commutator(q),
        p.mul_inv(q),
    ]
    for r in results:
        assert type(r) is MyPerm


def test_group_operation_values_match_base_class():
    pa, qa = [1, 2, 3, 0], [0, 2, 1, 3]
    p, q = MyPerm(pa), MyPerm(qa)
    bp, bq = Permutation(pa), Permutation(qa)
    assert (p * q).array_form == (bp * bq).array_form
    assert (~p).array_form == (~bp).array_form
    assert (p ** 3).array_form == (bp ** 3).array_form
    assert (p ^ q).array_form == (bp ^ bq).array_form
    assert p.commutator(q).array_form == bp.commutator(bq).array_form
    assert p.mul_inv(q).array_form == bp.mul_inv(bq).array_form


def test_alternate_constructors_return_subclass():
    results = [
        MyPerm.random(5),
        MyPerm.unrank_lex(4, 5),
        MyPerm.unrank_nonlex(4, 5),
        MyPerm.unrank_trotterjohnson(4, 5),
        MyPerm.from_inversion_vector([3, 2, 1, 0, 0]),
        MyPerm.josephus(4, 6, 1),
    ]
    for r in results:
        assert type(r) is MyPerm
    assert MyPerm.unrank_lex(4, 5).array_form == \
        Permutation.unrank_lex(4, 5).array_form
    assert MyPerm.josephus(4, 6, 1).array_form == [3, 1, 0, 2, 5, 4]
    assert MyPerm.from_inversion_vector([3, 2, 1, 0, 0]).array_form == \
        Permutation.from_inversion_vector([3, 2, 1, 0, 0]).array_form


def test_successor_methods_return_subclass():
    p = MyPerm([0, 1, 2, 3])
    bp = Permutation([0, 1, 2, 3])
    # the identity is the last permutation in non-lexicographic order,
    # so use a different starting point for next_nonlex
    pn = MyPerm([1, 0, 2, 3])
    bpn = Permutation([1, 0, 2, 3])
    pairs = [
        (p.next_lex(), bp.next_lex()),
        (pn.next_nonlex(), bpn.next_nonlex()),
        (p.next_trotterjohnson(), bp.next_trotterjohnson()),
        (p + 3, bp + 3),
        (MyPerm([1, 0, 3, 2]) - 1, Permutation([1, 0, 3, 2]) - 1),
    ]
    for sub, base in pairs:
        assert type(sub) is MyPerm
        assert sub.array_form == base.array_form


def test_rmul_with_af_returns_subclass():
    p = MyPerm([1, 2, 0])
    q = MyPerm([0, 2, 1])
    r = MyPerm.rmul_with_af(p, q)
    assert type(r) is MyPerm
    assert r.array_form == Permutation.rmul_with_af(
        Permutation([1, 2, 0]), Permutation([0, 2, 1])).array_form


def test_list_times_subclass_instance_returns_subclass():
    p = MyPerm([1, 2, 0])
    r = [1, 0, 2] * p
    assert type(r) is MyPerm
    assert r.array_form == (Permutation([1, 0, 2]) * Permutation([1, 2, 0])).array_form


def test_subclass_methods_available_on_derived_results():
    p = MyPerm([2, 0, 1])
    q = MyPerm([1, 0, 2])
    for r in (p * q, ~p, p ** 2, MyPerm.random(3), p.next_lex()):
        assert r.tag() == 'mine'


def test_left_operand_determines_product_type():
    p = MyPerm([1, 2, 3, 0])
    q = Permutation([1, 2, 3, 0])
    assert type(p * q) is MyPerm
    assert type(q * p) is Permutation
    assert (p * q).array_form == (q * q).array_form


def test_base_class_results_remain_base_class():
    p = Permutation([1, 2, 3, 0])
    q = Permutation([0, 2, 1, 3])
    results = [
        Permutation(), Permutation(1, 2), Permutation(3),
        Permutation(Cycle(0, 1)), p * q, ~p, p ** 2, p ^ q,
        p.commutator(q), p.next_lex(), p + 1,
        Permutation.random(4), Permutation.unrank_lex(4, 3),
        Permutation.josephus(3, 5),
    ]
    for r in results:
        assert type(r) is Permutation
