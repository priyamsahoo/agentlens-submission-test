"""Tests for de-duplication of message locations in the gettext builder."""

import re

from sphinx.builders.gettext import Catalog, MsgOrigin
from sphinx.testing.path import path


def _messages(catalog):
    return {msg.text: msg for msg in catalog}


def _assert_unique(locations):
    assert len(locations) == len(set(locations))


def test_same_origin_twice_yields_single_location():
    catalog = Catalog()
    catalog.add('hello', MsgOrigin('/path/to/filename', 1))
    catalog.add('hello', MsgOrigin('/path/to/filename', 1))

    (msg,) = list(catalog)
    assert msg.text == 'hello'
    assert list(msg.locations) == [('/path/to/filename', 1)]


def test_many_identical_origins_collapse():
    catalog = Catalog()
    for _ in range(5):
        catalog.add('Type', MsgOrigin('/manual/modeling/hair.rst', 0))

    (msg,) = list(catalog)
    assert list(msg.locations) == [('/manual/modeling/hair.rst', 0)]


def test_different_lines_same_file_are_kept():
    catalog = Catalog()
    catalog.add('hello', MsgOrigin('/path/to/filename', 1))
    catalog.add('hello', MsgOrigin('/path/to/filename', 2))
    catalog.add('hello', MsgOrigin('/path/to/filename', 2))

    (msg,) = list(catalog)
    _assert_unique(msg.locations)
    assert set(msg.locations) == {('/path/to/filename', 1),
                                  ('/path/to/filename', 2)}


def test_different_files_same_line_are_kept():
    catalog = Catalog()
    catalog.add('hello', MsgOrigin('/path/to/a', 3))
    catalog.add('hello', MsgOrigin('/path/to/b', 3))
    catalog.add('hello', MsgOrigin('/path/to/a', 3))

    (msg,) = list(catalog)
    _assert_unique(msg.locations)
    assert set(msg.locations) == {('/path/to/a', 3), ('/path/to/b', 3)}


def test_mixed_duplicates_example():
    catalog = Catalog()
    catalog.add('hello', MsgOrigin('/path/to/filename', 1))
    catalog.add('hello', MsgOrigin('/path/to/filename', 1))
    catalog.add('hello', MsgOrigin('/path/to/filename', 2))
    catalog.add('hello', MsgOrigin('/path/to/yetanother', 1))
    catalog.add('world', MsgOrigin('/path/to/filename', 1))

    messages = list(catalog)
    assert len(messages) == 2
    msg1, msg2 = messages
    assert msg1.text == 'hello'
    assert msg1.locations == [('/path/to/filename', 1),
                              ('/path/to/filename', 2),
                              ('/path/to/yetanother', 1)]
    assert msg2.text == 'world'
    assert msg2.locations == [('/path/to/filename', 1)]


def test_interleaved_duplicates():
    catalog = Catalog()
    catalog.add('hello', MsgOrigin('/a', 1))
    catalog.add('hello', MsgOrigin('/b', 1))
    catalog.add('hello', MsgOrigin('/a', 1))
    catalog.add('hello', MsgOrigin('/b', 1))

    (msg,) = list(catalog)
    assert len(msg.locations) == 2
    assert set(msg.locations) == {('/a', 1), ('/b', 1)}


def test_duplicates_in_one_message_do_not_affect_other():
    catalog = Catalog()
    catalog.add('hello', MsgOrigin('/doc', 5))
    catalog.add('hello', MsgOrigin('/doc', 5))
    catalog.add('world', MsgOrigin('/doc', 5))
    catalog.add('world', MsgOrigin('/other', 7))

    messages = _messages(catalog)
    assert set(messages) == {'hello', 'world'}
    assert list(messages['hello'].locations) == [('/doc', 5)]
    _assert_unique(messages['world'].locations)
    assert set(messages['world'].locations) == {('/doc', 5), ('/other', 7)}


def test_message_order_preserved_by_first_occurrence():
    catalog = Catalog()
    catalog.add('zeta', MsgOrigin('/doc', 1))
    catalog.add('alpha', MsgOrigin('/doc', 2))
    catalog.add('zeta', MsgOrigin('/doc', 1))
    catalog.add('mid', MsgOrigin('/doc', 3))

    assert [msg.text for msg in catalog] == ['zeta', 'alpha', 'mid']


def test_iterating_twice_is_stable():
    catalog = Catalog()
    catalog.add('hello', MsgOrigin('/doc', 1))
    catalog.add('hello', MsgOrigin('/doc', 1))
    catalog.add('hello', MsgOrigin('/doc', 4))

    first = [(m.text, sorted(m.locations)) for m in catalog]
    second = [(m.text, sorted(m.locations)) for m in catalog]
    assert first == second
    assert first == [('hello', [('/doc', 1), ('/doc', 4)])]


def test_single_location_unchanged():
    catalog = Catalog()
    catalog.add('only', MsgOrigin('/doc', 9))

    (msg,) = list(catalog)
    assert list(msg.locations) == [('/doc', 9)]


def test_gettext_build_has_no_duplicate_locations(make_app, tmp_path):
    srcdir = path(str(tmp_path / 'src'))
    srcdir.makedirs()
    (srcdir / 'conf.py').write_text('')
    (srcdir / 'index.rst').write_text(
        'Title\n'
        '=====\n'
        '\n'
        '====  ====  ====\n'
        'Type  Type  Type\n'
        '====  ====  ====\n'
        '\n'
        '+------+------+\n'
        '| Type | Type |\n'
        '+------+------+\n'
        '\n'
        'Type\n'
    )
    app = make_app('gettext', srcdir=srcdir)
    app.builder.build_all()

    pot_files = list(path(app.outdir).listdir())
    pot_text = ''
    for name in pot_files:
        if name.endswith('.pot'):
            pot_text += (path(app.outdir) / name).read_text()

    blocks = pot_text.split('\n\n')
    type_blocks = [b for b in blocks if re.search(r'^msgid "Type"$', b, re.M)]
    assert len(type_blocks) == 1
    locations = [line for line in type_blocks[0].splitlines()
                 if line.startswith('#: ')]
    assert locations
    assert len(locations) == len(set(locations))
