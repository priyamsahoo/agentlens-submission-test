"""Tests for rst_prolog with documents whose first heading contains a role."""

import os
import re

import pytest
from docutils import nodes
from docutils.statemachine import StringList

from sphinx.util.rst import prepend_prolog

try:
    from sphinx.testing.path import path as _sphinx_path
except ImportError:  # pragma: no cover
    _sphinx_path = None


PROLOG = '.. |psf| replace:: Python Software Foundation\n'

INDEX_RST = (
    'Welcome\n'
    '=======\n'
    '\n'
    '.. toctree::\n'
    '\n'
    '   mypackage\n'
)

MYPACKAGE_RST = (
    ':mod:`mypackage2`\n'
    '=================\n'
    '\n'
    'Content\n'
    '\n'
    'Subheading\n'
    '----------\n'
)


def _findall(node, cls):
    if hasattr(node, 'findall'):
        return list(node.findall(cls))
    return list(node.traverse(cls))


def _top_sections(doctree):
    return [child for child in doctree.children if isinstance(child, nodes.section)]


@pytest.fixture()
def build_project(make_app, tmp_path):
    def _build(docs, prolog=PROLOG, buildername='html'):
        srcdir = tmp_path / 'src'
        srcdir.mkdir()
        conf = ''
        if prolog is not None:
            conf = 'rst_prolog = %r\n' % prolog
        (srcdir / 'conf.py').write_text(conf, encoding='utf-8')
        for name, text in docs.items():
            (srcdir / (name + '.rst')).write_text(text, encoding='utf-8')
        if _sphinx_path is not None:
            srcdir_arg = _sphinx_path(str(srcdir))
        else:  # pragma: no cover
            srcdir_arg = srcdir
        app = make_app(buildername, srcdir=srcdir_arg)
        app.build()
        return app

    yield _build


def _read_output(app, filename):
    with open(os.path.join(str(app.outdir), filename), encoding='utf-8') as f:
        return f.read()


def test_role_heading_title_kept_with_rst_prolog(build_project):
    app = build_project({'index': INDEX_RST, 'mypackage': MYPACKAGE_RST})
    assert app.env.titles['mypackage'].astext() == 'mypackage2'


def test_role_heading_is_a_section_with_rst_prolog(build_project):
    app = build_project({'index': INDEX_RST, 'mypackage': MYPACKAGE_RST})
    doctree = app.env.get_doctree('mypackage')
    sections = _top_sections(doctree)
    assert len(sections) == 1
    section = sections[0]
    assert section[0].astext() == 'mypackage2'
    subsections = [c for c in section.children if isinstance(c, nodes.section)]
    assert len(subsections) == 1
    assert subsections[0][0].astext() == 'Subheading'


def test_role_heading_in_toctree_html(build_project):
    app = build_project({'index': INDEX_RST, 'mypackage': MYPACKAGE_RST})
    index_html = _read_output(app, 'index.html')
    assert 'mypackage2' in index_html
    page_html = _read_output(app, 'mypackage.html')
    headings = re.findall(r'<h1[^>]*>(.*?)</h1>', page_html, re.DOTALL)
    assert any('mypackage2' in heading for heading in headings)


def test_role_heading_in_toc_of_env(build_project):
    app = build_project({'index': INDEX_RST, 'mypackage': MYPACKAGE_RST})
    toc_text = app.env.tocs['mypackage'].astext()
    assert 'mypackage2' in toc_text
    assert 'Subheading' in toc_text


def test_prolog_substitution_still_applied(build_project):
    doc = (
        ':mod:`mypackage2`\n'
        '=================\n'
        '\n'
        'Made by |psf|.\n'
    )
    app = build_project({'index': INDEX_RST, 'mypackage': doc})
    doctree = app.env.get_doctree('mypackage')
    assert 'Python Software Foundation' in doctree.astext()
    assert app.env.titles['mypackage'].astext() == 'mypackage2'


def test_other_role_in_heading_with_rst_prolog(build_project):
    doc = (
        ':py:class:`Foo`\n'
        '---------------\n'
        '\n'
        'Content\n'
    )
    app = build_project({'index': INDEX_RST.replace('mypackage', 'other'),
                         'other': doc})
    assert app.env.titles['other'].astext() == 'Foo'
    sections = _top_sections(app.env.get_doctree('other'))
    assert len(sections) == 1


def test_docinfo_then_role_heading_with_rst_prolog(build_project):
    doc = (
        ':author: me\n'
        '\n'
        ':mod:`mypackage2`\n'
        '=================\n'
        '\n'
        'Content\n'
    )
    app = build_project({'index': INDEX_RST, 'mypackage': doc})
    assert app.env.titles['mypackage'].astext() == 'mypackage2'
    assert app.env.metadata['mypackage'].get('author') == 'me'


def test_plain_heading_with_rst_prolog_unchanged(build_project):
    doc = (
        'mypackage2\n'
        '==========\n'
        '\n'
        'Content\n'
    )
    app = build_project({'index': INDEX_RST, 'mypackage': doc})
    assert app.env.titles['mypackage'].astext() == 'mypackage2'


def _lines(content):
    return [line for line in content]


def test_prepend_prolog_keeps_role_heading_with_underline():
    prolog = 'this is rst_prolog\nhello reST!'
    content = StringList([':mod:`foo`', '-' * 10, '', 'hello'], 'dummy.rst')
    prepend_prolog(content, prolog)
    lines = _lines(content)
    idx = lines.index(':mod:`foo`')
    assert lines[idx + 1] == '-' * 10
    assert lines.index('this is rst_prolog') < idx
    assert lines.index('hello reST!') < idx
    # the prolog must be separated from the heading by a blank line
    assert lines[idx - 1].strip() == ''
    # original document lines keep their source info
    assert content.info(idx) == ('dummy.rst', 0)
    assert content.info(idx + 1) == ('dummy.rst', 1)


def test_prepend_prolog_with_trailing_newline_keeps_heading():
    prolog = 'this is rst_prolog\nhello reST!\n'
    content = StringList([':mod:`foo`', '-' * 10, '', 'hello'], 'dummy.rst')
    prepend_prolog(content, prolog)
    lines = _lines(content)
    idx = lines.index(':mod:`foo`')
    assert lines[idx + 1] == '-' * 10
    assert lines.index('hello reST!') < idx
    assert lines[-1] == 'hello'


def test_prepend_prolog_docinfo_before_prolog_and_role_heading_after():
    prolog = 'this is rst_prolog\nhello reST!'
    content = StringList([':title: test of SphinxFileInput',
                          ':author: Sphinx team',
                          '',
                          ':mod:`foo`',
                          '----------',
                          '',
                          'hello'],
                         'dummy.rst')
    prepend_prolog(content, prolog)
    lines = _lines(content)
    title_idx = lines.index(':title: test of SphinxFileInput')
    author_idx = lines.index(':author: Sphinx team')
    prolog_idx = lines.index('this is rst_prolog')
    heading_idx = lines.index(':mod:`foo`')
    assert title_idx < author_idx < prolog_idx < heading_idx
    assert lines[heading_idx + 1] == '----------'
