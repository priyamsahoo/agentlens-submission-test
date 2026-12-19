"""Tests for referencing generated documents (genindex, modindex, search)
from a toctree."""

import os
from io import StringIO

import pytest

from sphinx import addnodes
from sphinx.testing.path import path

INDICES_TOCTREE = """\
.. toctree::
   :maxdepth: 1
   :caption: Indices and tables

   genindex
   modindex
   search
"""

FOO_RST = """\
foo
===

Some text.
"""

BAR_RST = """\
bar
===

Other text.
"""


def _write_project(tmp_path, files):
    srcdir = tmp_path / 'src'
    srcdir.mkdir()
    files = dict(files)
    files.setdefault('conf.py', '')
    for name, content in files.items():
        target = srcdir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding='utf-8')
    return path(str(srcdir))


def _build(make_app, tmp_path, files, buildername='html', **kwargs):
    srcdir = _write_project(tmp_path, files)
    warning = StringIO()
    app = make_app(buildername, srcdir=srcdir, status=StringIO(),
                   warning=warning, **kwargs)
    app.build()
    return app, warning.getvalue()


def _index(body):
    return 'Project\n=======\n\n' + body


def _toctree_entries(app, docname='index'):
    doctree = app.env.get_doctree(docname)
    finder = getattr(doctree, 'findall', None) or doctree.traverse
    return [[tuple(entry) for entry in node['entries']]
            for node in finder(addnodes.toctree)]


def _read_output(app, filename):
    with open(os.path.join(str(app.outdir), filename), encoding='utf-8') as f:
        return f.read()


def _toctree_html(html, occurrence=0):
    start = -1
    for _ in range(occurrence + 1):
        start = html.index('toctree-wrapper', start + 1)
    end = html.index('</div>', start)
    return html[start:end]


def _assert_no_generated_doc_warnings(warnings):
    assert 'genindex' not in warnings
    assert 'modindex' not in warnings
    assert "'search'" not in warnings


def test_no_warnings_for_generated_documents(make_app, tmp_path):
    _, warnings = _build(make_app, tmp_path, {'index.rst': _index(INDICES_TOCTREE)})
    _assert_no_generated_doc_warnings(warnings)


def test_toctree_entries_keep_generated_documents(make_app, tmp_path):
    app, _ = _build(make_app, tmp_path, {'index.rst': _index(INDICES_TOCTREE)})
    assert _toctree_entries(app) == [
        [(None, 'genindex'), (None, 'modindex'), (None, 'search')],
    ]


def test_html_toctree_links_to_generated_pages(make_app, tmp_path):
    app, _ = _build(make_app, tmp_path, {'index.rst': _index(INDICES_TOCTREE)})
    toctree = _toctree_html(_read_output(app, 'index.html'))
    assert 'href="genindex.html"' in toctree
    assert 'href="py-modindex.html"' in toctree
    assert 'href="search.html"' in toctree


def test_explicit_titles_for_generated_documents(make_app, tmp_path):
    body = (".. toctree::\n\n"
            "   Full index <genindex>\n"
            "   Find things <search>\n")
    app, warnings = _build(make_app, tmp_path, {'index.rst': _index(body)})
    _assert_no_generated_doc_warnings(warnings)
    assert _toctree_entries(app) == [
        [('Full index', 'genindex'), ('Find things', 'search')],
    ]
    toctree = _toctree_html(_read_output(app, 'index.html'))
    assert 'Full index' in toctree
    assert 'Find things' in toctree
    assert 'href="genindex.html"' in toctree
    assert 'href="search.html"' in toctree


def test_glob_does_not_include_generated_documents(make_app, tmp_path):
    body = ".. toctree::\n   :glob:\n\n   *\n"
    app, warnings = _build(make_app, tmp_path, {
        'index.rst': _index(body), 'foo.rst': FOO_RST, 'bar.rst': BAR_RST,
    })
    _assert_no_generated_doc_warnings(warnings)
    assert _toctree_entries(app) == [[(None, 'bar'), (None, 'foo')]]


def test_glob_combined_with_explicit_generated_document(make_app, tmp_path):
    body = ".. toctree::\n   :glob:\n\n   *\n   genindex\n"
    app, warnings = _build(make_app, tmp_path, {
        'index.rst': _index(body), 'foo.rst': FOO_RST, 'bar.rst': BAR_RST,
    })
    _assert_no_generated_doc_warnings(warnings)
    assert _toctree_entries(app) == [
        [(None, 'bar'), (None, 'foo'), (None, 'genindex')],
    ]


def test_real_and_generated_documents_in_same_toctree(make_app, tmp_path):
    body = ".. toctree::\n\n   foo\n   genindex\n   search\n"
    app, warnings = _build(make_app, tmp_path, {
        'index.rst': _index(body), 'foo.rst': FOO_RST,
    })
    _assert_no_generated_doc_warnings(warnings)
    assert _toctree_entries(app) == [
        [(None, 'foo'), (None, 'genindex'), (None, 'search')],
    ]
    toctree = _toctree_html(_read_output(app, 'index.html'))
    assert 'href="foo.html"' in toctree
    assert 'href="genindex.html"' in toctree
    assert 'href="search.html"' in toctree


def test_missing_document_is_still_reported(make_app, tmp_path):
    body = ".. toctree::\n\n   genindex\n   doesnotexist\n"
    _, warnings = _build(make_app, tmp_path, {'index.rst': _index(body)})
    assert 'doesnotexist' in warnings
    assert 'genindex' not in warnings


def test_numbered_toctree_with_numfig(make_app, tmp_path):
    foo = FOO_RST + (
        "\n.. table:: A caption\n\n"
        "   = =\n"
        "   a b\n"
        "   = =\n"
    )
    body = (".. toctree::\n   :numbered:\n\n   foo\n\n" + INDICES_TOCTREE)
    app, warnings = _build(make_app, tmp_path,
                           {'index.rst': _index(body), 'foo.rst': foo},
                           confoverrides={'numfig': True})
    _assert_no_generated_doc_warnings(warnings)
    html = _read_output(app, 'index.html')
    assert 'href="genindex.html"' in _toctree_html(html, occurrence=1)
    assert os.path.exists(os.path.join(str(app.outdir), 'foo.html'))


def test_global_toctree_on_other_pages_links_generated_documents(make_app, tmp_path):
    body = ".. toctree::\n\n   foo\n\n" + INDICES_TOCTREE
    app, warnings = _build(make_app, tmp_path, {
        'conf.py': "html_sidebars = {'**': ['globaltoc.html']}\n",
        'index.rst': _index(body), 'foo.rst': FOO_RST,
    })
    _assert_no_generated_doc_warnings(warnings)
    foo_html = _read_output(app, 'foo.html')
    assert 'py-modindex.html' in foo_html


def test_hidden_toctree_with_generated_documents(make_app, tmp_path):
    body = ".. toctree::\n   :hidden:\n\n   genindex\n   modindex\n   search\n"
    app, warnings = _build(make_app, tmp_path, {'index.rst': _index(body)})
    _assert_no_generated_doc_warnings(warnings)
    assert _toctree_entries(app) == [
        [(None, 'genindex'), (None, 'modindex'), (None, 'search')],
    ]
