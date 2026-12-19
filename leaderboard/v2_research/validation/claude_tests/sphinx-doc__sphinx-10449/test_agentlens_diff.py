"""Tests for autodoc_typehints = "description" not adding a return type to classes."""

import importlib
import os
import sys

import pytest


SQUARE_SOURCE = '''
class Square:
    """A class representing a square figure."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
'''


def _build(app, modname, source, rst):
    srcdir = str(app.srcdir)
    with open(os.path.join(srcdir, modname + '.py'), 'w', encoding='utf8') as f:
        f.write(source)
    with open(os.path.join(srcdir, 'index.rst'), 'w', encoding='utf8') as f:
        f.write(rst)
    importlib.invalidate_caches()
    sys.path.insert(0, srcdir)
    try:
        app.build()
    finally:
        try:
            sys.path.remove(srcdir)
        except ValueError:
            pass
        sys.modules.pop(modname, None)
    with open(os.path.join(str(app.outdir), 'index.txt'), encoding='utf8') as f:
        return f.read()


@pytest.mark.sphinx('text', testroot='ext-autodoc', srcdir='agentlens_diff_issue',
                    confoverrides={'autodoc_typehints': 'description'})
def test_issue_example_class_has_no_return_type(app):
    content = _build(app, 'agentlens_mod_issue', SQUARE_SOURCE,
                     '.. autoclass:: agentlens_mod_issue.Square\n'
                     '   :members:\n')
    assert 'Square' in content
    assert 'A class representing a square figure.' in content
    assert 'Return type' not in content


@pytest.mark.sphinx('text', testroot='ext-autodoc', srcdir='agentlens_diff_params',
                    confoverrides={'autodoc_typehints': 'description'})
def test_class_parameters_still_described(app):
    content = _build(app, 'agentlens_mod_params', SQUARE_SOURCE,
                     '.. autoclass:: agentlens_mod_params.Square\n')
    assert 'Parameters' in content
    assert 'width' in content
    assert 'height' in content
    assert 'int' in content
    assert 'Return type' not in content


@pytest.mark.sphinx('text', testroot='ext-autodoc', srcdir='agentlens_diff_noargs',
                    confoverrides={'autodoc_typehints': 'description'})
def test_class_init_without_params_has_no_return_type(app):
    source = (
        'class Empty:\n'
        '    """An empty class."""\n'
        '\n'
        '    def __init__(self) -> None:\n'
        '        pass\n'
    )
    content = _build(app, 'agentlens_mod_noargs', source,
                     '.. autoclass:: agentlens_mod_noargs.Empty\n')
    assert 'An empty class.' in content
    assert 'Return type' not in content


@pytest.mark.sphinx('text', testroot='ext-autodoc', srcdir='agentlens_diff_func_none',
                    confoverrides={'autodoc_typehints': 'description'})
def test_function_returning_none_keeps_return_type(app):
    source = (
        'def func(x: int) -> None:\n'
        '    """Do something."""\n'
    )
    content = _build(app, 'agentlens_mod_func_none', source,
                     '.. autofunction:: agentlens_mod_func_none.func\n')
    assert 'Do something.' in content
    assert 'Return type' in content
    assert 'None' in content


@pytest.mark.sphinx('text', testroot='ext-autodoc', srcdir='agentlens_diff_func_int',
                    confoverrides={'autodoc_typehints': 'description'})
def test_function_returning_int_keeps_return_type(app):
    source = (
        'def compute(x: int, y: int) -> int:\n'
        '    """Compute a value."""\n'
        '    return x + y\n'
    )
    content = _build(app, 'agentlens_mod_func_int', source,
                     '.. autofunction:: agentlens_mod_func_int.compute\n')
    assert 'Compute a value.' in content
    assert 'Parameters' in content
    assert 'Return type' in content


@pytest.mark.sphinx('text', testroot='ext-autodoc', srcdir='agentlens_diff_method',
                    confoverrides={'autodoc_typehints': 'description'})
def test_method_return_type_kept_but_class_has_none(app):
    source = SQUARE_SOURCE + (
        '\n'
        '    def area(self) -> int:\n'
        '        """Return the area."""\n'
        '        return self.width * self.height\n'
    )
    content = _build(app, 'agentlens_mod_method', source,
                     '.. autoclass:: agentlens_mod_method.Square\n'
                     '   :members:\n')
    assert 'Return the area.' in content
    # only the method gets a return type, not the class itself
    assert content.count('Return type') == 1
    class_part = content.split('area(')[0]
    assert 'Return type' not in class_part


@pytest.mark.sphinx('text', testroot='ext-autodoc', srcdir='agentlens_diff_documented_init',
                    confoverrides={'autodoc_typehints': 'description'})
def test_class_with_documented_init_has_no_class_return_type(app):
    source = (
        'class Thing:\n'
        '    """Class docstring."""\n'
        '\n'
        '    def __init__(self, x: int) -> None:\n'
        '        """Init docstring.\n'
        '\n'
        '        :param x: Some integer\n'
        '        """\n'
    )
    content = _build(app, 'agentlens_mod_documented_init', source,
                     '.. autoclass:: agentlens_mod_documented_init.Thing\n'
                     '   :special-members: __init__\n')
    assert 'Class docstring.' in content
    assert 'Init docstring.' in content
    class_part = content.split('__init__(')[0]
    assert 'Return type' not in class_part


@pytest.mark.sphinx('text', testroot='ext-autodoc', srcdir='agentlens_diff_content_both',
                    confoverrides={'autodoc_typehints': 'description',
                                   'autoclass_content': 'both'})
def test_autoclass_content_both_has_no_return_type(app):
    source = (
        'class Square:\n'
        '    """A class representing a square figure."""\n'
        '\n'
        '    def __init__(self, width: int, height: int) -> None:\n'
        '        """Create the square."""\n'
        '        self.width = width\n'
        '        self.height = height\n'
    )
    content = _build(app, 'agentlens_mod_content_both', source,
                     '.. autoclass:: agentlens_mod_content_both.Square\n')
    assert 'A class representing a square figure.' in content
    assert 'Create the square.' in content
    assert 'Return type' not in content


@pytest.mark.sphinx('text', testroot='ext-autodoc', srcdir='agentlens_diff_docparams',
                    confoverrides={'autodoc_typehints': 'description',
                                   'autodoc_typehints_description_target':
                                       'documented_params'})
def test_documented_params_target_class_has_no_return_type(app):
    source = (
        'class Square:\n'
        '    """A class representing a square figure.\n'
        '\n'
        '    :param width: the width\n'
        '    :param height: the height\n'
        '    """\n'
        '\n'
        '    def __init__(self, width: int, height: int) -> None:\n'
        '        self.width = width\n'
        '        self.height = height\n'
    )
    content = _build(app, 'agentlens_mod_docparams', source,
                     '.. autoclass:: agentlens_mod_docparams.Square\n')
    assert 'the width' in content
    assert 'Return type' not in content


@pytest.mark.sphinx('text', testroot='ext-autodoc', srcdir='agentlens_diff_documented',
                    confoverrides={'autodoc_typehints': 'description',
                                   'autodoc_typehints_description_target':
                                       'documented'})
def test_documented_target_class_has_no_return_type(app):
    source = (
        'class Square:\n'
        '    """A class representing a square figure.\n'
        '\n'
        '    :param width: the width\n'
        '    """\n'
        '\n'
        '    def __init__(self, width: int, height: int) -> None:\n'
        '        self.width = width\n'
        '        self.height = height\n'
    )
    content = _build(app, 'agentlens_mod_documented', source,
                     '.. autoclass:: agentlens_mod_documented.Square\n')
    assert 'the width' in content
    assert 'Return type' not in content


@pytest.mark.sphinx('text', testroot='ext-autodoc', srcdir='agentlens_diff_signature',
                    confoverrides={'autodoc_typehints': 'signature'})
def test_signature_mode_class_has_no_return_type(app):
    content = _build(app, 'agentlens_mod_signature', SQUARE_SOURCE,
                     '.. autoclass:: agentlens_mod_signature.Square\n')
    assert 'Square' in content
    assert 'Return type' not in content
