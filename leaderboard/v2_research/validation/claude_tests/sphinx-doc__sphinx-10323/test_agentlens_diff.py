from io import StringIO

from docutils import nodes

from sphinx.config import Config
from sphinx.directives.code import LiteralIncludeReader
from sphinx.testing.path import path as sphinx_path

DUMMY_CONFIG = Config({}, {})

POM_XML = """<?xml version="1.0" encoding="UTF-8"?>
<project>
  <build>
    <plugins>
      <plugin>
        <groupId>org.apache.maven.plugins</groupId>
        <artifactId>maven-compiler-plugin</artifactId>
        <version>3.8.0</version>
        <configuration>
          <source>1.8</source>
          <target>1.8</target>
          <debug>true</debug>
          <encoding>UTF-8</encoding>
        </configuration>
      </plugin>
      <plugin>
        <groupId>com.github.ekryd.sortpom</groupId>
        <artifactId>sortpom-maven-plugin</artifactId>
        <version>2.15.0</version>
        <configuration>
          <verifyFailOn>strict</verifyFailOn>
        </configuration>
      </plugin>
    </plugins>
  </build>
</project>
"""

PY_SOURCE = (
    "# comment\n"
    "class Foo:\n"
    "    def bar(self):\n"
    "        return 1\n"
    "\n"
    "    def baz(self):\n"
    "        pass\n"
)

INDEX_RST = """Code examples
=============

.. literalinclude:: pom.xml
   :language: xml
   :start-at: <groupId>com.github.ekryd.sortpom</groupId>
   :end-before: </plugin>
   :prepend: <plugin>
   :append: </plugin>
   :dedent: 6
"""

DEDENTED_PLUGIN = (
    "<plugin>\n"
    "  <groupId>com.github.ekryd.sortpom</groupId>\n"
    "  <artifactId>sortpom-maven-plugin</artifactId>\n"
    "  <version>2.15.0</version>\n"
    "  <configuration>\n"
    "    <verifyFailOn>strict</verifyFailOn>\n"
    "  </configuration>\n"
    "</plugin>\n"
)


def _write(directory, name, text):
    target = directory / name
    with open(str(target), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return str(target)


def _read(filename, options):
    reader = LiteralIncludeReader(filename, options, DUMMY_CONFIG)
    content, _ = reader.read()
    return content


def test_prepend_is_not_dedented(tmp_path):
    filename = _write(tmp_path, "src.py", PY_SOURCE)
    content = _read(filename, {"lines": "3-4", "dedent": 2,
                               "prepend": "class Foo:"})
    assert content == ("class Foo:\n"
                       "  def bar(self):\n"
                       "      return 1\n")


def test_append_is_not_dedented(tmp_path):
    filename = _write(tmp_path, "src.py", PY_SOURCE)
    content = _read(filename, {"lines": "6-7", "dedent": 4,
                               "append": "# end"})
    assert content == ("def baz(self):\n"
                       "    pass\n"
                       "# end\n")


def test_prepend_and_append_are_not_dedented(tmp_path):
    filename = _write(tmp_path, "src.py", PY_SOURCE)
    content = _read(filename, {"lines": "3-4", "dedent": 4,
                               "prepend": "class Foo:",
                               "append": "# comment"})
    assert content == ("class Foo:\n"
                       "def bar(self):\n"
                       "    return 1\n"
                       "# comment\n")


def test_prepend_leading_whitespace_preserved_with_dedent(tmp_path):
    filename = _write(tmp_path, "src.py", PY_SOURCE)
    content = _read(filename, {"lines": "3-4", "dedent": 2,
                               "prepend": "  # header"})
    assert content == ("  # header\n"
                       "  def bar(self):\n"
                       "      return 1\n")


def test_issue_example_indented_prepend_with_dedent(tmp_path):
    filename = _write(tmp_path, "pom.xml", POM_XML)
    content = _read(filename, {
        "start-at": "<groupId>com.github.ekryd.sortpom</groupId>",
        "end-at": "</plugin>",
        "dedent": 4,
        "prepend": "  <plugin>",
    })
    assert content == ("  <plugin>\n"
                       "    <groupId>com.github.ekryd.sortpom</groupId>\n"
                       "    <artifactId>sortpom-maven-plugin</artifactId>\n"
                       "    <version>2.15.0</version>\n"
                       "    <configuration>\n"
                       "      <verifyFailOn>strict</verifyFailOn>\n"
                       "    </configuration>\n"
                       "  </plugin>\n")


def test_issue_example_dedent_with_prepend_and_append(tmp_path):
    filename = _write(tmp_path, "pom.xml", POM_XML)
    content = _read(filename, {
        "start-at": "<groupId>com.github.ekryd.sortpom</groupId>",
        "end-before": "</plugin>",
        "dedent": 6,
        "prepend": "<plugin>",
        "append": "</plugin>",
    })
    assert content == DEDENTED_PLUGIN


def test_auto_dedent_with_prepend(tmp_path):
    filename = _write(tmp_path, "src.py", PY_SOURCE)
    content = _read(filename, {"lines": "6-7", "dedent": None,
                               "prepend": "class Foo:"})
    assert content == ("class Foo:\n"
                       "def baz(self):\n"
                       "    pass\n")


def test_dedent_without_prepend_or_append_unchanged(tmp_path):
    filename = _write(tmp_path, "src.py", PY_SOURCE)
    content = _read(filename, {"lines": "3-4", "dedent": 4})
    assert content == ("def bar(self):\n"
                       "    return 1\n")


def test_prepend_and_append_without_dedent_unchanged(tmp_path):
    filename = _write(tmp_path, "src.py", PY_SOURCE)
    content = _read(filename, {"lines": "3-4", "prepend": "class Foo:",
                               "append": "# end"})
    assert content == ("class Foo:\n"
                       "    def bar(self):\n"
                       "        return 1\n"
                       "# end\n")


def _build(make_app, tmp_path):
    _write(tmp_path, "conf.py", "")
    _write(tmp_path, "pom.xml", POM_XML)
    _write(tmp_path, "index.rst", INDEX_RST)
    warning = StringIO()
    app = make_app("dummy", srcdir=sphinx_path(str(tmp_path)),
                   warning=warning)
    app.build()
    return app, warning


def test_build_literalinclude_dedent_with_prepend_and_append(make_app, tmp_path):
    app, _ = _build(make_app, tmp_path)
    doctree = app.env.get_doctree("index")
    blocks = [n for n in doctree.traverse(nodes.literal_block)]
    assert len(blocks) == 1
    assert blocks[0].astext().rstrip("\n") == DEDENTED_PLUGIN.rstrip("\n")


def test_build_literalinclude_dedent_with_prepend_no_warning(make_app, tmp_path):
    _, warning = _build(make_app, tmp_path)
    index_warnings = [line for line in warning.getvalue().splitlines()
                      if "index.rst" in line and "WARNING" in line]
    assert index_warnings == []
