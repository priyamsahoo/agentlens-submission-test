from contextlib import redirect_stdout
from io import StringIO

import pytest

from pylint.checkers import similar

CODE = '''"""module docstring"""
import os
import sys


def compute(values):
    total = 0
    for value in values:
        if value > 10:
            total += value * 2
        else:
            total -= value
    result = total / max(len(values), 1)
    print(os.path.join("a", "b"), sys.argv)
    return result


class Holder:
    def __init__(self, data):
        self.data = data
        self.size = len(data)
        self.first = data[0] if data else None
'''

OTHER_CODE = '''"""another module"""


def compute(values):
    total = 0
    for value in values:
        if value > 10:
            total += value * 2
        else:
            total -= value
    result = total / max(len(values), 1)
    return result + 1
'''


def _write(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content)
    return str(path)


def _run_similar(args):
    output = StringIO()
    with redirect_stdout(output), pytest.raises(SystemExit) as ex:
        similar.Run(args)
    return ex.value.code, output.getvalue()


def _run_similar_object(sim):
    output = StringIO()
    with redirect_stdout(output):
        sim.run()
    return output.getvalue()


def test_duplicates_zero_partially_duplicated_files(tmp_path):
    f1 = _write(tmp_path, "one.py", CODE)
    f2 = _write(tmp_path, "two.py", OTHER_CODE)
    code, out = _run_similar(["--duplicates=0", f1, f2])
    assert code == 0
    assert out == ""


def test_duplicates_zero_identical_files(tmp_path):
    f1 = _write(tmp_path, "one.py", CODE)
    f2 = _write(tmp_path, "two.py", CODE)
    code, out = _run_similar(["--duplicates=0", f1, f2])
    assert code == 0
    assert out == ""


def test_duplicates_zero_single_file(tmp_path):
    f1 = _write(tmp_path, "one.py", CODE)
    code, out = _run_similar(["--duplicates=0", f1])
    assert code == 0
    assert out == ""


def test_duplicates_zero_many_files(tmp_path):
    files = [_write(tmp_path, "mod%d.py" % i, CODE) for i in range(4)]
    code, out = _run_similar(["--duplicates=0"] + files)
    assert code == 0
    assert out == ""


def test_duplicates_zero_with_ignore_options(tmp_path):
    f1 = _write(tmp_path, "one.py", CODE)
    f2 = _write(tmp_path, "two.py", CODE)
    code, out = _run_similar(
        [
            "--duplicates=0",
            "--ignore-comments",
            "--ignore-docstrings",
            "--ignore-imports",
            f1,
            f2,
        ]
    )
    assert code == 0
    assert out == ""


def test_positive_duplicates_still_reports(tmp_path):
    f1 = _write(tmp_path, "one.py", CODE)
    f2 = _write(tmp_path, "two.py", CODE)
    code, out = _run_similar(["--duplicates=4", f1, f2])
    assert code == 0
    assert out != ""


def test_duplicates_one_still_reports(tmp_path):
    f1 = _write(tmp_path, "one.py", CODE)
    f2 = _write(tmp_path, "two.py", CODE)
    code, out = _run_similar(["--duplicates=1", f1, f2])
    assert code == 0
    assert out != ""


def test_similar_object_min_lines_zero_prints_nothing():
    sim = similar.Similar(min_lines=0)
    sim.append_stream("one", StringIO(CODE))
    sim.append_stream("two", StringIO(CODE))
    assert _run_similar_object(sim) == ""


def test_similar_object_min_lines_zero_empty_streams():
    sim = similar.Similar(min_lines=0)
    sim.append_stream("one", StringIO(""))
    sim.append_stream("two", StringIO(""))
    assert _run_similar_object(sim) == ""


def test_similar_object_min_lines_zero_run_twice():
    sim = similar.Similar(min_lines=0)
    sim.append_stream("one", StringIO(CODE))
    sim.append_stream("two", StringIO(OTHER_CODE))
    assert _run_similar_object(sim) == ""
    assert _run_similar_object(sim) == ""


def test_similar_object_positive_min_lines_reports():
    sim = similar.Similar(min_lines=4)
    sim.append_stream("one", StringIO(CODE))
    sim.append_stream("two", StringIO(CODE))
    assert _run_similar_object(sim) != ""
