# Licensed under the GPL: https://www.gnu.org/licenses/old-licenses/gpl-2.0.html
# For details: https://github.com/PyCQA/pylint/blob/main/LICENSE

"""Tests for running pylint with --jobs=0 when cgroups report a fraction of a CPU."""

from __future__ import annotations

import contextlib
import io
import os
import pathlib
from collections.abc import Iterator
from unittest.mock import MagicMock, mock_open, patch

import pytest

from pylint.lint import Run
from pylint.testutils import GenericTestReporter as Reporter

QUOTA_FILE = "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"
PERIOD_FILE = "/sys/fs/cgroup/cpu/cpu.cfs_period_us"
SHARES_FILE = "/sys/fs/cgroup/cpu/cpu.shares"


@contextlib.contextmanager
def fake_cgroup(
    quota: str | None = None,
    period: str | None = None,
    shares: str | None = None,
) -> Iterator[None]:
    """Pretend the cgroup v1 cpu files exist with the given contents.

    A value of None means the corresponding file does not exist.
    """
    contents = {}
    if quota is not None:
        contents[QUOTA_FILE] = quota
    if period is not None:
        contents[PERIOD_FILE] = period
    if shares is not None:
        contents[SHARES_FILE] = shares

    builtin_open = open
    pathlib_path = pathlib.Path

    def _mock_open(*args, **kwargs):
        name = str(args[0]) if args else str(kwargs.get("file"))
        if name in contents:
            return mock_open(read_data=contents[name])(*args, **kwargs)
        return builtin_open(*args, **kwargs)

    def _mock_path(*args, **kwargs):
        name = str(args[0]) if args else ""
        if name in (QUOTA_FILE, PERIOD_FILE, SHARES_FILE):
            exists = name in contents
            return MagicMock(is_file=lambda: exists, exists=lambda: exists)
        return pathlib_path(*args, **kwargs)

    with patch("builtins.open", _mock_open):
        with patch("pylint.lint.run.Path", _mock_path):
            yield


def _write(tmp_path: pathlib.Path, name: str, content: str) -> str:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return str(path)


CLEAN_MODULE = '"""A clean module."""\n\nVALUE = 1\n'
UNUSED_IMPORT_MODULE = '"""Module with an unused import."""\n\nimport os\n'

COMMON_ARGS = ["--jobs=0", "--persistent=n", "--disable=all"]


def _run(tmp_path: pathlib.Path, args: list[str]) -> Run:
    with contextlib.redirect_stdout(io.StringIO()):
        old_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            return Run(args, reporter=Reporter(), exit=False)
        finally:
            os.chdir(old_cwd)


def test_cpu_shares_fraction_does_not_crash(tmp_path: pathlib.Path) -> None:
    """The scenario from the issue: quota -1, shares 2."""
    module = _write(tmp_path, "clean.py", CLEAN_MODULE)
    with fake_cgroup(quota="-1", period="100000", shares="2"):
        run = _run(tmp_path, [*COMMON_ARGS, module])
    assert run.linter.config.jobs >= 1
    assert run.linter.msg_status == 0


def test_cpu_shares_fraction_exit_code_zero(tmp_path: pathlib.Path) -> None:
    module = _write(tmp_path, "clean.py", CLEAN_MODULE)
    with fake_cgroup(quota="-1", shares="2"):
        with pytest.raises(SystemExit) as err:
            with contextlib.redirect_stdout(io.StringIO()):
                old_cwd = os.getcwd()
                os.chdir(tmp_path)
                try:
                    Run([*COMMON_ARGS, module], reporter=Reporter())
                finally:
                    os.chdir(old_cwd)
    assert err.value.code == 0


def test_cpu_shares_one_does_not_crash(tmp_path: pathlib.Path) -> None:
    module = _write(tmp_path, "clean.py", CLEAN_MODULE)
    with fake_cgroup(shares="1"):
        run = _run(tmp_path, [*COMMON_ARGS, module])
    assert run.linter.config.jobs >= 1


def test_cpu_shares_just_below_one_cpu(tmp_path: pathlib.Path) -> None:
    module = _write(tmp_path, "clean.py", CLEAN_MODULE)
    with fake_cgroup(quota="-1", shares="1023"):
        run = _run(tmp_path, [*COMMON_ARGS, module])
    assert run.linter.config.jobs >= 1


def test_cpu_shares_zero_does_not_crash(tmp_path: pathlib.Path) -> None:
    module = _write(tmp_path, "clean.py", CLEAN_MODULE)
    with fake_cgroup(shares="0"):
        run = _run(tmp_path, [*COMMON_ARGS, module])
    assert run.linter.config.jobs >= 1


def test_cpu_quota_half_core_does_not_crash(tmp_path: pathlib.Path) -> None:
    """quota/period of 0.5 CPU must not yield zero processes."""
    module = _write(tmp_path, "clean.py", CLEAN_MODULE)
    with fake_cgroup(quota="50000", period="100000", shares="2048"):
        run = _run(tmp_path, [*COMMON_ARGS, module])
    assert run.linter.config.jobs >= 1


def test_cpu_quota_tiny_fraction_does_not_crash(tmp_path: pathlib.Path) -> None:
    module = _write(tmp_path, "clean.py", CLEAN_MODULE)
    with fake_cgroup(quota="1", period="100000"):
        run = _run(tmp_path, [*COMMON_ARGS, module])
    assert run.linter.config.jobs >= 1


def test_messages_reported_with_cpu_fraction(tmp_path: pathlib.Path) -> None:
    module = _write(tmp_path, "unused.py", UNUSED_IMPORT_MODULE)
    with fake_cgroup(quota="-1", shares="2"):
        run = _run(tmp_path, [*COMMON_ARGS, "--enable=unused-import", module])
    messages = run.linter.reporter.messages
    assert any(msg.symbol == "unused-import" for msg in messages)
    assert run.linter.msg_status != 0


def test_multiple_files_with_cpu_fraction(tmp_path: pathlib.Path) -> None:
    clean = _write(tmp_path, "clean.py", CLEAN_MODULE)
    unused = _write(tmp_path, "unused.py", UNUSED_IMPORT_MODULE)
    with fake_cgroup(quota="-1", shares="512"):
        run = _run(
            tmp_path, [*COMMON_ARGS, "--enable=unused-import", clean, unused]
        )
    messages = run.linter.reporter.messages
    unused_import_paths = {
        os.path.basename(msg.path) for msg in messages if msg.symbol == "unused-import"
    }
    assert unused_import_paths == {"unused.py"}


def test_quota_fraction_messages_reported(tmp_path: pathlib.Path) -> None:
    module = _write(tmp_path, "unused.py", UNUSED_IMPORT_MODULE)
    with fake_cgroup(quota="25000", period="100000"):
        run = _run(tmp_path, [*COMMON_ARGS, "--enable=unused-import", module])
    messages = run.linter.reporter.messages
    assert sum(1 for msg in messages if msg.symbol == "unused-import") == 1
