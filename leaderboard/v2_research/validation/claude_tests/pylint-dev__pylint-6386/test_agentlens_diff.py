from __future__ import annotations

from pathlib import Path

import pytest
from pytest import CaptureFixture

from pylint.lint import Run

HERE = Path(__file__).parent.absolute()
REGRTEST_DATA_DIR = HERE / ".." / "regrtest_data"
EMPTY_MODULE = REGRTEST_DATA_DIR / "empty.py"


def _run_and_capture(args: list[str], capsys: CaptureFixture):
    capsys.readouterr()
    run = Run(args, exit=False)
    return run, capsys.readouterr()


def _exit_code(args: list[str]) -> int | str | None:
    with pytest.raises(SystemExit) as excinfo:
        Run(args)
    return excinfo.value.code


def test_short_verbose_after_module_is_accepted(capsys: CaptureFixture) -> None:
    run, _ = _run_and_capture([str(EMPTY_MODULE), "-v"], capsys)
    assert run.linter.msg_status == 0


def test_short_verbose_before_module_is_accepted(capsys: CaptureFixture) -> None:
    run, _ = _run_and_capture(["-v", str(EMPTY_MODULE)], capsys)
    assert run.linter.msg_status == 0


def test_short_verbose_produces_same_output_as_long_option(
    capsys: CaptureFixture,
) -> None:
    _, short_out = _run_and_capture([str(EMPTY_MODULE), "-v"], capsys)
    _, long_out = _run_and_capture([str(EMPTY_MODULE), "--verbose"], capsys)
    assert short_out.err == long_out.err


def test_short_verbose_enables_verbose_output(capsys: CaptureFixture) -> None:
    _, quiet_out = _run_and_capture([str(EMPTY_MODULE)], capsys)
    _, verbose_out = _run_and_capture([str(EMPTY_MODULE), "-v"], capsys)
    assert verbose_out.err.strip()
    assert verbose_out.err != quiet_out.err


def test_short_verbose_does_not_consume_following_argument(
    tmp_path: Path, capsys: CaptureFixture
) -> None:
    module = tmp_path / "module_with_unused_import.py"
    module.write_text('"""Docstring."""\nimport os\n', encoding="utf-8")
    run, output = _run_and_capture(
        [
            "--disable=all",
            "--enable=unused-import",
            "--persistent=no",
            "-v",
            str(module),
        ],
        capsys,
    )
    assert run.linter.msg_status != 0
    assert "unused-import" in output.out


def test_short_verbose_exit_code_matches_long_option() -> None:
    short_code = _exit_code([str(EMPTY_MODULE), "-v"])
    long_code = _exit_code([str(EMPTY_MODULE), "--verbose"])
    assert short_code == long_code


def test_short_verbose_combined_with_other_options(capsys: CaptureFixture) -> None:
    run, output = _run_and_capture(
        [str(EMPTY_MODULE), "-v", "--disable=all", "--persistent=no"], capsys
    )
    assert run.linter.msg_status == 0
    assert output.err.strip()


def test_short_verbose_reports_given_rcfile(
    tmp_path: Path, capsys: CaptureFixture
) -> None:
    rcfile = tmp_path / "custom_pylintrc"
    rcfile.write_text("[MAIN]\njobs=1\n", encoding="utf-8")
    _, output = _run_and_capture(
        ["-v", f"--rcfile={rcfile}", str(EMPTY_MODULE)], capsys
    )
    assert rcfile.name in output.err


def test_short_and_long_verbose_together(capsys: CaptureFixture) -> None:
    run, output = _run_and_capture(
        [str(EMPTY_MODULE), "-v", "--verbose"], capsys
    )
    assert run.linter.msg_status == 0
    assert output.err.strip()


def test_help_does_not_suggest_value_for_flag_options(
    capsys: CaptureFixture,
) -> None:
    capsys.readouterr()
    with pytest.raises(SystemExit) as excinfo:
        Run(["--help"])
    assert excinfo.value.code == 0
    output = capsys.readouterr()
    assert "--verbose" in output.out
    assert "VERBOSE" not in output.out
    assert "ENABLE_ALL_EXTENSIONS" not in output.out
