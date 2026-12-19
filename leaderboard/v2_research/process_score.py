"""Process-evidence score (research): the rubric version 1.1 reported as a separate column before it was
replaced by edit-location agreement (FINDINGS.md section 12). Kept for the research record.

Four checks on a run's own tool calls, with no reference runs and no outcome.
They measure evidence visible in the trace: reasoning a harness does not log
cannot be credited.

  verified       after its last source edit, the run executed a check: a test
                 runner, a script file, or an inline Python check that imports
                 something
  reproduced     before its first fix (its first edit to a non-test source file),
                 the run executed a check. Writing a regression test first and
                 running it counts.
  grounded       every existing source file it modified was read (viewed, grepped
                 or printed) before its first modification; new files are exempt
  low_churn      runs the same command at most twice: running a check again after
                 a fix is free, but each further repetition counts. Full credit at
                 0 extra repetitions per terminal command, none at 0.5 or more.

score = 35 * verified + 25 * reproduced + 20 * grounded + 20 * low_churn

Edits are edit tool calls on code or config files, and terminal commands that
write such files: sed -i, perl -pi, redirects, tee, patches, and Python that
opens a file for writing or calls write_text (the files it names). Scratch
scripts are files in the repository root named repro*, reproduce*, debug*,
check*, verify*, scratch*, tmp* or test_*, and anything under /tmp; they are not
source edits. Test files are files under tests/ or testing/, test_*.py,
*_test(s).py and conftest.py.

A passing run with no detected source edit is unscorable (score None): its
change cannot be located in the trace, so no process evidence can be assessed.

Standard library only.
"""

from __future__ import annotations

import re

EDIT_TOOLS = {"replace_string_in_file", "create_file", "multi_replace_string_in_file", "apply_patch"}
READ_TOOLS = {"read_file", "grep_search", "file_search", "list_dir"}
CODE_EXT = (".py", ".pyx", ".pyi", ".js", ".ts", ".c", ".h", ".cpp", ".java", ".rs", ".go", ".rb", ".cfg", ".toml", ".ini")
WEIGHTS = {"verified": 35, "reproduced": 25, "grounded": 20, "low_churn": 20}

SCRATCH_NAME = re.compile(r"^(repro\w*|reproduce\w*|debug\w*|check\w*|verify\w*|scratch\w*|tmp\w*|test_\w*)\.\w+$", re.I)
TEST_FILE = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*$|_tests?\.py$|(^|/)conftest\.py$")

SEGMENT = re.compile(r"&&|\|\||;|\n|\|")
PREFIX = re.compile(r"^\s*(?:(?:cd|source|export|pushd)\s+\S+|[A-Za-z_][A-Za-z0-9_]*=\S*|timeout\s+\S+|time|env)\s+")
TEST_HEAD = re.compile(
    r"^(?:python[\d.]*\s+(?:-\S+\s+)*-m\s+(?:pytest|unittest|nose2?|tox|django)\b|pytest\b|py\.test\b|tox\b|nox\b"
    r"|(?:python[\d.]*\s+)?\S*runtests\.py\b|python[\d.]*\s+\S*manage\.py\s+test\b|\S*bin/test\b|make\s+test)")
SCRIPT_HEAD = re.compile(r"^(?:python[\d.]*\s+(?:-\S+\s+)*(?!setup\.py)\S+\.py\b|(?:bash|sh)\s+\S+\.sh\b|node\s+\S+\.js\b)")
INLINE_HEAD = re.compile(r"^python[\d.]*\s+(?:-c\b|-\s*<<|<<)")
WRITE_MARK = re.compile(r"\.write_text\(|\.write_bytes\(|open\([^)]*,\s*['\"][wa]")
QUOTED_CODE = re.compile(r"['\"]([^'\"\s]+\.(?:py|pyx|pyi|js|ts|c|h|cpp|java|rs|go|rb|cfg|toml|ini))['\"]")
SHELL_WRITE = re.compile(r">{1,2}\s*([^\s;&|<>]+\.\w+)|\btee\s+(?:-a\s+)?([^\s;&|]+\.\w+)")
INPLACE = re.compile(r"\b(?:sed\s+-i|perl\s+-\w*i)")
PATCH = re.compile(r"\bgit\s+apply\b|\bpatch\s+-p\d|\bapply_patch\b")
PATCH_TARGET = re.compile(r"^\+\+\+\s+(?:b/)?(\S+)", re.M)
READ_CMD = re.compile(r"\b(cat|head|tail|sed\s+-n|grep|rg|nl|less|awk)\b")
CODE_TOKEN = re.compile(r"[\w./-]+\.(?:py|pyx|pyi|js|ts|c|h|cpp|java|rs|go|rb|cfg|toml|ini)\b")


def _norm(path: str) -> str:
    path = (path or "").strip().strip("'\"")
    for prefix in ("/testbed/", "testbed/", "/workspace/", "./"):
        if path.startswith(prefix):
            path = path[len(prefix):]
    return path.lstrip("/")


def is_scratch(path: str) -> bool:
    p = _norm(path)
    return p.startswith("tmp/") or ("/" not in p and bool(SCRATCH_NAME.match(p)))


def is_source(path: str) -> bool:
    p = _norm(path)
    return bool(p) and p.endswith(CODE_EXT) and not is_scratch(p)


def is_test(path: str) -> bool:
    return bool(TEST_FILE.search(_norm(path)))


def _heads(cmd: str) -> list[str]:
    heads = []
    for seg in SEGMENT.split(cmd):
        seg = seg.strip()
        while True:
            stripped = PREFIX.sub("", seg, count=1)
            if stripped == seg:
                break
            seg = stripped
        if seg:
            heads.append(seg)
    return heads


def is_check(cmd: str) -> bool:
    """Does this terminal command execute a check (tests, a script, or an inline check that imports something)?"""
    for head in _heads(cmd):
        if TEST_HEAD.match(head) or SCRIPT_HEAD.match(head):
            return True
        if INLINE_HEAD.match(head) and re.search(r"\bimport\b", cmd):
            return True
    return False


def shell_writes(cmd: str) -> set[str]:
    """Code files a terminal command writes (normalised paths); '<patch>' for a patch without file names."""
    targets: set[str] = set()
    for m in SHELL_WRITE.finditer(cmd):
        targets.add(next(g for g in m.groups() if g))
    if INPLACE.search(cmd):
        targets.update(CODE_TOKEN.findall(cmd))
    if WRITE_MARK.search(cmd):
        targets.update(QUOTED_CODE.findall(cmd))
    if PATCH.search(cmd):
        found = PATCH_TARGET.findall(cmd)
        targets.update(found or ["<patch>"])
    return {_norm(t) if t != "<patch>" else t for t in targets if t == "<patch>" or is_source(t)}


def run_features(states: list[dict], passed: bool | None = None) -> dict:
    """Rubric checks for one run; states are trace state dicts in step order."""
    edits: list[tuple[int, str, bool]] = []      # (index, file, modifies an existing file)
    reads: dict[str, int] = {}
    checks: list[int] = []
    commands: list[str] = []
    for i, s in enumerate(states):
        e = s.get("log_entry") or {}
        tool = e.get("tool") or s.get("tool_used")
        args = e.get("args") or {}
        if tool in EDIT_TOOLS and is_source(args.get("filePath", "")):
            edits.append((i, _norm(args.get("filePath", "")), tool != "create_file"))
        elif tool in READ_TOOLS and args.get("filePath"):
            reads.setdefault(_norm(args["filePath"]), i)
        elif tool == "run_in_terminal":
            cmd = args.get("command", "") or ""
            commands.append(" ".join(cmd.split()))
            for target in shell_writes(cmd):
                creates = bool(re.search(r"(?:cat|tee)\b[^|;&]*>?\s*" + re.escape(target), cmd))
                edits.append((i, target, not creates and target != "<patch>"))
            if is_check(cmd):
                checks.append(i)
            if READ_CMD.search(cmd):
                for tok in CODE_TOKEN.findall(cmd):
                    reads.setdefault(_norm(tok), i)

    fixes = [i for i, f, _ in edits if f == "<patch>" or not is_test(f)]
    if not edits:
        unscorable = bool(passed)
        verified = reproduced = grounded = False
    else:
        unscorable = False
        verified = any(i > max(i for i, _, _ in edits) for i in checks)
        first_fix = min(fixes) if fixes else min(i for i, _, _ in edits)
        reproduced = any(i < first_fix for i in checks)
        first_mod: dict[str, int] = {}
        for i, f, modifies in edits:
            if modifies:
                first_mod.setdefault(f, i)
        grounded = all(any(f.endswith(r) or r.endswith(f) for r, ri in reads.items() if ri < fi and r)
                       for f, fi in first_mod.items())
    counts: dict[str, int] = {}
    for c in commands:
        counts[c] = counts.get(c, 0) + 1
    churn = sum(max(0, n - 2) for n in counts.values()) / len(commands) if commands else 0.0
    low_churn = max(0.0, 1 - 2 * churn)
    score = None if unscorable else round(
        WEIGHTS["verified"] * verified + WEIGHTS["reproduced"] * reproduced
        + WEIGHTS["grounded"] * grounded + WEIGHTS["low_churn"] * low_churn, 1)
    return {
        "n_states": len(states),
        "n_source_edits": len(edits),
        "verified": verified,
        "reproduced": reproduced,
        "grounded": grounded,
        "churn": round(churn, 3),
        "unscorable": unscorable,
        "rubric": score,
    }
