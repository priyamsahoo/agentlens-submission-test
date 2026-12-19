"""A reference-free process rubric computed from each trace (research draft).

This is the draft rubric the analyses in FINDINGS.md sections 5-10 used. The
leaderboard's rubric (leaderboard/rubric.py) fixes the issues the audit in
section 10 found; this file is kept unchanged so the recorded results reproduce.

AgentLens scores a run against other runs. This rubric scores a run on its own
evidence, with no reference and no outcome, so it cannot penalize a valid but
unusual path. Each check reads the run's tool calls:

  verified       ran a test or an executable check (a script, python -c, a heredoc
                 script, a test runner) after its last source edit
  reproduced     ran an executable check before its first source edit
  grounded       every existing source file it modified was read (viewed, grepped
                 or printed) before its first modification; new files are exempt
  no_repeats     share of terminal commands that repeat an earlier command
                 exactly; full credit at 0%, none at 50% or more

A source edit is an edit tool call, or a shell command that writes a file (sed -i,
redirects, heredoc writes, open(..., 'w')), on a code or config file that is not
a scratch script (repro*, reproduce*, debug*, check*, test_* scripts in the
repository root, or /tmp). Docs and notes (.md, .rst, .txt) are not source edits.

rubric = 35 * verified + 25 * reproduced + 20 * grounded + 20 * no_repeats

The weights were fixed before looking at any labels. Standard library only.
Writes leaderboard/v2_research/results/rubric.csv.

Usage:
    python leaderboard/v2_research/process_rubric.py
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BENCH = ROOT / "agentlens-bench"
OUT = HERE / "results" / "rubric.csv"

EDIT_TOOLS = {"replace_string_in_file", "create_file", "multi_replace_string_in_file", "apply_patch"}
READ_TOOLS = {"read_file", "grep_search", "file_search", "list_dir"}
EXEC = re.compile(
    r"pytest|unittest|runtests|manage\.py\s+test|tox\b|bin/test|"
    r"\bpython[\d.]*\s+(?!-m\s+pip)(?:-c\b|-\s*<<|-m\s+\w+|\S+\.py)|"
    r"\b(?:node|bash|sh)\s+\S+\.(?:js|sh)"
)
BASH_WRITE = re.compile(
    r"sed\s+-i[^|;&]*?\s(\S+\.\w+)|>\s*(\S+\.\w+)|tee\s+(?:-a\s+)?(\S+\.\w+)|open\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"][wa]"
)
SCRATCH = re.compile(r"(^|/)(repro\w*|reproduce\w*|debug\w*|check\w*|scratch\w*|tmp\w*)\.py$|^/?tmp/|(^|/)test_\w+\.py$", re.I)
READ_CMD = re.compile(r"\b(cat|head|tail|sed\s+-n|grep|rg|nl|less|awk)\b")


def _norm(path: str) -> str:
    path = (path or "").strip().strip("'\"")
    for prefix in ("/testbed/", "testbed/", "/workspace/", "./"):
        if path.startswith(prefix):
            path = path[len(prefix):]
    return path.lstrip("/")


CODE_EXT = (".py", ".pyx", ".pyi", ".js", ".ts", ".c", ".h", ".cpp", ".java", ".rs", ".go", ".rb", ".cfg", ".toml", ".ini")


def _is_source(path: str) -> bool:
    p = _norm(path)
    if not p or SCRATCH.search(p) or not p.endswith(CODE_EXT):
        return False
    # A test_*.py in the repo root is a scratch script; inside a package it is a real test edit
    return not ("/" not in p and p.startswith("test_"))


def run_features(states: list[dict]) -> dict:
    edits, modified, reads, execs, commands = [], [], {}, [], []
    for i, s in enumerate(states):
        e = s.get("log_entry") or {}
        tool = e.get("tool") or s.get("tool_used")
        args = e.get("args") or {}
        if tool in EDIT_TOOLS and _is_source(args.get("filePath", "")):
            edits.append((i, _norm(args.get("filePath", ""))))
            if tool != "create_file":
                modified.append((i, _norm(args.get("filePath", ""))))
        elif tool in READ_TOOLS and args.get("filePath"):
            reads.setdefault(_norm(args["filePath"]), i)
        elif tool == "run_in_terminal":
            cmd = args.get("command", "") or ""
            commands.append(" ".join(cmd.split()))
            for m in BASH_WRITE.finditer(cmd):
                target = next(g for g in m.groups() if g)
                if _is_source(target):
                    edits.append((i, _norm(target)))
                    if not re.search(r"(cat|tee)\b[^|;&]*>?\s*" + re.escape(target), cmd):
                        modified.append((i, _norm(target)))
            if EXEC.search(cmd):
                execs.append(i)
            if READ_CMD.search(cmd):
                for tok in re.findall(r"[\w./-]+\.\w+", cmd):
                    reads.setdefault(_norm(tok), i)
    first_edit = min((i for i, _ in edits), default=None)
    last_edit = max((i for i, _ in edits), default=None)
    verified = last_edit is not None and any(i > last_edit for i in execs)
    reproduced = first_edit is not None and any(i < first_edit for i in execs)
    first_edit_of = {}
    for i, f in modified:
        first_edit_of.setdefault(f, i)
    grounded = bool(edits) and all(
        any(f.endswith(r) or r.endswith(f) for r, ri in reads.items() if ri < fi and r) for f, fi in first_edit_of.items()
    )
    repeats = sum(c in commands[:k] for k, c in enumerate(commands)) / len(commands) if commands else 0.0
    no_repeats = max(0.0, 1 - 2 * repeats)
    return {
        "n_states": len(states),
        "n_source_edits": len(edits),
        "verified": verified,
        "reproduced": reproduced,
        "grounded": grounded,
        "repeat_ratio": round(repeats, 3),
        "rubric": round(35 * verified + 25 * reproduced + 20 * grounded + 20 * no_repeats, 1),
    }


def main() -> None:
    rows = list(csv.DictReader((BENCH / "annotations" / "trajectories.csv").open(encoding="utf-8")))
    out = []
    for r in rows:
        d = json.loads((BENCH / "trajectories" / r["task_id"] / f"{r['trajectory_id']}.json").read_text(encoding="utf-8"))
        states = d["states"].values() if isinstance(d["states"], dict) else d["states"]
        states = sorted((s for s in states if s.get("log_entry")), key=lambda s: s["step"])
        out.append({"trajectory_id": r["trajectory_id"], "task_id": r["task_id"], "model": r["model"],
                    "passed": r["passed"] == "True", **run_features(states)})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"Wrote {len(out)} rows -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
