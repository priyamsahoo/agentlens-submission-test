"""Parse the patches agents send to an ``apply_patch`` tool into per-file operations.

Two formats are read:

* the ``*** Begin Patch`` format used by OpenAI models (Copilot CLI's and Codex CLI's
  ``apply_patch``)::

      *** Begin Patch
      *** Add File: path            followed by "+line" lines (the new file)
      *** Delete File: path
      *** Update File: path
      *** Move to: new/path         optional, right after Update File
      @@ optional context header    starts a hunk
       context line                 " " prefix (a bare empty line is an empty context line)
      -removed line
      +added line
      *** End of File               optional
      *** End Patch

* a unified diff (``--- a/x`` / ``+++ b/x`` / ``@@ -1,3 +1,3 @@``), as a fallback. Hunk
  lengths are read from each ``@@`` header, so lines such as ``--- x`` inside a hunk are
  never mistaken for file headers.

Each hunk becomes an (old text, new text) pair: old is the context and removed lines in
order, new is the context and added lines in order. In both formats a hunk covers one
contiguous region of the file, so the old text appears verbatim in the file before the edit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

__all__ = ["Hunk", "FileOp", "parse_patch"]


@dataclass
class Hunk:
    old: str
    new: str
    header: str = ""


@dataclass
class FileOp:
    kind: str  # "add" | "delete" | "update"
    path: str
    move_to: Optional[str] = None  # update only: the file's new path
    content: Optional[str] = None  # add only: the new file's text
    hunks: List[Hunk] = field(default_factory=list)


_BEGIN = "*** Begin Patch"
_END = "*** End Patch"
_ADD = "*** Add File:"
_DELETE = "*** Delete File:"
_UPDATE = "*** Update File:"
_MOVE = "*** Move to:"
_EOF = "*** End of File"
_UNIFIED_HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")


def parse_patch(text: str) -> List[FileOp]:
    """The file operations in ``text``; empty if it is in neither format."""
    if not isinstance(text, str) or not text.strip():
        return []
    lines = text.replace("\r\n", "\n").split("\n")
    if any(line.startswith((_ADD, _DELETE, _UPDATE)) for line in lines):
        return _parse_begin_patch(lines)
    if any(line.startswith("+++ ") for line in lines):
        return _parse_unified(lines)
    return []


# ── *** Begin Patch format ────────────────────────────────────────────────


def _trim_blank_edges(old: List[str], new: List[str]) -> Tuple[List[str], List[str]]:
    """Drop empty context lines at either end that both sides share (spacing around hunks)."""
    while len(old) > 1 and len(new) > 1 and old[-1] == "" and new[-1] == "":
        old, new = old[:-1], new[:-1]
    while len(old) > 1 and len(new) > 1 and old[0] == "" and new[0] == "":
        old, new = old[1:], new[1:]
    return old, new


def _parse_begin_patch(lines: List[str]) -> List[FileOp]:
    ops: List[FileOp] = []
    op: Optional[FileOp] = None
    added: List[str] = []  # the new file's lines, for "add"
    old: List[str] = []  # the current hunk, for "update"
    new: List[str] = []
    header = ""

    def close_hunk() -> None:
        nonlocal old, new, header
        if op is not None and op.kind == "update" and old != new:
            o, n = _trim_blank_edges(old, new)
            op.hunks.append(Hunk("\n".join(o), "\n".join(n), header))
        old, new, header = [], [], ""

    def close_op() -> None:
        close_hunk()
        if op is not None and op.kind == "add":
            op.content = "\n".join(added)

    for line in lines:
        if line.startswith((_ADD, _DELETE, _UPDATE)):
            close_op()
            kind = "add" if line.startswith(_ADD) else "delete" if line.startswith(_DELETE) else "update"
            op = FileOp(kind=kind, path=line.split(":", 1)[1].strip())
            added = []
            ops.append(op)
        elif line.startswith((_BEGIN, _END)):
            close_op()
            op = None if line.startswith(_END) else op
        elif op is None or op.kind == "delete":
            continue
        elif op.kind == "add":
            if line.startswith("+"):
                added.append(line[1:])
        elif line.startswith(_MOVE):
            op.move_to = line.split(":", 1)[1].strip()
        elif line.startswith(_EOF):
            close_hunk()
        elif line.startswith("@@"):
            close_hunk()
            header = line[2:].strip()
        elif line.startswith("-"):
            old.append(line[1:])
        elif line.startswith("+"):
            new.append(line[1:])
        elif line.startswith(" "):
            old.append(line[1:])
            new.append(line[1:])
        elif line == "":
            old.append("")
            new.append("")
        elif not line.startswith("***"):
            # A context line without its leading space: read it as context, as apply_patch tools do.
            old.append(line)
            new.append(line)
    close_op()
    return ops


# ── unified diff ──────────────────────────────────────────────────────────


def _strip_ab(path: str) -> str:
    path = path.split("\t", 1)[0].strip()
    return path[2:] if path.startswith(("a/", "b/")) else path


def _parse_unified(lines: List[str]) -> List[FileOp]:
    ops: List[FileOp] = []
    op: Optional[FileOp] = None
    old_path = ""
    old: List[str] = []
    new: List[str] = []
    old_left = new_left = 0  # lines still expected in the current hunk

    def close_hunk() -> None:
        nonlocal old, new
        if op is not None and op.kind == "update" and old != new:
            op.hunks.append(Hunk("\n".join(old), "\n".join(new)))
        elif op is not None and op.kind == "add" and new:
            op.content = "\n".join(([op.content] if op.content else []) + new)
        old, new = [], []

    for line in lines:
        if old_left > 0 or new_left > 0:
            if line.startswith("\\"):
                continue  # "\ No newline at end of file"
            tag, text = (line[:1], line[1:]) if line else (" ", "")
            if tag == " ":
                old.append(text)
                new.append(text)
                old_left -= 1
                new_left -= 1
            elif tag == "-":
                old.append(text)
                old_left -= 1
            elif tag == "+":
                new.append(text)
                new_left -= 1
            else:  # malformed: the hunk ended early
                old_left = new_left = 0
            if old_left <= 0 and new_left <= 0:
                close_hunk()
                old_left = new_left = 0
            if tag in " -+":
                continue
        if line.startswith("--- "):
            close_hunk()
            old_path = _strip_ab(line[4:])
        elif line.startswith("+++ "):
            close_hunk()
            new_path = _strip_ab(line[4:])
            if new_path == "/dev/null":
                op = FileOp(kind="delete", path=old_path)
            elif old_path == "/dev/null":
                op = FileOp(kind="add", path=new_path, content="")
            else:
                op = FileOp(kind="update", path=old_path, move_to=new_path if new_path != old_path else None)
            ops.append(op)
        else:
            m = _UNIFIED_HUNK.match(line)
            if m and op is not None:
                close_hunk()
                old_left = int(m.group(1)) if m.group(1) is not None else 1
                new_left = int(m.group(2)) if m.group(2) is not None else 1
    close_hunk()
    return ops
