"""Rebuild the final source patch of every passing baseline run by replaying its OpenHands edits on the
task's base-commit sources (leaderboard/references/sources). Writes patches/<trajectory_id>.diff and manifest.json."""
import difflib, json, sys
from pathlib import Path
REPO = Path("/Users/priyam/Project/agentlens-fix")
sys.path.insert(0, str(REPO / "leaderboard"))
import edits, protocol
OUT = Path(__file__).parent / "patches"; OUT.mkdir(exist_ok=True)

def replay(states, task):
    files, base, history = {}, {}, {}
    for s in states:
        e = s.get("log_entry") or {}; tool, a = e.get("tool"), e.get("args") or {}
        if tool == "run_in_terminal":
            if any(f != "<patch>" and not edits.is_test(f) for f in edits.shell_writes(a.get("command", "") or "")):
                return None, "shell edit"
            continue
        if tool not in edits.EDIT_TOOLS:
            continue
        path = edits.norm(a.get("filePath", ""))
        if not edits.is_source(path) or edits.is_test(path):
            continue
        cmd = a.get("command")
        if path not in files:
            text = edits.base_source(task, path)
            if text is None and cmd != "create":
                return None, f"no base source for {path}"
            files[path] = text; base[path] = text; history[path] = []
        cur = files[path]
        if cmd == "create":
            history[path].append(cur); files[path] = a.get("content") or a.get("newString") or a.get("file_text") or ""
        elif cmd == "str_replace":
            old, new = a.get("oldString") or "", a.get("newString") or ""
            if cur is not None and old and cur.count(old) == 1:       # OpenHands refuses 0 or several matches
                history[path].append(cur); files[path] = cur.replace(old, new, 1)
        elif cmd == "insert":
            line, new = int(a.get("insert_line") or 0), a.get("newString") or ""
            if cur is not None:
                lines = cur.split("\n")
                history[path].append(cur); files[path] = "\n".join(lines[:line] + new.split("\n") + lines[line:])
        elif cmd == "undo_edit":
            if history[path]:
                files[path] = history[path].pop()
    parts = []
    for path in sorted(files):
        old, new = base[path], files[path]
        if old == new:
            continue
        a = (old or "").splitlines(keepends=True); b = (new or "").splitlines(keepends=True)
        for x in (a, b):
            if x and not x[-1].endswith("\n"): x[-1] += "\n"
        head = f"diff --git a/{path} b/{path}\n" + ("new file mode 100644\n" if old is None else "")
        body = "".join(difflib.unified_diff(a, b, "/dev/null" if old is None else f"a/{path}", f"b/{path}"))
        parts.append(head + body)
    return ("".join(parts) or None), ("ok" if parts else "no source change")

manifest = {}
for r in protocol.load_annotations():
    if r["passed"] != "True": continue
    d = json.load(open(REPO / "agentlens-bench/trajectories" / r["task_id"] / f"{r['trajectory_id']}.json"))
    st = sorted((s for s in (d["states"].values() if isinstance(d["states"], dict) else d["states"]) if s.get("log_entry")), key=lambda s: s["step"])
    patch, status = replay(st, r["task_id"])
    manifest[r["trajectory_id"]] = {"task_id": r["task_id"], "model": r["model"], "status": status}
    if patch: (OUT / f"{r['trajectory_id']}.diff").write_text(patch, encoding="utf-8")
json.dump(manifest, open(Path(__file__).parent / "manifest.json", "w"), indent=1)
import collections
print(collections.Counter(v["status"].split(" for ")[0] for v in manifest.values()))
