"""Reference-free process indicators for every passing run (validation only; not used in scoring)."""
import csv, json, re, collections, glob, statistics
from pathlib import Path
from swe_trace_sdk import trace as T
W = Path("/mnt/iftekhar/priyam/agentlens-lb"); B = W / "agentlens/agentlens-bench"
FAIL = re.compile(r"\b(FAILED|FAILURES|Traceback|Error:|AssertionError|failed)\b")
ann = list(csv.DictReader(open(B / "annotations/trajectories.csv")))
runs = []
for r in ann:
    if r["passed"] == "True":
        runs.append((r["model"], r["trajectory_id"], r["task_id"], B / f"trajectories/{r['task_id']}/{r['trajectory_id']}.json", "trace"))
for k in range(1, 6):
    rep = json.load(open(W / f"runs-full/attempt-{k}/report.json"))
    for t in rep["resolved_ids"]:
        runs.append(("gpt-5.6-sol", f"attempt-{k}/{t}", t, W / f"runs-full/attempt-{k}/{t}/trajectory.json", "openhands"))
PREVIEW = 0
def output(e, fmt):
    raw = e.raw_data or {}
    text = (raw.get("response_preview") if fmt == "trace" else e.response) or ""
    return str(text)
# baseline preview length, to cut gpt outputs to the same size
lens = []
for m, tid, task, path, fmt in runs[:200]:
    if fmt == "trace":
        d = json.load(open(path)); st = d["states"].values() if isinstance(d["states"], dict) else d["states"]
        lens += [len((s.get("log_entry") or {}).get("response_preview") or "") for s in st if (s.get("log_entry") or {}).get("response_preview")]
PREVIEW = max(lens) if lens else 500
rows = []
for m, tid, task, path, fmt in runs:
    tr = T.load(str(path), format=fmt)
    st = sorted((s for s in tr.states.values() if s.log_entry), key=lambda s: s.step)
    last_read, last_edit, seen_cmd = {}, {}, {}
    redundant = retries = undo = cycles = edits = 0
    edit_texts = collections.defaultdict(list); pending_fail = set()
    for i, s in enumerate(st):
        e = s.log_entry; a = e.args or {}; tool = e.tool
        f = a.get("filePath") or ""
        if tool == "read_file":
            if f in last_read and last_read[f] > last_edit.get(f, -1):
                redundant += 1
            last_read[f] = i
        elif tool in ("replace_string_in_file", "create_file", "multi_replace_string_in_file", "apply_patch"):
            edits += 1
            if a.get("command") == "undo_edit":
                undo += 1
            old, new = a.get("oldString") or "", a.get("newString") or ""
            if new and new in edit_texts[f]:          # writes back text it replaced earlier
                undo += 1
            if old: edit_texts[f].append(old)
            if f in pending_fail:                      # edit again after seeing a failure
                cycles += 1; pending_fail.discard(f)
            last_edit[f] = i
            seen_cmd.clear()
        elif tool == "run_in_terminal":
            cmd = " ".join((a.get("command") or "").split())
            if cmd and cmd in seen_cmd:
                retries += 1
            seen_cmd[cmd] = i
            out = output(e, fmt)[:PREVIEW]
            if last_edit and FAIL.search(out):
                pending_fail |= set(last_edit)
    rows.append({"model": m, "trajectory_id": tid, "task": task, "steps": len(st), "edits": edits, "redundant_reads": redundant,
                 "blind_retries": retries, "reverts": undo, "trial_error_cycles": cycles})
med = {t: statistics.median(r["steps"] for r in rows if r["task"] == t) for t in {r["task"] for r in rows}}
for r in rows:
    r["efficiency"] = round(r["steps"] / med[r["task"]], 3)
with open(W / "validation/indicators.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
from datasets import load_dataset
tasks = {r["task_id"] for r in ann}
ds = {x["instance_id"]: {"problem_statement": x["problem_statement"], "repo": x["repo"]} for x in load_dataset("SWE-bench/SWE-bench_Verified", split="test") if x["instance_id"] in tasks}
json.dump(ds, open(W / "validation/problems.json", "w"))
print(f"{len(rows)} passing runs; output cut to {PREVIEW} chars")
