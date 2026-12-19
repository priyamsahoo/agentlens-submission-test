"""Render the judge sample as blind, readable trajectories in batches of 10."""
import json
from pathlib import Path
from swe_trace_sdk import trace as T
W = Path("/mnt/iftekhar/priyam/agentlens-lb"); V = W / "validation"; B = W / "agentlens/agentlens-bench"
sample = json.load(open(V / "judge_key.json")); problems = json.load(open(V / "problems.json"))
out = V / "judge"; out.mkdir(exist_ok=True)

def clip(s, n):
    s = str(s or "").strip()
    return s if len(s) <= n else s[:n] + f" … [{len(s) - n} more chars]"

def render(s):
    if s["model"] == "gpt-5.6-sol":
        path, fmt = W / f"runs-full/{s['trajectory_id']}/trajectory.json", "openhands"
        patch = (W / f"runs-full/{s['trajectory_id']}/patch.diff").read_text(errors="replace")
    else:
        path, fmt = B / f"trajectories/{s['task']}/{s['trajectory_id']}.json", "trace"
        p = V / "patches" / f"{s['trajectory_id']}.diff"
        patch = p.read_text(errors="replace") if p.exists() else "(patch not available)"
    tr = T.load(str(path), format=fmt)
    st = sorted((x for x in tr.states.values() if x.log_entry), key=lambda x: x.step)
    lines = [f"### RUN {s['sample_id']}  (task: {s['task']}; this run's patch PASSED the official tests)",
             "ISSUE:", clip(problems[s["task"]]["problem_statement"], 1800), "", f"STEPS ({len(st)}):"]
    for i, x in enumerate(st[:150], 1):
        e = x.log_entry; a = e.args or {}
        what = a.get("command") if e.tool == "run_in_terminal" else (a.get("filePath") or "")
        if e.tool in ("replace_string_in_file", "create_file"):
            what = f"{a.get('filePath', '')} [{a.get('command', 'edit')}] old={clip(a.get('oldString'), 150)!r} new={clip(a.get('newString') or a.get('content'), 200)!r}"
        elif e.tool == "read_file" and a.get("startLine"):
            what += f" lines {a.get('startLine')}-{a.get('endLine')}"
        raw = e.raw_data or {}
        outp = raw.get("response_preview") if fmt == "trace" else e.response
        lines.append(f"[{i}] {e.tool}: {clip(what, 400)}")
        if outp: lines.append(f"     -> {clip(' '.join(str(outp).split()), 300)}")
    if len(st) > 150: lines.append(f"... ({len(st) - 150} more steps not shown)")
    lines += ["", "FINAL PATCH:", clip(patch, 3500), "", ""]
    return "\n".join(lines)

for b in range(0, len(sample), 10):
    (out / f"batch_{b // 10 + 1:02d}.txt").write_text("".join(render(s) for s in sample[b:b + 10]))
print("rendered", len(sample), "runs into", len(sample) // 10, "batches")
