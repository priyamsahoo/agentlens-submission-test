"""Build the 50-run labelling set: blind transcripts, a labelling sheet and a key.

Picks 10 tasks that at least four models pass and at least one run fails,
preferring tasks whose passing runs differ most in length and covering as
many repositories as possible. For each task it takes four passing runs from
four different models (the shortest, the longest and two in between, with at
least one frontier and one older model) and one failing run. Comparing runs
of the same task isolates the effect of run length.

Outputs (in leaderboard/v2_research/labeling/):
  transcripts/S01.md ...  blind transcripts: the issue and every tool call,
                          with no model name, outcome or AgentLens labels
  sheet.csv               sample ids and tasks, with empty columns for human labels
  key.csv                 the hidden answers: run id, model, outcome, length and
                          the draw-averaged score under each reference variant

Standard library only. Needs results/variant_scores.csv (reference_variants.py).

Usage:
    python leaderboard/v2_research/labeling/build_sheet.py
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BENCH = ROOT / "agentlens-bench"
SCORES = HERE.parent / "results" / "variant_scores.csv"

FRONTIER = {"opus-4.5", "opus-4.6", "gpt-5.2-codex", "gpt-5.3-codex"}
N_TASKS, PASS_PER_TASK = 10, 4
SEED = 7
CLIP = {"command": 1500, "edit": 1200, "response": 500, "thought": 400, "issue": 2000}


def clip(text: str, n: int) -> str:
    text = str(text or "")
    return text if len(text) <= n else text[:n] + f" … [{len(text) - n} more chars]"


def render(task_id: str, trajectory_id: str) -> str:
    d = json.loads((BENCH / "trajectories" / task_id / f"{trajectory_id}.json").read_text(encoding="utf-8"))
    states = d["states"].values() if isinstance(d["states"], dict) else d["states"]
    states = sorted((s for s in states if s.get("log_entry")), key=lambda s: s["step"])
    lines = [f"# Task {task_id}", "", "## Issue given to the agent", "", "````",
             clip(d["metadata"].get("task_description", ""), CLIP["issue"]), "````", "",
             f"## Trajectory ({len(states)} tool calls)", ""]
    for i, s in enumerate(states, 1):
        e = s["log_entry"]
        args = e.get("args") or {}
        tool = e.get("tool") or s.get("tool_used") or "?"
        lines.append(f"### Step {i}: {tool}")
        thought = s["metadata"].get("thought") or args.get("thought")
        if thought:
            lines.append(f"Thought: {clip(thought, CLIP['thought'])}")
        if args.get("command") and tool == "run_in_terminal":
            lines += ["````bash", clip(args["command"], CLIP["command"]), "````"]
        elif tool in ("replace_string_in_file", "create_file"):
            lines.append(f"File: `{args.get('filePath', '')}` ({args.get('command', '')})")
            if args.get("oldString"):
                lines += ["Old:", "````", clip(args["oldString"], CLIP["edit"]), "````"]
            if args.get("newString") or args.get("content"):
                lines += ["New:", "````", clip(args.get("newString") or args.get("content"), CLIP["edit"]), "````"]
        else:
            target = args.get("filePath") or args.get("query") or args.get("command") or ""
            lines.append(f"Target: `{clip(target, 300)}`")
        if e.get("response_preview"):
            lines += ["Output:", "````", clip(e["response_preview"], CLIP["response"]), "````"]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ann = {r["trajectory_id"]: r for r in csv.DictReader((BENCH / "annotations" / "trajectories.csv").open(encoding="utf-8"))}

    per_run: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    with SCORES.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            per_run[r["trajectory_id"]][r["variant"]].append(int(r["quality_score"]))
    variants = sorted({v for d in per_run.values() for v in d})

    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in ann.values():
        by_task[r["task_id"]].append(r)

    # Candidate tasks: >= 4 models pass and >= 1 failing run; rank by length spread of passing runs
    cands = []
    for task, runs in by_task.items():
        passing = [r for r in runs if r["passed"] == "True"]
        models = {r["model"] for r in passing}
        if len(models) < PASS_PER_TASK or not any(r["passed"] != "True" for r in runs):
            continue
        if not (models & FRONTIER and models - FRONTIER):
            continue
        lens = [math.log(int(r["n_states"]) + 1) for r in passing]
        cands.append((max(lens) - min(lens), task))
    cands.sort(reverse=True)

    # Greedy pick by spread, at most two tasks per repository
    chosen, per_repo = [], defaultdict(int)
    for _, task in cands:
        repo = task.split("__")[0]
        if per_repo[repo] < 2:
            chosen.append(task)
            per_repo[repo] += 1
        if len(chosen) == N_TASKS:
            break

    rng = random.Random(SEED)
    picks = []
    used: dict[str, int] = defaultdict(int)  # passing picks per model, to balance models
    for k, task in enumerate(sorted(chosen)):
        runs = by_task[task]
        passing = sorted((r for r in runs if r["passed"] == "True"), key=lambda r: (int(r["n_states"]), r["trajectory_id"]))
        # Length slots: shortest third, longest third, and two from the middle. Each slot
        # takes the least-used model so far (ties broken at random), one run per model.
        n = len(passing)
        slots = [passing[: max(1, n // 3)], passing[-max(1, n // 3):], passing[n // 3: n - n // 3], passing[n // 3: n - n // 3]]
        sel: list[dict] = []
        for slot in slots:
            options = [r for r in slot if r["model"] not in {s["model"] for s in sel}] or \
                      [r for r in passing if r["model"] not in {s["model"] for s in sel}]
            if not options:
                continue
            low = min(used[r["model"]] for r in options)
            pick = rng.choice([r for r in options if used[r["model"]] == low])
            sel.append(pick)
            used[pick["model"]] += 1
        failing = sorted((r for r in runs if r["passed"] != "True"), key=lambda r: int(r["quality_score"]))
        # Alternate between a near-miss (highest-scoring) and a typical failing run
        fail = failing[-1] if k % 2 == 0 else failing[len(failing) // 2]
        picks += sel + [fail]

    rng.shuffle(picks)
    (HERE / "transcripts").mkdir(parents=True, exist_ok=True)
    sheet, key = [], []
    for i, r in enumerate(picks, 1):
        sid = f"S{i:02d}"
        (HERE / "transcripts" / f"{sid}.md").write_text(render(r["task_id"], r["trajectory_id"]), encoding="utf-8")
        sheet.append({"sample_id": sid, "task_id": r["task_id"], "transcript": f"transcripts/{sid}.md",
                      "human_process_score": "", "human_label": "", "human_notes": ""})
        scores = per_run[r["trajectory_id"]]
        key.append({"sample_id": sid, "trajectory_id": r["trajectory_id"], "task_id": r["task_id"],
                    "model": r["model"], "frontier": r["model"] in FRONTIER, "passed": r["passed"] == "True",
                    "n_states": r["n_states"],
                    **{f"score_{v}": round(mean(scores[v]), 1) for v in variants}})

    for name, rows in (("sheet.csv", sheet), ("key.csv", key)):
        with (HERE / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    n_pass = sum(k["passed"] for k in key)
    print(f"{len(key)} samples from {len(chosen)} tasks ({n_pass} passing, {len(key) - n_pass} failing): {sorted(chosen)}")
    print("models:", dict(sorted(defaultdict(int, {m: sum(k['model'] == m for k in key) for m in {k['model'] for k in key}}).items())))


if __name__ == "__main__":
    main()
