"""Audit what the trace abstraction keeps and hides, per model.

Reads the AgentLens-Bench traces (passing runs) and reports, per model:

  states    median tool-call states per run
  skipped   mean OpenHands actions per run dropped between two kept states
            (gaps in entry_index: actions the generator maps to nothing,
            such as mid-run messages, task tracking or unknown action types)
  term%     share of states that are terminal commands
  sub/cmd   mean shell sub-commands per terminal call (split on && || ; | and
            newlines); a terminal state is labelled by its first command only
  heredoc   terminal calls per run that contain a heredoc (inline scripts)
  bashEd    terminal calls per run that edit files (sed -i, redirects into .py
            files, open(..., 'w'), patch); these never become file_modified states
  toolEd    edit-tool calls per run (what the abstraction sees as edits)
  bashTst   terminal calls per run that run tests or reproduction scripts
  Vstates   states per run labelled as verification

Standard library only.

Usage:
    python leaderboard/v2_research/parser_audit.py
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "agentlens-bench"

SPLIT = re.compile(r"&&|\|\||;|\n|\|")
BASH_EDIT = re.compile(r"sed -i|>\s*\S+\.py|tee |\.write\(|open\([^)]*['\"]w|patch |git apply|perl -pi")
BASH_TEST = re.compile(r"pytest|runtests|unittest|tox |manage\.py test|python -m test|reproduce|repro")
HEREDOC = re.compile(r"<<\s*['\"]?\w+")


def main() -> None:
    rows = list(csv.DictReader((BENCH / "annotations" / "trajectories.csv").open(newline="", encoding="utf-8")))
    agg: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["passed"] != "True":
            continue
        d = json.loads((BENCH / "trajectories" / r["task_id"] / f"{r['trajectory_id']}.json").read_text(encoding="utf-8"))
        states = d["states"].values() if isinstance(d["states"], dict) else d["states"]
        states = [s for s in states if s.get("log_entry")]
        a = agg[r["model"]]

        idx = [s["metadata"]["entry_index"] for s in states if s["metadata"].get("entry_index") is not None]
        tools = Counter(s.get("tool_used") for s in states)
        term = [s["log_entry"]["args"].get("command", "") for s in states if s.get("tool_used") == "run_in_terminal"]

        a["states"].append(len(states))
        a["skipped"].append(sum(max(0, b - x - 1) for x, b in zip(idx, idx[1:])))
        a["term"].append(tools["run_in_terminal"] / max(1, len(states)))
        a["subcmds"].extend(len([c for c in SPLIT.split(t) if c.strip()]) for t in term)
        a["heredoc"].append(sum(bool(HEREDOC.search(t)) for t in term))
        a["bash_edit"].append(sum(bool(BASH_EDIT.search(t)) for t in term))
        a["tool_edit"].append(tools["replace_string_in_file"] + tools["create_file"])
        a["bash_test"].append(sum(bool(BASH_TEST.search(t)) for t in term))
        a["verif"].append(sum(s.get("intent_stage") == "verification" for s in states))

    print(f"{'model':15}{'states':>7}{'skipped':>8}{'term%':>6}{'sub/cmd':>8}{'heredoc':>8}"
          f"{'bashEd':>7}{'toolEd':>7}{'bashTst':>8}{'Vstates':>8}")
    for m, a in sorted(agg.items(), key=lambda kv: -median(kv[1]["states"])):
        print(f"{m:15}{median(a['states']):7.0f}{mean(a['skipped']):8.1f}{100 * mean(a['term']):6.0f}"
              f"{mean(a['subcmds']) if a['subcmds'] else 0:8.2f}{mean(a['heredoc']):8.1f}{mean(a['bash_edit']):7.1f}"
              f"{mean(a['tool_edit']):7.1f}{mean(a['bash_test']):8.1f}{mean(a['verif']):8.1f}")


if __name__ == "__main__":
    main()
