"""Audit of the first draft of leaderboard version 1.1 against version 1 (FINDINGS section 10).

Checks, on the baseline runs (passing runs unless noted):

  A  length bias by component: within-task rank correlation of score with run
     length, over all passing runs and over runs that reproduced and verified,
     for v1 (outcome-free), v1.1, and v1.1's two halves
  B  what earns "verified" and "reproduced": the kind of command that satisfied
     each check (test runner, script file, python -c, heredoc script, other)
  C  what no_repeats penalises: the kind of commands that are repeated
  D  task-level bootstrap (2,000 resamples) of the v1 -> v1.1 change in length
     bias (complete-process runs) and in within-task pass/fail AUC
  E  selection bias: v1.1 was chosen among the variants in results/methods.csv
     using the same metrics. Over 500 random half-splits of the tasks, pick the
     best variant on one half and evaluate it on the other
  F  rubric weight sensitivity: model ranking and metrics under other weights

Standard library only. Needs results/methods.csv, results/rubric.csv and
leaderboard/results/{v1,v1.1}_scores.csv.

Usage:
    python leaderboard/v2_research/audit_v11.py
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from analyze_variants import FRONTIER, auc, kendall, pearson, ranks  # noqa: E402
import process_rubric as R  # noqa: E402  (the draft rubric that version 1.1 first shipped with)

BENCH = ROOT / "agentlens-bench"


def per_run(path: Path, free: bool) -> dict[str, float]:
    d = defaultdict(list)
    for r in csv.DictReader(path.open(encoding="utf-8")):
        q, p = float(r["quality_score"]), r["passed"] == "True"
        d[r["trajectory_id"]].append((q - (10 if p else 0)) / 0.9 if free else q)
    return {k: mean(v) for k, v in d.items()}


def length_rho(score: dict, ids: list[str], runs: dict) -> float:
    bt = defaultdict(list)
    for t in ids:
        bt[runs[t]["task_id"]].append(t)
    xs, ys = [], []
    for ts in bt.values():
        if len(ts) >= 3:
            a, b = ranks([score[t] for t in ts]), ranks([float(runs[t]["n_states"]) for t in ts])
            xs += [v - mean(a) for v in a]
            ys += [v - mean(b) for v in b]
    return pearson(xs, ys) if xs else float("nan")


def task_auc(score: dict, tasks: list[str], by_task: dict, runs: dict) -> float:
    vals = []
    for t in tasks:
        ts = by_task[t]
        pos = [score[x] for x in ts if runs[x]["passed"] == "True"]
        neg = [score[x] for x in ts if runs[x]["passed"] != "True"]
        if len(pos) >= 3 and len(neg) >= 3:
            vals.append(auc(pos, neg))
    return mean(vals) if vals else float("nan")


def classify(cmd: str) -> str:
    c = " ".join(cmd.split())
    if re.search(r"pytest|unittest|runtests|manage\.py\s+test|tox\b|bin/test", c):
        return "test runner"
    if re.search(r"python[\d.]*\s+-\s*<<", c):
        return "heredoc script"
    if re.search(r"python[\d.]*\s+-c\b", c):
        return "python -c"
    if re.search(r"python[\d.]*\s+(-m\s+\w+|\S+\.py)", c):
        return "script file"
    return "other"


def main() -> None:
    rub = {r["trajectory_id"]: r for r in csv.DictReader((HERE / "results" / "rubric.csv").open(encoding="utf-8"))}
    runs = rub
    v1 = per_run(ROOT / "leaderboard" / "results" / "v1_scores.csv", free=True)
    v11 = per_run(ROOT / "leaderboard" / "results" / "v1.1_scores.csv", free=False)
    rubric_score = {t: float(r["rubric"]) for t, r in rub.items()}
    ref_half = {t: 2 * v11[t] - rubric_score[t] for t in v11}
    passing = [t for t in runs if runs[t]["passed"] == "True"]
    complete = [t for t in passing if runs[t]["verified"] == "True" and runs[t]["reproduced"] == "True"]
    by_task = defaultdict(list)
    for t in runs:
        by_task[runs[t]["task_id"]].append(t)
    tasks = sorted(by_task)

    print("A. Length bias (within-task rank correlation with run length)")
    print(f"   {'':22}{'all passing':>12}{'complete-process':>18}")
    for name, sc in (("v1 (outcome-free)", v1), ("v1.1", v11), ("  v1.1 reference half", ref_half), ("  v1.1 rubric half", rubric_score)):
        print(f"   {name:22}{length_rho(sc, passing, runs):12.2f}{length_rho(sc, complete, runs):18.2f}")
    print(f"   complete-process runs: {len(complete)} of {len(passing)} passing runs")

    print("\nB. Commands that earned 'verified' and 'reproduced' (passing runs)")
    ver, rep = Counter(), Counter()
    for r in [x for x in runs.values() if x["passed"] == "True"]:
        d = json.loads((BENCH / "trajectories" / r["task_id"] / f"{r['trajectory_id']}.json").read_text(encoding="utf-8"))
        st = d["states"].values() if isinstance(d["states"], dict) else d["states"]
        st = sorted((s for s in st if s.get("log_entry")), key=lambda s: s["step"])
        edits, execs = [], []
        for i, s in enumerate(st):
            e = s["log_entry"]
            tool, args = e.get("tool"), e.get("args") or {}
            if tool in R.EDIT_TOOLS and R._is_source(args.get("filePath", "")):
                edits.append(i)
            elif tool == "run_in_terminal":
                cmd = args.get("command", "") or ""
                if any(R._is_source(next(g for g in m.groups() if g)) for m in R.BASH_WRITE.finditer(cmd)):
                    edits.append(i)
                if R.EXEC.search(cmd):
                    execs.append((i, cmd))
        if edits:
            after = [c for i, c in execs if i > max(edits)]
            before = [c for i, c in execs if i < min(edits)]
            if after:
                kinds = {classify(c) for c in after}
                ver["test runner" if "test runner" in kinds else sorted(kinds)[0]] += 1
            if before:
                kinds = {classify(c) for c in before}
                rep["test runner" if "test runner" in kinds else sorted(kinds)[0]] += 1
    for label, cnt in (("verified", ver), ("reproduced", rep)):
        tot = sum(cnt.values())
        print(f"   {label:10} (n={tot}): " + ", ".join(f"{k} {100 * v / tot:.0f}%" for k, v in cnt.most_common()))

    print("\nC. Repeated commands penalised by no_repeats (all runs)")
    kinds, total_cmds = Counter(), 0
    for r in runs.values():
        d = json.loads((BENCH / "trajectories" / r["task_id"] / f"{r['trajectory_id']}.json").read_text(encoding="utf-8"))
        st = d["states"].values() if isinstance(d["states"], dict) else d["states"]
        st = sorted((s for s in st if s.get("log_entry")), key=lambda s: s["step"])
        seen = set()
        for s in st:
            if s["log_entry"].get("tool") != "run_in_terminal":
                continue
            c = " ".join((s["log_entry"].get("args") or {}).get("command", "").split())
            total_cmds += 1
            if c in seen:
                kinds["test/check" if classify(c) != "other" else "other"] += 1
            seen.add(c)
    rep_total = sum(kinds.values())
    print(f"   {rep_total} repeated of {total_cmds} terminal commands; " +
          ", ".join(f"{k} {100 * v / rep_total:.0f}%" for k, v in kinds.most_common()))

    print("\nD. Task-level bootstrap of the v1 -> v1.1 change (2,000 resamples)")
    rng = random.Random(0)
    d_len, d_auc = [], []
    for _ in range(2000):
        sample = [rng.choice(tasks) for _ in tasks]
        ids_c = [t for tk in sample for t in by_task[tk] if t in set(complete)]
        d_len.append(length_rho(v11, ids_c, runs) - length_rho(v1, ids_c, runs))
        d_auc.append(task_auc(v11, sample, by_task, runs) - task_auc(v1, sample, by_task, runs))
    for label, vals in (("length bias, complete-process", d_len), ("within-task AUC", d_auc)):
        vals = sorted(v for v in vals if v == v)
        lo, hi = vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]
        print(f"   change in {label:30} mean {mean(vals):+.2f}, 95% CI [{lo:+.2f}, {hi:+.2f}]")

    print("\nE. Selection bias: pick the best variant on half the tasks, evaluate on the other half (500 splits)")
    methods = list(csv.DictReader((HERE / "results" / "methods.csv").open(encoding="utf-8")))
    names = [c for c in methods[0] if c not in ("trajectory_id", "task_id", "model", "passed", "n_states")]
    msc = {m: {r["trajectory_id"]: float(r[m]) for r in methods} for m in names}

    def crit(m, tset):
        ids = [t for tk in tset for t in by_task[tk]]
        comp = [t for t in ids if t in set(complete)]
        return task_auc(msc[m], tset, by_task, runs) - abs(length_rho(msc[m], comp, runs))

    chosen, held_best, held_v1 = Counter(), [], []
    for _ in range(500):
        sh = tasks[:]
        rng.shuffle(sh)
        a, b = sh[: len(sh) // 2], sh[len(sh) // 2:]
        best = max(names, key=lambda m: crit(m, a))
        chosen[best] += 1
        held_best.append(crit(best, b))
        held_v1.append(crit("v1", b))
    print("   chosen: " + ", ".join(f"{k} {100 * v / 500:.0f}%" for k, v in chosen.most_common(5)))
    wins = sum(x > y for x, y in zip(held_best, held_v1)) / 500
    print(f"   held-out criterion (AUC - |length bias|): chosen variant {mean(held_best):.2f} vs v1 {mean(held_v1):.2f}; "
          f"chosen beats v1 in {100 * wins:.0f}% of splits")

    print("\nF. Rubric weight sensitivity (verified, reproduced, grounded, no_repeats)")
    model_of = {t: runs[t]["model"] for t in runs}

    def model_q(sc):
        d = defaultdict(list)
        for t in passing:
            d[model_of[t]].append(sc[t])
        return {m: mean(v) for m, v in d.items()}

    base = model_q(v11)
    for w in ((35, 25, 20, 20), (25, 25, 25, 25), (50, 20, 15, 15), (40, 30, 30, 0), (45, 0, 30, 25)):
        rb = {t: w[0] * (r["verified"] == "True") + w[1] * (r["reproduced"] == "True") + w[2] * (r["grounded"] == "True")
              + w[3] * max(0.0, 1 - 2 * float(r["repeat_ratio"])) for t, r in rub.items()}
        sc = {t: 0.5 * ref_half[t] + 0.5 * rb[t] for t in v11}
        mq = model_q(sc)
        order = " > ".join(m for m, _ in sorted(mq.items(), key=lambda kv: -kv[1]))
        print(f"   {str(w):18} tau vs v1.1 {kendall(mq, base):.2f} | AUC {task_auc(sc, tasks, by_task, runs):.2f} | "
              f"length bias (complete) {length_rho(sc, complete, runs):+.2f}\n      {order}")


if __name__ == "__main__":
    main()
