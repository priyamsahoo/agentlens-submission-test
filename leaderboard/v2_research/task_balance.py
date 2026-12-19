"""Unequal runs per task in the baseline runs, and how many attempts a submission needs (FINDINGS section 16).

Reports, from leaderboard/results/v1.1_scores.csv (each run's score is its mean over the draws):

  1  runs per task for each model, and tasks with no runs
  2  pass rate of tasks with few runs vs many runs (is the run count related to the outcome?)
  3  every metric with all runs pooled vs every task weighted equally
  4  how much the task-weighted clean pass rate varies with k attempts per task
     (k runs drawn per task with replacement, 1,000 times)

Standard library only.

Usage:
    python leaderboard/v2_research/task_balance.py
"""

import csv, json, random
from collections import defaultdict, Counter
from statistics import mean, pstdev
th = {"ideal_min": 78, "lucky_max": 58}
from pathlib import Path
rows = list(csv.DictReader((Path(__file__).resolve().parents[1] / "results" / "v1.1_scores.csv").open(encoding="utf-8")))
Q = defaultdict(list); info = {}
for r in rows:
    Q[r["trajectory_id"]].append(float(r["quality_score"])); info[r["trajectory_id"]] = (r["model"], r["task_id"], r["passed"] == "True")
runs = {t: (m, k, p, mean(Q[t])) for t, (m, k, p) in info.items()}
models = sorted({v[0] for v in runs.values()}); tasks = sorted({v[1] for v in runs.values()})
by = defaultdict(lambda: defaultdict(list))
for t, (m, k, p, q) in runs.items(): by[m][k].append((p, q))

print("1. Coverage")
for m in models:
    n = Counter({k: len(v) for k, v in by[m].items()})
    dist = Counter(n.values())
    missing = sorted(set(tasks) - set(by[m]))
    print(f"   {m:15} runs {sum(n.values()):4}  tasks {len(n)}  runs/task {dict(sorted(dist.items()))}  missing {missing}")

print("\n2. Do tasks with more runs pass more often? (within model: pass rate of tasks with <=3 runs vs >=5 runs)")
for m in models:
    lo = [p for k, v in by[m].items() if len(v) <= 3 for p, _ in v]; hi = [p for k, v in by[m].items() if len(v) >= 5 for p, _ in v]
    print(f"   {m:15} <=3 runs: {100*mean(lo) if lo else float('nan'):5.1f}% (n={len(lo)})   >=5 runs: {100*mean(hi) if hi else float('nan'):5.1f}% (n={len(hi)})")

def metrics(task_runs, balanced):
    # task_runs: {task: [(passed, q)]}; balanced: each task has total weight 1 split among its runs
    W = {k: (1 / len(v) if balanced else 1.0) for k, v in task_runs.items()}
    tot = sum(W[k] * len(v) for k, v in task_runs.items())
    ps = [(W[k], q) for k, v in task_runs.items() for p, q in v if p]
    fs = [(W[k], q) for k, v in task_runs.items() for p, q in v if not p]
    wp, wf = sum(w for w, _ in ps), sum(w for w, _ in fs)
    return {"pass": 100 * wp / tot, "clean": 100 * sum(w for w, q in ps if q >= th["lucky_max"]) / tot,
            "quality": sum(w * q for w, q in ps) / wp, "lucky": 100 * sum(w for w, q in ps if q < th["lucky_max"]) / wp,
            "unlucky": 100 * sum(w for w, q in fs if q >= th["ideal_min"]) / wf if wf else 0}
print("\n3. All runs pooled vs every task weighted equally (per-run mean over draws)")
print(f"   {'model':15}{'pass':>13}{'clean pass':>15}{'quality':>13}{'lucky':>13}{'unlucky':>13}")
res = {}
for m in models:
    a, b = metrics(by[m], False), metrics(by[m], True); res[m] = (a, b)
    print(f"   {m:15}" + "".join(f"{a[k]:7.1f}→{b[k]:5.1f}" for k in ("pass", "clean", "quality", "lucky", "unlucky")))
for key in ("clean", "quality"):
    oa = sorted(models, key=lambda m: -res[m][0][key]); ob = sorted(models, key=lambda m: -res[m][1][key])
    print(f"   order by {key}: pooled {oa}\n   {'':16}balanced {ob}")

print("\n4. Attempts per task needed: sample k runs per task (with replacement when a task has fewer), 1000 times; task-balanced clean pass rate")
rng = random.Random(0)
full = {m: res[m][1]["clean"] for m in models}
order_full = sorted(models, key=lambda m: -full[m])
for kk in (1, 2, 3, 5, 10):
    sds, exact, swaps = [], 0, []
    samples = {m: [] for m in models}
    for _ in range(1000):
        vals = {}
        for m in models:
            tr = {k: [rng.choice(v) for _ in range(kk)] for k, v in by[m].items()}
            vals[m] = metrics(tr, True)["clean"]; samples[m].append(vals[m])
        o = sorted(models, key=lambda m: -vals[m]); exact += o == order_full
        swaps.append(sum((vals[a] - vals[b]) * (full[a] - full[b]) < 0 for i, a in enumerate(models) for b in models[i+1:]))
    print(f"   k={kk:2}: SD of clean pass rate {mean(pstdev(v) for v in samples.values()):4.1f} pts (max {max(pstdev(v) for v in samples.values()):4.1f}); "
          f"same full order {100*exact/1000:3.0f}%; mean pairs swapped {mean(swaps):.2f} of 28")
