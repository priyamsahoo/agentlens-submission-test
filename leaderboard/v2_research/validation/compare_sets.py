"""Compare differential tests written by gpt-5.6-sol and by Claude on the same patches."""
import csv, collections
from statistics import mean
from tiers import SCORES, tier, IND

def load(path):
    out, per_task = {}, {}
    for r in csv.DictReader(open(path)):
        per_task.setdefault(r["task"], (int(r["tests_kept"]), int(r["issue_tests"])))
        if r["official_pass"] == "False": continue
        k = (r["model"], r["trajectory_id"])
        if k not in SCORES["v1.1"] or k not in IND: continue
        out[k] = {"task": r["task"], "model": r["model"], "wrong": int(r["fails_issue"]) > 0}
    return out, per_task

G, gt = load("diffsummary.csv"); C, ct = load("diffsummary_claude.csv")
usable = lambda t: t[1] > 0
print("tasks with issue-revealing tests: gpt", sum(map(usable, gt.values())), "| claude", sum(map(usable, ct.values())),
      "| both", sum(usable(gt[t]) and usable(ct.get(t, (0, 0))) for t in gt))
print("mean kept/issue tests per task: gpt %.1f/%.1f | claude %.1f/%.1f" % (
    mean(v[0] for v in gt.values()), mean(v[1] for v in gt.values()), mean(v[0] for v in ct.values()), mean(v[1] for v in ct.values())))
keys = [k for k in G if k in C and usable(gt[G[k]["task"]]) and usable(ct[C[k]["task"]])]
a = sum(G[k]["wrong"] and C[k]["wrong"] for k in keys); b = sum(G[k]["wrong"] and not C[k]["wrong"] for k in keys)
c = sum(not G[k]["wrong"] and C[k]["wrong"] for k in keys); d = len(keys) - a - b - c
po = (a + d) / len(keys); pg = (a + b) / len(keys); pc = (a + c) / len(keys)
pe = pg * pc + (1 - pg) * (1 - pc)
print(f"\n{len(keys)} patches on tasks both sets can judge")
print(f"  wrong by both {a}, gpt only {b}, claude only {c}, neither {d}")
print(f"  wrong rate: gpt {100*pg:.1f}%, claude {100*pc:.1f}%; agreement {100*po:.1f}%, Cohen's kappa {(po-pe)/(1-pe):.2f}")
print("\nwrong-patch rate by model (same patches):  gpt tests | claude tests | either")
for m in sorted({G[k]["model"] for k in keys}):
    x = [k for k in keys if G[k]["model"] == m]
    print(f"  {m:22} n={len(x):>4}   {100*mean(G[k]['wrong'] for k in x):5.1f}% | {100*mean(C[k]['wrong'] for k in x):5.1f}% | "
          f"{100*mean(G[k]['wrong'] or C[k]['wrong'] for k in x):5.1f}%")
print("\nwrong-patch rate by v1.1 tier:  gpt tests | claude tests | either")
for tt in ("Ideal", "Solid", "Different route", "Lucky"):
    x = [k for k in keys if tier("v1.1", k) == tt]
    if x:
        print(f"  {tt:16} n={len(x):>4}   {100*mean(G[k]['wrong'] for k in x):5.1f}% | {100*mean(C[k]['wrong'] for k in x):5.1f}% | "
              f"{100*mean(G[k]['wrong'] or C[k]['wrong'] for k in x):5.1f}%")
