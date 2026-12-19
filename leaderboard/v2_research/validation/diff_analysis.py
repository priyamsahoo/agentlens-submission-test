"""Differential tests: does the quality score predict wrong patches; tiers; combined 'truly lucky' label."""
import csv, collections, random, json, glob, sys
from statistics import mean
from tiers import SCORES, tier, IND
rows = []
for r in csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "diffsummary.csv")):
    if r["official_pass"] == "False": continue
    k = (r["model"], r["trajectory_id"])
    if k not in SCORES["v1.1"] or k not in IND: continue
    rows.append({"task": r["task"], "model": r["model"], "k": k, "wrong": int(r["fails_issue"]) > 0, "wrong_any": int(r["fails_kept"]) > 0,
                 "q11": SCORES["v1.1"][k][0], "q12": SCORES["v1.2"][k][0], "t11": tier("v1.1", k), "t12": tier("v1.2", k)})
def boot(xs, f, n=2000):
    by = collections.defaultdict(list)
    for r in xs: by[r["task"]].append(r)
    ts = sorted(by); rng = random.Random(0); out = []
    for _ in range(n):
        v = f([r for t in (rng.choice(ts) for _ in ts) for r in by[t]])
        if v == v: out.append(v)
    out.sort(); return out[int(.025*len(out))], out[int(.975*len(out))]
def auroc(x, q, lab):
    b = [r[q] for r in x if r[lab]]; g = [r[q] for r in x if not r[lab]]
    return mean((p < n) + 0.5 * (p == n) for p in b for n in g) if b and g else float("nan")
print(f"{len(rows)} patches; wrong (fail an issue test) {sum(r['wrong'] for r in rows)} ({100*mean(r['wrong'] for r in rows):.1f}%)")
for v, q, t in (("v1.1", "q11", "t11"), ("v1.2", "q12", "t12")):
    lo, hi = boot(rows, lambda x: auroc(x, q, "wrong"))
    print(f"\n{v}: AUROC, score predicts a wrong patch {auroc(rows, q, 'wrong'):.2f} [{lo:.2f}, {hi:.2f}]")
    for tt in ("Ideal", "Solid", "Different route", "Lucky"):
        x = [r for r in rows if r[t] == tt]
        if not x: continue
        l, h = boot(rows, lambda xs: mean(r["wrong"] for r in xs if r[t] == tt) if any(r[t] == tt for r in xs) else float("nan"))
        print(f"   {tt:16}{len(x):>5} patches, wrong {100*mean(r['wrong'] for r in x):5.1f}%  [{100*l:.1f}, {100*h:.1f}]")
print("\nwrong-patch rate by model:", ", ".join(f"{m} {100*mean(r['wrong'] for r in rows if r['model']==m):.0f}% (n={sum(r['model']==m for r in rows)})" for m in sorted({r['model'] for r in rows}, key=lambda m: -mean(r['wrong'] for r in rows if r['model']==m))))
# combined label on the judged sample: wrong patch OR judged bad process
key = {s["sample_id"]: s for s in json.load(open("judge_key.json"))}
J = collections.defaultdict(dict)
for judge in ("opus", "sonnet"):
    for f in glob.glob(f"labels/{judge}/batch_*.json"):
        for x in json.load(open(f)): J[x["sample_id"]][judge] = x
wrong_by = {r["k"]: r["wrong"] for r in rows}
comb = []
for s, kk in key.items():
    k = (kk["model"], kk["trajectory_id"])
    if k not in wrong_by: continue
    bad = mean([J[s]["opus"]["score"], J[s]["sonnet"]["score"]]) <= 2.5
    comb.append({"task": kk["task"], "q11": SCORES["v1.1"][k][0], "q12": SCORES["v1.2"][k][0], "lucky": bad or wrong_by[k], "bad": bad, "wrong": wrong_by[k], "t11": kk["tier_v11"]})
print(f"\njudged sample with differential tests: {len(comb)} runs; truly lucky (wrong patch or bad process) {sum(r['lucky'] for r in comb)}")
for q in ("q11", "q12"):
    lo, hi = boot(comb, lambda x: auroc(x, q, "lucky"))
    print(f"AUROC {q} predicts truly lucky: {auroc(comb, q, 'lucky'):.2f} [{lo:.2f}, {hi:.2f}]")
for tt in ("Ideal", "Solid", "Different route", "Lucky"):
    x = [r for r in comb if r["t11"] == tt]
    print(f"   {tt:16}{len(x):>4} runs: truly lucky {100*mean(r['lucky'] for r in x):.0f}% (wrong {100*mean(r['wrong'] for r in x):.0f}%, bad process {100*mean(r['bad'] for r in x):.0f}%)")
