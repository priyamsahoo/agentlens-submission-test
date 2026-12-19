"""Blind process review: agreement, ratings by tier, and whether the quality score predicts a bad process."""
import json, glob, collections, random
from statistics import mean
from tiers import IND, SCORES, tier
V = "/private/tmp/claude-501/-Users-priyam-Project-agentlens/98800c9c-0218-4ff5-b6bb-bcc73d26bb3c/scratchpad/validation/"
key = {s["sample_id"]: s for s in json.load(open(V + "judge_key.json"))}
J = collections.defaultdict(dict)
for judge in ("opus", "sonnet"):
    for f in sorted(glob.glob(V + f"labels/{judge}/batch_*.json")):
        for x in json.load(open(f)):
            J[x["sample_id"]][judge] = x
both = [s for s in key if len(J[s]) == 2]
print(f"labelled by both judges: {len(both)} of {len(key)}")
# agreement
sa = [J[s]["opus"]["score"] for s in both]; sb = [J[s]["sonnet"]["score"] for s in both]
la = [J[s]["opus"]["label"] for s in both]; lb = [J[s]["sonnet"]["label"] for s in both]
po = mean(a == b for a, b in zip(la, lb)); cats = ("earned", "inefficient", "lucky")
pe = sum((la.count(c) / len(la)) * (lb.count(c) / len(lb)) for c in cats)
print(f"label agreement {100*po:.0f}% (Cohen's kappa {(po - pe) / (1 - pe):.2f}); scores within 1 point {100*mean(abs(a-b) <= 1 for a, b in zip(sa, sb)):.0f}%")
pop = collections.Counter(tier("v1.1", k) for k in IND if k in SCORES["v1.1"])
rows = []
for s in both:
    k = (key[s]["model"], key[s]["trajectory_id"])
    js = mean([J[s]["opus"]["score"], J[s]["sonnet"]["score"]])
    bad = js <= 2.5                                # judges, on average, see trial and error / chaos
    rows.append({"s": s, "model": k[0], "task": key[s]["task"], "tier11": key[s]["tier_v11"], "tier12": tier("v1.2", k),
                 "q11": SCORES["v1.1"][k][0], "q12": SCORES["v1.2"][k][0], "judge": js, "bad": bad,
                 "w": pop[key[s]["tier_v11"]] / 40})
def boot(xs, f, n=2000):
    by = collections.defaultdict(list)
    for r in xs: by[r["task"]].append(r)
    ts = sorted(by); rng = random.Random(0); out = []
    for _ in range(n):
        v = f([r for t in (rng.choice(ts) for _ in ts) for r in by[t]])
        if v == v: out.append(v)
    out.sort(); return out[int(.025*len(out))], out[int(.975*len(out))]
print(f"\n{'tier (v1.1)':16}{'runs':>5}{'judge score':>14}{'judged bad':>12}  95% CI")
for t in ("Ideal", "Solid", "Different route", "Lucky"):
    x = [r for r in rows if r["tier11"] == t]
    lo, hi = boot(x, lambda v: mean(r["bad"] for r in v) if v else float("nan"))
    print(f"{t:16}{len(x):>5}{mean(r['judge'] for r in x):>14.2f}{100*mean(r['bad'] for r in x):>11.0f}%  [{100*lo:.0f}, {100*hi:.0f}]")
def auroc(x, q):
    b = [r[q] for r in x if r["bad"]]; g = [r[q] for r in x if not r["bad"]]
    return mean((p < n) + 0.5 * (p == n) for p in b for n in g) if b and g else float("nan")
for q in ("q11", "q12"):
    lo, hi = boot(rows, lambda v: auroc(v, q))
    print(f"AUROC, {q} predicts judged-bad process: {auroc(rows, q):.2f} [{lo:.2f}, {hi:.2f}]")
# weighted Youden cutoff (weights restore the tiers' real sizes)
for q in ("q11", "q12"):
    B = sum(r["w"] for r in rows if r["bad"]); G = sum(r["w"] for r in rows if not r["bad"])
    best = max(range(40, 90), key=lambda c: sum(r["w"] for r in rows if r["bad"] and r[q] < c) / B - sum(r["w"] for r in rows if not r["bad"] and r[q] < c) / G)
    hit = sum(r["w"] for r in rows if r["bad"] and r[q] < best) / B; fa = sum(r["w"] for r in rows if not r["bad"] and r[q] < best) / G
    print(f"weighted Youden cutoff on {q}: {best} (catches {100*hit:.0f}% of judged-bad, flags {100*fa:.0f}% of the rest)")
print("\nmean judge score by model:", ", ".join(f"{m} {mean(r['judge'] for r in rows if r['model'] == m):.2f}" for m in sorted({r['model'] for r in rows})))
print("Different route vs Lucky, judged bad:", f"{100*mean(r['bad'] for r in rows if r['tier11']=='Different route'):.0f}% vs {100*mean(r['bad'] for r in rows if r['tier11']=='Lucky'):.0f}%")
