"""Validation of the Lucky tier and the Different route split against broader developer tests."""
import csv, collections, random, sys
from statistics import mean
S = "/private/tmp/claude-501/-Users-priyam-Project-agentlens/98800c9c-0218-4ff5-b6bb-bcc73d26bb3c/scratchpad/"
REPO = "/Users/priyam/Project/agentlens-fix/"
TASKS = sorted({r["task_id"] for r in csv.DictReader(open(REPO + "agentlens-bench/annotations/tasks.csv"))})

def scores(path, model=None):
    q, loc, out = collections.defaultdict(list), {}, {}
    for r in csv.DictReader(open(path)):
        tid = r["trajectory_id"]
        if model:      # submission rows "task#i": 47 runs per attempt in task order
            task, i = tid.split("#"); tid = f"attempt-{int(i) // 47 + 1}/{task}"
        q[(r.get("model") or model, tid)].append(float(r["quality_score"]))
        loc[(r.get("model") or model, tid)] = r["location_score"]
    return {k: (mean(v), loc[k]) for k, v in q.items()}

V11 = {**scores(REPO + "leaderboard/results/v1.1_scores.csv"), **scores(S + "gpt-5.6-sol-v11-scores.csv", "gpt-5.6-sol")}
V12 = {**scores(S + "v11_split_reads_scores.csv"), **scores(S + "gpt-5.6-sol-split-reads-scores.csv", "gpt-5.6-sol")}
CUT = {"v1.1": (58, 78), "v1.2": (60, 79)}

# task consistency: share of a model's runs on the task that pass
ann = list(csv.DictReader(open(REPO + "agentlens-bench/annotations/trajectories.csv")))
runs, passes = collections.Counter(), collections.Counter()
for r in ann:
    runs[(r["model"], r["task_id"])] += 1; passes[(r["model"], r["task_id"])] += r["passed"] == "True"
for r in csv.DictReader(open(S + "gpt-5.6-sol-v11-scores.csv")):
    pass
new_pass = collections.Counter(); 
import json
summary = list(csv.DictReader(open(S + "validation/summary.csv")))
for r in summary:
    pass
# gpt-5.6-sol: 5 runs per task; passes from its scores file (passed column)
seen = set()
for r in csv.DictReader(open(S + "gpt-5.6-sol-v11-scores.csv")):
    task, i = r["trajectory_id"].split("#")
    if (task, i) in seen: continue
    seen.add((task, i)); runs[("gpt-5.6-sol", task)] += 1; passes[("gpt-5.6-sol", task)] += r["passed"] == "True"

def rows(version):
    out = []
    for r in summary:
        if r["official_pass"] != "True":
            continue
        key = (r["model"], r["trajectory_id"])
        if key not in (V11 if version == "v1.1" else V12):
            continue
        q, loc = (V11 if version == "v1.1" else V12)[key]
        lucky_max, ideal_min = CUT[version]
        steady = passes[(r["model"], r["task"])] / runs[(r["model"], r["task"])] >= 0.8
        located = loc not in ("", None) and float(loc) >= 99.9
        tier = "Ideal" if q >= ideal_min else ("Solid" if q >= lucky_max else ("Different route" if located and steady else "Lucky"))
        out.append({"task": r["task"], "model": r["model"], "q": q, "fp": r["false_pass"] == "True", "tier": tier})
    return out

def auroc(rs):
    fp = [r["q"] for r in rs if r["fp"]]; ok = [r["q"] for r in rs if not r["fp"]]
    if not fp or not ok: return float("nan")
    return mean((a < b) + 0.5 * (a == b) for a in fp for b in ok)   # P(false pass scores lower)

def youden(rs):
    fp = [r["q"] for r in rs if r["fp"]]; ok = [r["q"] for r in rs if not r["fp"]]
    best = max(range(30, 95), key=lambda c: sum(x < c for x in fp) / len(fp) - sum(x < c for x in ok) / len(ok))
    return best, sum(x < best for x in fp) / len(fp), sum(x < best for x in ok) / len(ok)

def boot(rs, f, n=2000):
    by = collections.defaultdict(list)
    for r in rs: by[r["task"]].append(r)
    ts = sorted(by); rng = random.Random(0); vals = []
    for _ in range(n):
        sample = [r for t in (rng.choice(ts) for _ in ts) for r in by[t]]
        v = f(sample)
        if v == v: vals.append(v)
    vals.sort(); return vals[int(.025 * len(vals))], vals[int(.975 * len(vals))]

for version in ("v1.1", "v1.2"):
    rs = rows(version)
    nfp = sum(r["fp"] for r in rs)
    a = auroc(rs); lo, hi = boot(rs, auroc)
    c, hit, fa = youden(rs)
    print(f"\n=== {version}: {len(rs)} validated passing patches, {nfp} false passes ({100 * nfp / len(rs):.1f}%)")
    print(f"AUROC (false passes score lower than robust passes): {a:.2f} [{lo:.2f}, {hi:.2f}]")
    print(f"Youden cutoff: {c} -> catches {100 * hit:.0f}% of false passes, flags {100 * fa:.0f}% of robust passes")
    print(f"{'tier':16}{'patches':>8}{'false passes':>14}{'rate':>8}{'95% CI':>16}")
    for tier in ("Ideal", "Solid", "Different route", "Lucky"):
        t = [r for r in rs if r["tier"] == tier]
        if not t: continue
        rate = lambda x: mean(r["fp"] for r in x if r["tier"] == tier) if any(r["tier"] == tier for r in x) else float("nan")
        l, h = boot(rs, rate)
        print(f"{tier:16}{len(t):>8}{sum(r['fp'] for r in t):>14}{100 * mean(r['fp'] for r in t):>7.1f}%{f'[{100*l:.1f}, {100*h:.1f}]':>16}")
    by_model = collections.defaultdict(list)
    for r in rs: by_model[r["model"]].append(r["fp"])
    print("false-pass rate by model:", ", ".join(f"{m} {100 * mean(v):.1f}% (n={len(v)})" for m, v in sorted(by_model.items(), key=lambda kv: -mean(kv[1]))))
