"""Tier of every passing run (v1.1 and v1.2), with the Different route split; shared by the validation analyses."""
import csv, collections
from statistics import mean
S = "/private/tmp/claude-501/-Users-priyam-Project-agentlens/98800c9c-0218-4ff5-b6bb-bcc73d26bb3c/scratchpad/"
REPO = "/Users/priyam/Project/agentlens-fix/"
CUT = {"v1.1": (58, 78), "v1.2": (60, 79)}

def _scores(path, model=None):
    q, loc = collections.defaultdict(list), {}
    for r in csv.DictReader(open(path)):
        tid = r["trajectory_id"]
        if model:
            task, i = tid.split("#"); tid = f"attempt-{int(i) // 47 + 1}/{task}"
        k = (r.get("model") or model, tid); q[k].append(float(r["quality_score"])); loc[k] = r["location_score"]
    return {k: (mean(v), loc[k]) for k, v in q.items()}

SCORES = {"v1.1": {**_scores(REPO + "leaderboard/results/v1.1_scores.csv"), **_scores(S + "gpt-5.6-sol-v11-scores.csv", "gpt-5.6-sol")},
          "v1.2": {**_scores(S + "v11_split_reads_scores.csv"), **_scores(S + "gpt-5.6-sol-split-reads-scores.csv", "gpt-5.6-sol")}}
IND = {(r["model"], r["trajectory_id"]): r for r in csv.DictReader(open(S + "validation/indicators.csv"))}
runs, passes = collections.Counter(), collections.Counter()
for r in csv.DictReader(open(REPO + "agentlens-bench/annotations/trajectories.csv")):
    runs[(r["model"], r["task_id"])] += 1; passes[(r["model"], r["task_id"])] += r["passed"] == "True"
seen = set()
for r in csv.DictReader(open(S + "gpt-5.6-sol-v11-scores.csv")):
    k = r["trajectory_id"]
    if k in seen: continue
    seen.add(k); t = k.split("#")[0]; runs[("gpt-5.6-sol", t)] += 1; passes[("gpt-5.6-sol", t)] += r["passed"] == "True"

def tier(version, key):
    q, loc = SCORES[version][key]
    lucky_max, ideal_min = CUT[version]
    if q >= ideal_min: return "Ideal"
    if q >= lucky_max: return "Solid"
    task = IND[key]["task"]
    steady = passes[(key[0], task)] / runs[(key[0], task)] >= 0.8
    located = loc not in ("", None) and float(loc) >= 99.9
    return "Different route" if located and steady else "Lucky"
