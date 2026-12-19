"""Evaluate leaderboard version 1.1 (quality = 0.75 reference + 0.25 edit location) against version 1.

Uses the production scores (leaderboard/results/v1_scores.csv and
v1.1_scores.csv), the dataset annotations (run length), and the 50-run judge
labels. Reports, per score:

  length bias        within-task rank correlation with run length: all passing runs,
                     and passing runs that reproduced and verified (v1.1 flags)
  pass/fail AUC      within task, outcome-free scores
  draw spread        mean within-run SD across the five draws
  bootstrap          task-level 95% CIs for the v1 -> v1.1 reference changes
  judges             Spearman with the judges' mean score, Lucky AUC (consensus labels);
                     the judges were told to reward reproduction and verification,
                     so this favours verification-heavy runs
  ranking            model order, Kendall tau vs v1 and vs the judges' order
  coverage           passes with no detected edit, core fallbacks, and passes whose
                     edits overlap no known fix
  tiers              reference-score cutoffs that keep v1's pooled tier shares

Standard library only.

Usage:
    python leaderboard/v2_research/evaluate_v11.py
"""

from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from analyze_variants import auc, kendall, pearson, ranks  # noqa: E402

RES = ROOT / "leaderboard" / "results"


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def main() -> None:
    ann = {r["trajectory_id"]: r for r in csv.DictReader((ROOT / "agentlens-bench" / "annotations" / "trajectories.csv").open(encoding="utf-8"))}
    v1d, qd, refd = defaultdict(list), defaultdict(list), defaultdict(list)
    loc, core_fb = {}, Counter()
    for r in csv.DictReader((RES / "v1_scores.csv").open(encoding="utf-8")):
        p = r["passed"] == "True"
        v1d[r["trajectory_id"]].append((float(r["quality_score"]) - (10 if p else 0)) / 0.9)
    for r in csv.DictReader((RES / "v1.1_scores.csv").open(encoding="utf-8")):
        t = r["trajectory_id"]
        qd[t].append(float(r["quality_score"]))
        refd[t].append(float(r["reference_score"]))
        loc[t] = None if r["location_score"] == "" else float(r["location_score"])
        core_fb[r["core_fallback"] or "none"] += 1
    v1 = {t: mean(v) for t, v in v1d.items()}
    ref = {t: mean(v) for t, v in refd.items()}
    q11 = {t: mean(v) for t, v in qd.items()}
    passing = [t for t in ann if ann[t]["passed"] == "True"]
    by_task = defaultdict(list)
    for t in ann:
        by_task[ann[t]["task_id"]].append(t)
    tasks = sorted(by_task)

    def lrho(sc, ids):
        bt = defaultdict(list)
        for t in ids:
            if sc.get(t) is not None:
                bt[ann[t]["task_id"]].append(t)
        xs, ys = [], []
        for ts in bt.values():
            if len(ts) >= 3:
                a, b = ranks([sc[t] for t in ts]), ranks([float(ann[t]["n_states"]) for t in ts])
                xs += [v - mean(a) for v in a]
                ys += [v - mean(b) for v in b]
        return pearson(xs, ys) if xs else float("nan")

    def tauc(sc, tset):
        vals = []
        for tk in tset:
            pos = [sc[t] for t in by_task[tk] if ann[t]["passed"] == "True" and sc.get(t) is not None]
            neg = [sc[t] for t in by_task[tk] if ann[t]["passed"] != "True" and sc.get(t) is not None]
            if len(pos) >= 3 and len(neg) >= 3:
                vals.append(auc(pos, neg))
        return mean(vals) if vals else float("nan")

    print("Score                  length bias   pass-fail AUC   draw spread")
    for name, sc, spread in (("v1 quality", v1, mean(pstdev(v1d[t]) for t in passing)),
                             ("v1.1 quality", q11, mean(pstdev(qd[t]) for t in passing)),
                             ("  reference part", ref, mean(pstdev(refd[t]) for t in passing)),
                             ("  edit-location part", loc, 0.0)):
        print(f"{name:22}{lrho(sc, passing):+12.2f}{tauc(sc, tasks):16.2f}{spread:14.2f}")
    both = [t for t in passing if loc[t] is not None]
    print(f"corr(reference, edit location) on passing runs: {spearman([ref[t] for t in both], [loc[t] for t in both]):.2f}")

    rng = random.Random(0)
    d_len, d_auc = [], []
    pset = set(passing)
    for _ in range(2000):
        sample = [rng.choice(tasks) for _ in tasks]
        ids = [t for tk in sample for t in by_task[tk] if t in pset]
        d_len.append(lrho(q11, ids) - lrho(v1, ids))
        d_auc.append(tauc(q11, sample) - tauc(v1, sample))
    for label, vals in (("length bias", d_len), ("pass-fail AUC", d_auc)):
        vals = sorted(v for v in vals if v == v)
        print(f"bootstrap v1 -> v1.1 quality, {label}: {mean(vals):+.2f} [{vals[int(.025 * len(vals))]:+.2f}, {vals[int(.975 * len(vals))]:+.2f}]")

    # judges
    key = {r["sample_id"]: r for r in csv.DictReader((HERE / "labeling" / "key.csv").open(encoding="utf-8"))}
    J = defaultdict(dict)
    for j in ("opus", "fable"):
        for f in sorted((HERE / "labeling" / "labels" / j).glob("batch_*.json")):
            for x in json.loads(f.read_text(encoding="utf-8")):
                J[x["sample_id"]][j] = x
    sids = sorted(key)
    jm = {s: mean(float(J[s][j]["process_score"]) for j in J[s]) for s in sids}
    lucky = {s for s in sids if key[s]["passed"] == "True" and all(J[s][j]["label"] == "lucky" for j in J[s])}
    lab_pass = [s for s in sids if key[s]["passed"] == "True"]
    print("\nAgreement with the two LLM judges (50 labelled runs)")
    for name, sc in (("v1 quality", v1), ("v1.1 quality", q11), ("  reference part", ref), ("  edit-location part", loc)):
        ids = [s for s in sids if sc.get(key[s]["trajectory_id"]) is not None]
        rho = spearman([sc[key[s]["trajectory_id"]] for s in ids], [jm[s] for s in ids])
        lp = [s for s in lab_pass if sc.get(key[s]["trajectory_id"]) is not None]
        lauc = auc([sc[key[s]["trajectory_id"]] for s in lp if s not in lucky], [sc[key[s]["trajectory_id"]] for s in lp if s in lucky])
        print(f"   {name:20} Spearman {rho:.2f} | Lucky AUC {lauc:.2f} (n={len(lp)} passes, {len(lucky & set(lp))} judge-Lucky)")

    # ranking
    jmodel = defaultdict(list)
    for s in lab_pass:
        jmodel[key[s]["model"]].append(jm[s])
    jrank = {m: mean(v) for m, v in jmodel.items()}

    def mq(sc):
        d = defaultdict(list)
        for t in passing:
            if sc.get(t) is not None:
                d[ann[t]["model"]].append(sc[t])
        return {m: mean(v) for m, v in d.items()}

    print("\nModel order")
    base = mq(v1)
    for name, sc in (("v1 quality", v1), ("v1.1 quality", q11), ("  reference part", ref), ("  edit-location part", loc)):
        q = mq(sc)
        order = ", ".join(f"{m} {v:.1f}" for m, v in sorted(q.items(), key=lambda kv: -kv[1]))
        print(f"   {name:20} tau vs v1 {kendall(q, base):.2f}, vs judges {kendall(q, jrank):.2f}\n      {order}")

    noedit = Counter(ann[t]["model"] for t in passing if loc[t] is None)
    print(f"\nPasses with no detected edit (scored on the reference alone): {sum(noedit.values())} {dict(noedit)}")
    print(f"Core fallback (run-draws): {dict(core_fb)}")
    off = defaultdict(list)
    for t in passing:
        if loc[t] is not None:
            off[ann[t]["model"]].append(loc[t] == 0)
    print("Passes with edit location 0 (no overlap with any known fix): " + ", ".join(
        f"{m} {100 * mean(v):.1f}%" for m, v in sorted(off.items(), key=lambda kv: -mean(kv[1]))))
    fail_loc = [loc[t] for t in ann if ann[t]["passed"] != "True" and loc[t] is not None]
    print(f"   failing runs: {100 * mean(x == 0 for x in fail_loc):.1f}% edited none; mean edit location "
          f"passing {mean(loc[t] for t in passing if loc[t] is not None):.1f} vs failing {mean(fail_loc):.1f}")
    fr = [m for m in mq(q11) if m in ("opus-4.5", "opus-4.6", "gpt-5.2-codex", "gpt-5.3-codex")]
    for name, sc in (("v1", v1), ("v1.1", q11)):
        q = mq(sc)
        print(f"frontier - older gap, {name}: {mean(q[m] for m in fr) - mean(v for m, v in q.items() if m not in fr):+.1f}")

    v1_pass = [x for t in passing for x in [(q * 0.9 + 10) for q in v1d[t]]]
    v1_fail = [x for t in ann if ann[t]["passed"] != "True" for x in v1d[t]]
    shares = (sum(x < 47 for x in v1_pass) / len(v1_pass), sum(x >= 70 for x in v1_pass) / len(v1_pass),
              sum(x * 0.9 >= 40 for x in v1_fail) / len(v1_fail))
    rp = [x for t in passing for x in qd[t]]
    rf = [x for t in ann if ann[t]["passed"] != "True" for x in qd[t]]
    pick = lambda xs, share, below: min(range(101), key=lambda T: abs((sum(x < T for x in xs) if below else sum(x >= T for x in xs)) / len(xs) - share))
    tl, ti, tp = pick(rp, shares[0], True), pick(rp, shares[1], False), pick(rf, shares[2], False)
    print(f"\nTier cutoffs on the v1.1 quality score (v1 shares Lucky {shares[0]:.3f}, Ideal {shares[1]:.3f}, Partial-fail {shares[2]:.3f}): "
          f"Lucky < {tl}, Ideal >= {ti}, Partial-fail >= {tp}")
    print(f"   resulting shares: Lucky {sum(x < tl for x in rp) / len(rp):.3f}, Ideal {sum(x >= ti for x in rp) / len(rp):.3f}, "
          f"Partial-fail {sum(x >= tp for x in rf) / len(rf):.3f}")


if __name__ == "__main__":
    main()
