"""Clean pass rate and Unlucky fails on the version 1.1 baseline scores (FINDINGS section 14).

Reports:

  flips          pairs of models ordered differently by pass rate and by
                 (a) clean pass rate, (b) quality
  Unlucky fails  failing runs (mean over the five draws) at or above the Ideal
                 cutoff, and at or above the median passing run, per model

Standard library only. Needs leaderboard/results/v1.1_scores.csv.

Usage:
    python leaderboard/v2_research/clean_pass.py
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
LB = ROOT / "leaderboard"


def main() -> None:
    v = json.loads((LB / "versions.json").read_text(encoding="utf-8"))
    th = next(x for x in v["versions"] if x["id"] == "v1.1")["thresholds"]
    rows = list(csv.DictReader((LB / "results" / "v1.1_scores.csv").open(encoding="utf-8")))
    model = {r["trajectory_id"]: r["model"] for r in rows}
    passed = {r["trajectory_id"]: r["passed"] == "True" for r in rows}
    q = defaultdict(list)
    for r in rows:
        q[r["trajectory_id"]].append(float(r["quality_score"]))
    Q = {t: mean(x) for t, x in q.items()}

    by_draw = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_draw[r["model"]][r["draw"]].append(r)
    stats = {}
    for m, draws in by_draw.items():
        cp, qual = [], []
        for d in draws.values():
            ps = [float(r["quality_score"]) for r in d if r["passed"] == "True"]
            cp.append(100 * sum(x >= th["lucky_max"] for x in ps) / len(d))
            qual.append(mean(ps))
        runs = [t for t in Q if model[t] == m]
        stats[m] = {"pass": 100 * mean(passed[t] for t in runs), "clean": mean(cp), "quality": mean(qual)}

    pairs = list(combinations(sorted(stats), 2))
    def flips(key):
        return sum((stats[a]["pass"] - stats[b]["pass"]) * (stats[a][key] - stats[b][key]) < 0 for a, b in pairs)
    print(f"Pairs ordered differently from pass rate: clean pass rate {flips('clean')} of {len(pairs)}, "
          f"quality {flips('quality')} of {len(pairs)}")
    print(f"\n{'model':16}{'pass %':>8}{'clean %':>9}{'quality':>9}")
    for m, s in sorted(stats.items(), key=lambda kv: -kv[1]["clean"]):
        print(f"{m:16}{s['pass']:8.1f}{s['clean']:9.1f}{s['quality']:9.1f}")

    fails = [t for t in Q if not passed[t]]
    med = median(Q[t] for t in Q if passed[t])
    print(f"\nFailing runs: {len(fails)}. At or above the Ideal cutoff ({th['ideal_min']}): "
          f"{sum(Q[t] >= th['ideal_min'] for t in fails)}; at or above the median passing run ({med:.1f}): "
          f"{sum(Q[t] >= med for t in fails)}")
    print(f"{'model':16}{'fails':>6}{'>= Ideal':>10}{'>= median':>11}{'% of fails':>11}")
    for m in sorted(stats):
        f = [t for t in fails if model[t] == m]
        hi = sum(Q[t] >= med for t in f)
        print(f"{m:16}{len(f):6}{sum(Q[t] >= th['ideal_min'] for t in f):10}{hi:11}{100 * hi / len(f):10.1f}%")


if __name__ == "__main__":
    main()
