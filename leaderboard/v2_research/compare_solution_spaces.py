"""Compare scores under the v1 solution space and frontier-only solution spaces.

Reads results/components.csv (v1 donors) and results/components_frontier_<x>.csv
(frontier_references.py) and reports, for the v1 score, the core2 score and the
core2 + rubric blend: each model's mean outcome-free process score over passing
runs, the within-task length bias, pass/fail AUC within task, and the change per
model when the solution space moves from v1 to frontier-only.

Standard library only.

Usage:
    python leaderboard/v2_research/compare_solution_spaces.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from statistics import mean

from analyze_variants import FRONTIER
from combine import RES, evaluate, per_draw_scores

SPACES = {"v1 donors": "components.csv", "frontier, excl. model": "components_frontier_model.csv",
          "frontier, excl. family": "components_frontier_family.csv"}


def main() -> None:
    rubric = {r["trajectory_id"]: r for r in csv.DictReader((RES / "rubric.csv").open(encoding="utf-8"))}
    runs = {t: {"task_id": r["task_id"], "model": r["model"], "passed": r["passed"] == "True", "n_states": r["n_states"],
                "verified": r["verified"] == "True", "reproduced": r["reproduced"] == "True"} for t, r in rubric.items()}
    results = {}
    for space, fname in SPACES.items():
        draws = per_draw_scores(list(csv.DictReader((RES / fname).open(encoding="utf-8"))))
        methods = defaultdict(dict)
        for tid, by in draws.items():
            methods["v1 score"][tid] = mean(by["v1"].values())
            methods["core2"][tid] = mean(by["core2"].values())
            methods["core2 + rubric"][tid] = mean(0.5 * v + 0.5 * float(rubric[tid]["rubric"]) for v in by["core2"].values())
        zero = {t: 0.0 for t in runs}
        results[space] = {m: evaluate(s, zero, runs) for m, s in methods.items()}

    models = sorted(runs[t]["model"] for t in runs)
    models = sorted(set(models), key=lambda m: -results["v1 donors"]["core2 + rubric"]["model_quality"][m])
    for m in ("v1 score", "core2", "core2 + rubric"):
        print(f"\n{m}: process score of passing runs (change vs v1 donors)")
        print(f"{'model':16}" + "".join(f"{s:>24}" for s in SPACES))
        for mo in models:
            base = results["v1 donors"][m]["model_quality"][mo]
            cells = [f"{base:24.1f}"] + [
                f"{results[s][m]['model_quality'][mo]:16.1f} ({results[s][m]['model_quality'][mo] - base:+.1f})"
                for s in list(SPACES)[1:]]
            print(f"{mo + (' *' if mo in FRONTIER else ''):16}" + "".join(cells))
        for k, label in (("len_rho", "length bias"), ("auc_within_task", "pass/fail AUC (task)"), ("gap", "frontier - older")):
            print(f"{label:16}" + "".join(f"{results[s][m][k]:24.2f}" for s in SPACES))


if __name__ == "__main__":
    main()
