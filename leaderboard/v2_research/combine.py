"""Build candidate process scores for every run and compare them on the full dataset.

All methods are outcome-free process scores on a 0-100 scale (the 10-point
outcome term is removed and the rest rescaled), so pass/fail separation is not
circular. Reference-based methods are averaged over the five v1 draws.

  v1        the v1 quality score (richest merged-PTA path)
  best      the merged-PTA path the run matches best (matchfirst)
  core2     the 2-of-5 consensus core
  hybrid    coverage, workflow similarity and F1 from the best-matching path,
            stage completeness from the richest path (missing a stage the
            donors share still counts; skipping their detours does not)
  rubric    the reference-free rubric (process_rubric.py)
  mix_a     a * hybrid + (1 - a) * rubric, for a in 0.3, 0.5, 0.7
  mixv1_0.5 0.5 * v1 + 0.5 * rubric
  mixbest_0.5 / mixcore2_0.5   0.5 * best (or core2) + 0.5 * rubric
  *_lc      length-controlled: the within-task slope of the score on log(run
            length), fitted on passing runs, is removed (as in length-controlled
            AlpacaEval); runs are centred within (task, outcome) so group means
            are unchanged
  *_clc     conditionally length-controlled: as _lc, but runs are centred within
            (task, outcome, verified, reproduced), so length is neutralised only
            among runs with the same process; verifying still earns credit even
            though it takes extra steps

Reports, per method: within-task length bias over passing runs (all, and only
runs that both reproduced and verified, where length should not matter), pass/fail AUC
(pooled and averaged within task), within-run SD over draws, the frontier-minus-
older gap among passing runs, and Kendall tau of the model ranking against v1.
Writes results/methods.csv (one row per run) and results/methods_summary.json.

Standard library only. Needs results/components.csv and results/rubric.csv.

Usage:
    python leaderboard/v2_research/combine.py
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

from analyze_variants import FRONTIER, auc, kendall, pearson, ranks

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
ALPHAS = (0.3, 0.5, 0.7)


def free(q: float, passed: bool) -> float:
    """Remove the outcome term from a quality score and rescale to 0-100."""
    return (q - (10.0 if passed else 0.0)) / 0.9


def per_draw_scores(comp: list[dict]) -> dict[str, dict[str, dict[str, float]]]:
    """{trajectory_id: {method: {draw: score}}} for the reference-based methods."""
    by = defaultdict(lambda: defaultdict(dict))
    rows = defaultdict(dict)
    for r in comp:
        rows[(r["trajectory_id"], r["draw"])][r["strategy"]] = r
    for (tid, draw), s in rows.items():
        passed = s["rich"]["passed"] == "True"
        rich, best = s["rich"], s["best"]
        by[tid]["v1"][draw] = free(float(rich["quality_score"]), passed)
        by[tid]["best"][draw] = free(float(best["quality_score"]), passed)
        by[tid]["core2"][draw] = free(float(s["core2"]["quality_score"]), passed)
        hybrid = (0.25 * float(best["coverage"]) + 25 * float(best["coherence"])
                  + 18 * float(rich["stage_completeness"]) + 12 * float(best["workflow_similarity"])
                  + 0.10 * float(best["f1"]))
        by[tid]["hybrid"][draw] = hybrid / 0.9
    return by


def length_control(scores: dict[str, float], runs: dict[str, dict], conditional: bool) -> dict[str, float]:
    """Remove the within-group slope of the score on log(run length).

    Groups are (task, outcome), plus (verified, reproduced) when conditional.
    The slope is pooled over groups of passing runs; each run is centred on its
    group's mean log length, so group means do not move.
    """
    def group(t: str) -> tuple:
        r = runs[t]
        return (r["task_id"], r["passed"]) + ((r["verified"], r["reproduced"]) if conditional else ())

    loglen = {t: math.log(float(runs[t]["n_states"]) + 1) for t in scores}
    groups = defaultdict(list)
    for t in scores:
        groups[group(t)].append(t)
    centre = {g: mean(loglen[t] for t in ts) for g, ts in groups.items()}
    xs, ys = [], []
    for g, ts in groups.items():
        if g[1] and len(ts) >= 3:
            mq = mean(scores[t] for t in ts)
            xs += [loglen[t] - centre[g] for t in ts]
            ys += [scores[t] - mq for t in ts]
    beta = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
    return {t: scores[t] - beta * (loglen[t] - centre[group(t)]) for t in scores}


def _length_rho(scores: dict[str, float], tids: list[str], runs: dict[str, dict]) -> float:
    """Task-demeaned rank correlation of score with run length."""
    by_task = defaultdict(list)
    for t in tids:
        by_task[runs[t]["task_id"]].append(t)
    rq, rl = [], []
    for ts in by_task.values():
        if len(ts) >= 3:
            q, l = ranks([scores[t] for t in ts]), ranks([float(runs[t]["n_states"]) for t in ts])
            rq += [x - mean(q) for x in q]
            rl += [x - mean(l) for x in l]
    return pearson(rq, rl)


def evaluate(scores: dict[str, float], spread: dict[str, float], runs: dict[str, dict]) -> dict:
    tids = list(scores)
    passing = [t for t in tids if runs[t]["passed"]]
    complete = [t for t in passing if runs[t]["verified"] and runs[t]["reproduced"]]
    task_aucs = []
    all_by_task = defaultdict(list)
    for t in tids:
        all_by_task[runs[t]["task_id"]].append(t)
    for ts in all_by_task.values():
        pos = [scores[t] for t in ts if runs[t]["passed"]]
        neg = [scores[t] for t in ts if not runs[t]["passed"]]
        if len(pos) >= 3 and len(neg) >= 3:
            task_aucs.append(auc(pos, neg))
    by_model = defaultdict(list)
    for t in passing:
        by_model[runs[t]["model"]].append(scores[t])
    model_q = {m: mean(v) for m, v in by_model.items()}
    return {
        "len_rho": _length_rho(scores, passing, runs),
        "len_rho_complete": _length_rho(scores, complete, runs),
        "auc_pooled": auc([scores[t] for t in passing], [scores[t] for t in tids if not runs[t]["passed"]]),
        "auc_within_task": mean(task_aucs),
        "draw_sd": mean(spread[t] for t in passing),
        "gap": mean(v for m, v in model_q.items() if m in FRONTIER) - mean(v for m, v in model_q.items() if m not in FRONTIER),
        "model_quality": model_q,
    }


def main() -> None:
    comp = list(csv.DictReader((RES / "components.csv").open(encoding="utf-8")))
    rubric = {r["trajectory_id"]: r for r in csv.DictReader((RES / "rubric.csv").open(encoding="utf-8"))}
    runs = {tid: {"task_id": r["task_id"], "model": r["model"], "passed": r["passed"] == "True",
                  "n_states": r["n_states"], "verified": r["verified"] == "True",
                  "reproduced": r["reproduced"] == "True"} for tid, r in rubric.items()}
    draws = per_draw_scores(comp)

    methods: dict[str, dict[str, float]] = defaultdict(dict)
    spread: dict[str, dict[str, float]] = defaultdict(dict)
    for tid, by_method in draws.items():
        for m, d in by_method.items():
            methods[m][tid] = mean(d.values())
            spread[m][tid] = pstdev(d.values())
        rb = float(rubric[tid]["rubric"])
        methods["rubric"][tid], spread["rubric"][tid] = rb, 0.0
        for a in ALPHAS:
            mix = [a * h + (1 - a) * rb for h in by_method["hybrid"].values()]
            methods[f"mix_{a}"][tid], spread[f"mix_{a}"][tid] = mean(mix), pstdev(mix)
        for ref in ("v1", "best", "core2"):
            mix = [0.5 * v + 0.5 * rb for v in by_method[ref].values()]
            methods[f"mix{ref}_0.5"][tid], spread[f"mix{ref}_0.5"][tid] = mean(mix), pstdev(mix)

    for m in ("v1", "hybrid", "rubric", "mix_0.5"):
        for suffix, conditional in (("_lc", False), ("_clc", True)):
            methods[m + suffix] = length_control(methods[m], runs, conditional)
            spread[m + suffix] = spread[m]

    order = (["v1", "best", "core2", "hybrid", "rubric"] + [f"mix_{a}" for a in ALPHAS] + ["mixv1_0.5", "mixbest_0.5", "mixcore2_0.5"]
             + [m + s for m in ("v1", "hybrid", "rubric", "mix_0.5") for s in ("_lc", "_clc")])
    summary = {m: evaluate(methods[m], spread[m], runs) for m in order}
    for m in order:
        summary[m]["tau_vs_v1"] = kendall(summary[m]["model_quality"], summary["v1"]["model_quality"])

    cols = {"len_rho": "len rho", "len_rho_complete": "len rho cmpl", "auc_pooled": "AUC pooled",
            "auc_within_task": "AUC task", "draw_sd": "draw sd", "gap": "front-older", "tau_vs_v1": "tau v1"}
    print(f"{'method':14}" + "".join(f"{c:>13}" for c in cols.values()))
    for m in order:
        print(f"{m:14}" + "".join(f"{summary[m][k]:13.2f}" for k in cols))
    print("\nProcess score of passing runs per model (outcome-free, 0-100)")
    models = sorted(summary["v1"]["model_quality"], key=lambda x: -summary["v1"]["model_quality"][x])
    shown = ["v1", "best", "rubric", "mix_0.5", "mixbest_0.5", "mixcore2_0.5"]
    print(f"{'model':16}" + "".join(f"{m:>12}" for m in shown))
    for mo in models:
        print(f"{mo + (' *' if mo in FRONTIER else ''):16}" + "".join(f"{summary[m]['model_quality'][mo]:12.1f}" for m in shown))

    with (RES / "methods.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["trajectory_id", "task_id", "model", "passed", "n_states"] + order)
        for tid in sorted(runs):
            r = runs[tid]
            w.writerow([tid, r["task_id"], r["model"], r["passed"], r["n_states"]] + [round(methods[m][tid], 2) for m in order])
    (RES / "methods_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
