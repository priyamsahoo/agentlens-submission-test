"""Compare reference variants scored by reference_variants.py.

For each variant, over passing runs and averaged per draw as on the
leaderboard:

  quality / Lucky / Ideal per model, and the model ranking (Kendall tau
  against the v1 "merged" ranking)
  gap        mean quality of frontier models minus older models
  gen slope  within-run change in quality when the reference goes from all
             older-model donors to all frontier donors (draws differ only in
             donors, so this isolates donor generation)
  draw sd    mean within-run standard deviation across the five draws
  len rho    Spearman correlation of quality with run length (states), after
             removing each task's mean
  sep AUC    AUC of the outcome-free score (quality minus the 10-point outcome
             term) for passing vs failing runs; 0.5 means no separation

Standard library only.

Usage:
    python leaderboard/v2_research/analyze_variants.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import protocol  # noqa: E402

HERE = Path(__file__).resolve().parent
SCORES = HERE / "results" / "variant_scores.csv"
REFERENCES = HERE.parent / "references" / f"{protocol.VERSION}.json"

FRONTIER = {"opus-4.5", "opus-4.6", "gpt-5.2-codex", "gpt-5.3-codex"}
LUCKY_MAX, IDEAL_MIN = 47, 70


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def pearson(x: list[float], y: list[float]) -> float:
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else float("nan")


def kendall(a: dict[str, float], b: dict[str, float]) -> float:
    keys = sorted(a)
    conc = disc = 0
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            s = (a[keys[i]] - a[keys[j]]) * (b[keys[i]] - b[keys[j]])
            conc += s > 0
            disc += s < 0
    return (conc - disc) / (conc + disc) if conc + disc else float("nan")


def auc(pos: list[float], neg: list[float]) -> float:
    r = ranks(pos + neg)
    return (sum(r[: len(pos)]) + len(pos) - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main() -> None:
    rows = list(csv.DictReader(SCORES.open(newline="", encoding="utf-8")))
    ann = {r["trajectory_id"]: r for r in protocol.load_annotations()}
    refs = json.loads(REFERENCES.read_text(encoding="utf-8"))["draws"]
    variants = list(dict.fromkeys(r["variant"] for r in rows))

    def frontier_share(r: dict) -> float:
        donors, _ = protocol.reference_for(refs[r["draw"]], r["task_id"], r["model"], r["trajectory_id"])
        return sum(ann[d]["model"] in FRONTIER for d in donors) / len(donors)

    share = {(r["trajectory_id"], r["draw"]): frontier_share(r) for r in rows if r["variant"] == variants[0]}

    summary, per_model = {}, {}
    for v in variants:
        vr = [r for r in rows if r["variant"] == v]
        passing = [r for r in vr if r["passed"] == "True"]

        # Per model, per draw, then averaged over draws
        by_md: dict[tuple, list[int]] = defaultdict(list)
        for r in passing:
            by_md[(r["model"], r["draw"])].append(int(r["quality_score"]))
        models = sorted({m for m, _ in by_md})
        pm = {}
        for m in models:
            draws = [s for (mm, _), s in by_md.items() if mm == m]
            pm[m] = {
                "quality": mean(mean(s) for s in draws),
                "lucky": mean(100 * sum(x < LUCKY_MAX for x in s) / len(s) for s in draws),
                "ideal": mean(100 * sum(x >= IDEAL_MIN for x in s) / len(s) for s in draws),
            }
        per_model[v] = pm

        # Within-run donor-generation slope and draw spread
        by_run: dict[str, list[tuple[float, int]]] = defaultdict(list)
        for r in passing:
            by_run[r["trajectory_id"]].append((share[(r["trajectory_id"], r["draw"])], int(r["quality_score"])))
        slopes = {}
        for gen in ("frontier", "older"):
            xs, ys = [], []
            for tid, obs in by_run.items():
                if (ann[tid]["model"] in FRONTIER) != (gen == "frontier"):
                    continue
                mx, my = mean(o[0] for o in obs), mean(o[1] for o in obs)
                xs += [o[0] - mx for o in obs]
                ys += [o[1] - my for o in obs]
            sxx = sum(x * x for x in xs)
            slopes[gen] = sum(x * y for x, y in zip(xs, ys)) / sxx if sxx else float("nan")
        draw_sd = mean(pstdev([o[1] for o in obs]) for obs in by_run.values())

        # Length bias: task-demeaned Spearman of run-mean quality vs run length
        run_q = {tid: mean(o[1] for o in obs) for tid, obs in by_run.items()}
        task_runs: dict[str, list[str]] = defaultdict(list)
        for tid in run_q:
            task_runs[ann[tid]["task_id"]].append(tid)
        rq, rl = [], []
        for tids in task_runs.values():
            if len(tids) < 3:
                continue
            q_r = ranks([run_q[t] for t in tids])
            l_r = ranks([float(ann[t]["n_states"]) for t in tids])
            rq += [x - mean(q_r) for x in q_r]
            rl += [x - mean(l_r) for x in l_r]

        # Outcome-free separation (pooled over draws)
        free = [(int(r["quality_score"]) - (10 if r["passed"] == "True" else 0), r["passed"] == "True") for r in vr]
        fr = [m for m in models if m in FRONTIER]
        old = [m for m in models if m not in FRONTIER]
        summary[v] = {
            "gap": mean(pm[m]["quality"] for m in fr) - mean(pm[m]["quality"] for m in old),
            "slope_frontier": slopes["frontier"],
            "slope_older": slopes["older"],
            "draw_sd": draw_sd,
            "len_rho": pearson(rq, rl),
            "sep_auc": auc([s for s, p in free if p], [s for s, p in free if not p]),
            "lucky": mean(pm[m]["lucky"] for m in models),
            "core_fallback": 100 * sum(r["core_fallback"] == "True" for r in vr) / len(vr),
            "tau_vs_merged": kendall({m: pm[m]["quality"] for m in models},
                                     {m: per_model["merged"][m]["quality"] for m in models}) if "merged" in per_model else 1.0,
        }

    models = sorted(per_model["merged"], key=lambda m: -per_model["merged"][m]["quality"])
    print("Quality of passing runs (Lucky %) per model; frontier models marked *\n")
    print(f"{'model':16}" + "".join(f"{v:>16}" for v in variants))
    for m in models:
        print(f"{m + (' *' if m in FRONTIER else ''):16}"
              + "".join(f"{per_model[v][m]['quality']:9.1f} ({per_model[v][m]['lucky']:4.1f})" for v in variants))
    print()
    labels = {
        "gap": "frontier - older quality",
        "lucky": "mean Lucky % (model avg)",
        "tau_vs_merged": "Kendall tau vs merged",
        "slope_frontier": "gen slope, frontier runs",
        "slope_older": "gen slope, older runs",
        "draw_sd": "within-run sd over draws",
        "len_rho": "length bias (rho)",
        "sep_auc": "pass/fail AUC, no outcome",
        "core_fallback": "core fallback % of rows",
    }
    print(f"{'metric':28}" + "".join(f"{v:>12}" for v in variants))
    for k, label in labels.items():
        print(f"{label:28}" + "".join(f"{summary[v][k]:12.2f}" for v in variants))

    out = HERE / "results" / "variant_summary.json"
    out.write_text(json.dumps({"summary": summary, "per_model": per_model}, indent=1) + "\n", encoding="utf-8")
    print(f"\nWrote {out.relative_to(protocol.ROOT)}")


if __name__ == "__main__":
    main()
