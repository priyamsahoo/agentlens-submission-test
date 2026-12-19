"""Compare scoring methods with the LLM judges on the 50 labelled runs.

Reads the judges' labels (labels/<judge>/batch_*.json), the hidden key
(key.csv) and the per-run method scores (../results/methods.csv). Reports:

  judges     agreement between judges (Spearman of process_score, exact label
             agreement, Cohen's kappa), each judge's within-task length bias,
             pass/fail AUC (process_score and p_pass, judges are blind to the
             outcome) and mean score by model family
  methods    for each method: Spearman with the judges' mean process_score (all
             50 runs, and within task), and AUC for telling judge-Lucky passes
             (both judges say lucky) from the other passing runs

Standard library only.

Usage:
    python leaderboard/v2_research/labeling/evaluate_labels.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from analyze_variants import auc, pearson, ranks  # noqa: E402

CLAUDE = {"sonnet-4.5", "opus-4.5", "opus-4.6"}


def spearman(x: list[float], y: list[float]) -> float:
    return pearson(ranks(x), ranks(y))


def within_task(values: dict[str, float], other: dict[str, float], task: dict[str, str]) -> float:
    """Rank correlation after removing each task's mean rank."""
    by = defaultdict(list)
    for s in values:
        by[task[s]].append(s)
    xs, ys = [], []
    for ss in by.values():
        if len(ss) < 3:
            continue
        a, b = ranks([values[s] for s in ss]), ranks([other[s] for s in ss])
        xs += [v - mean(a) for v in a]
        ys += [v - mean(b) for v in b]
    return pearson(xs, ys)


def kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main() -> None:
    key = {r["sample_id"]: r for r in csv.DictReader((HERE / "key.csv").open(encoding="utf-8"))}
    methods_rows = {r["trajectory_id"]: r for r in csv.DictReader((HERE.parent / "results" / "methods.csv").open(encoding="utf-8"))}
    method_names = [c for c in next(iter(methods_rows.values())) if c not in {"trajectory_id", "task_id", "model", "passed", "n_states"}]

    judges: dict[str, dict[str, dict]] = {}
    for d in sorted((HERE / "labels").iterdir()):
        if d.is_dir():
            judges[d.name] = {x["sample_id"]: x for f in sorted(d.glob("batch_*.json")) for x in json.loads(f.read_text(encoding="utf-8"))}
    names = sorted(judges)
    sids = sorted(set.intersection(*(set(j) for j in judges.values())))
    task = {s: key[s]["task_id"] for s in sids}
    length = {s: float(key[s]["n_states"]) for s in sids}
    passed = {s: key[s]["passed"] == "True" for s in sids}
    print(f"{len(sids)} samples judged by {', '.join(names)}\n")

    out: dict = {"judges": {}, "methods": {}}
    print("Judges")
    for j in names:
        js = {s: float(judges[j][s]["process_score"]) for s in sids}
        pp = {s: float(judges[j][s]["p_pass"]) for s in sids}
        pas = [s for s in sids if passed[s]]
        res = {
            "len_rho_within_task": within_task({s: js[s] for s in pas}, length, task),
            "auc_score": auc([js[s] for s in sids if passed[s]], [js[s] for s in sids if not passed[s]]),
            "auc_p_pass": auc([pp[s] for s in sids if passed[s]], [pp[s] for s in sids if not passed[s]]),
            "mean_claude": mean(js[s] for s in sids if key[s]["model"] in CLAUDE),
            "mean_other": mean(js[s] for s in sids if key[s]["model"] not in CLAUDE),
            "labels": dict(Counter(judges[j][s]["label"] for s in pas)),
        }
        out["judges"][j] = res
        print(f"  {j:6} length bias {res['len_rho_within_task']:+.2f} | pass/fail AUC score {res['auc_score']:.2f}, "
              f"p_pass {res['auc_p_pass']:.2f} | mean score Claude-model runs {res['mean_claude']:.1f} vs "
              f"other {res['mean_other']:.1f} | labels of passing runs {res['labels']}")
    if len(names) >= 2:
        a, b = names[:2]
        sa = [float(judges[a][s]["process_score"]) for s in sids]
        sb = [float(judges[b][s]["process_score"]) for s in sids]
        la = [judges[a][s]["label"] for s in sids]
        lb = [judges[b][s]["label"] for s in sids]
        agree = {"spearman": spearman(sa, sb), "label_agreement": mean(x == y for x, y in zip(la, lb)), "kappa": kappa(la, lb)}
        out["agreement"] = agree
        print(f"  agreement: Spearman {agree['spearman']:.2f}, same label {100 * agree['label_agreement']:.0f}%, "
              f"Cohen's kappa {agree['kappa']:.2f}")

    jmean = {s: mean(float(judges[j][s]["process_score"]) for j in names) for s in sids}
    lucky = {s for s in sids if passed[s] and all(judges[j][s]["label"] == "lucky" for j in names)}
    pas = [s for s in sids if passed[s]]
    print(f"\nJudge consensus: {len(lucky)} of {len(pas)} passing runs labelled lucky by every judge")
    print(f"  consensus score length bias (within task, passing): {within_task({s: jmean[s] for s in pas}, length, task):+.2f}")
    by_model = defaultdict(list)
    for s in pas:
        by_model[key[s]["model"]].append(jmean[s])
    print("  mean judge score of passing runs by model: "
          + ", ".join(f"{m} {mean(v):.0f} (n={len(v)})" for m, v in sorted(by_model.items(), key=lambda kv: -mean(kv[1]))))

    print(f"\n{'method':12}{'rho all':>9}{'rho task':>10}{'rho pass':>10}{'lucky AUC':>11}")
    for m in method_names:
        ms = {s: float(methods_rows[key[s]["trajectory_id"]][m]) for s in sids}
        res = {
            "spearman_all": spearman([ms[s] for s in sids], [jmean[s] for s in sids]),
            "spearman_within_task": within_task(ms, jmean, task),
            "spearman_passing": spearman([ms[s] for s in pas], [jmean[s] for s in pas]),
            # higher process score should mean "not lucky"
            "lucky_auc": auc([ms[s] for s in pas if s not in lucky], [ms[s] for s in pas if s in lucky]) if lucky else float("nan"),
        }
        out["methods"][m] = res
        print(f"{m:12}{res['spearman_all']:9.2f}{res['spearman_within_task']:10.2f}{res['spearman_passing']:10.2f}{res['lucky_auc']:11.2f}")

    (HERE / "label_results.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
