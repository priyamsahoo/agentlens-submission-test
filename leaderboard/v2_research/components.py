"""Save the quality-score components of every run under three reference strategies.

The AgentLens quality score is a fixed weighted sum of coverage, coherence,
stage completeness, workflow similarity, F1 and the outcome. This script stores
the components separately, so that new combinations can be tested offline
(see combine.py) without re-matching. For every run and v1 draw it records the
components against:

  rich   the v1 matcher: the merged-PTA path with the most intent stages first
  best   the merged-PTA path the run matches best (matchfirst)
  core2  the 2-of-5 consensus core, v1 matcher

Writes leaderboard/v2_research/results/components.csv.

Usage (requires the SDK: pip install ./sdk):
    python leaderboard/v2_research/components.py [--workers 10]
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from multiprocessing import Pool

from swe_trace_sdk import match, trace as trace_api

import reference_variants as rv
from reference_variants import BENCH, HERE, REFERENCES, protocol

OUT = HERE / "results" / "components.csv"
STRATEGIES = ("rich", "best", "core2")


def components(candidate, reference, passed: bool) -> dict:
    result = match.run(candidate, reference, use_llm=False)
    report = match.quality_assessment(result, candidate, reference, passed=passed)
    m = result.metrics
    return {
        "quality_score": report.quality_score,
        "coverage": round(m.coverage_percent, 2),
        "coherence": round(m.coherence_score, 4),
        "stage_completeness": round(m.stage_completeness, 4),
        "workflow_similarity": round(m.workflow_similarity, 4),
        "f1": round(m.f1_score, 2),
        "precision": round(m.precision_percent, 2),
        "verification_coverage": round(m.stage_coverage.get("verification", -1.0), 2),
        "ref_path_len": m.total_ground_truth_states,
    }


def score_unit(unit) -> list[dict]:
    seed, task, draw, task_rows = unit
    task_dir = BENCH / "trajectories" / task
    cache = {}

    def load(tid):
        if tid not in cache:
            cache[tid] = trace_api.load(str(task_dir / f"{tid}.json"), format="trace")
        return cache[tid]

    refs = {}
    out = []
    for r in sorted(task_rows, key=lambda r: r["trajectory_id"]):
        donors, _ = protocol.reference_for(draw, task, r["model"], r["trajectory_id"])
        key = tuple(donors)
        if key not in refs:
            merged = trace_api.merge([rv.tag_donor(load(d), f"d{i}") for i, d in enumerate(donors)], use_llm=False)
            refs[key] = (merged, rv.core_reference(merged, 2) or merged)
        merged, core = refs[key]
        cand = load(r["trajectory_id"])
        passed = r["passed"] == "True"
        base = {"trajectory_id": r["trajectory_id"], "task_id": task, "model": r["model"], "passed": passed, "draw": seed}
        out.append({**base, "strategy": "rich", **components(cand, merged, passed)})
        match._is_better = rv._match_first
        try:
            out.append({**base, "strategy": "best", **components(cand, merged, passed)})
        finally:
            match._is_better = rv._ORIGINAL_IS_BETTER
        out.append({**base, "strategy": "core2", **components(cand, core, passed)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    refs = json.loads(REFERENCES.read_text(encoding="utf-8"))
    by_task = defaultdict(list)
    for r in protocol.load_annotations():
        by_task[r["task_id"]].append(r)
    units = [(seed, task, draw, by_task[task]) for seed, draw in refs["draws"].items() for task in sorted(by_task)]
    start, rows = time.time(), []
    with Pool(args.workers) as pool:
        for i, unit_rows in enumerate(pool.imap_unordered(score_unit, units), 1):
            rows.extend(unit_rows)
            if i % 50 == 0 or i == len(units):
                print(f"{i}/{len(units)} task-draws ({time.time() - start:.0f}s)", flush=True)
    rows.sort(key=lambda r: (r["draw"], r["task_id"], r["trajectory_id"], STRATEGIES.index(r["strategy"])))
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {OUT.relative_to(protocol.ROOT)}")


if __name__ == "__main__":
    main()
