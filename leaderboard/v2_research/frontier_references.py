"""Re-score every run against references built only from frontier-model runs.

Simulates a v2 solution space that contains no older-model runs. For each of
the five v1 seeds, each task's passing runs are shuffled exactly as in v1
(protocol.select_references), then filtered to frontier models. A run from
model M uses the first k = 5 of those runs that are not from M (--exclude
model) or not from M's model family (--exclude family). Older-model runs are
scored against the same frontier references, as a v1 model submitted to v2
would be. If fewer than 2 such donors exist, the run falls back to its v1
donors and is flagged.

Writes results/components_frontier_<exclude>.csv with the same columns as
components.csv (rich, best and core2 strategies), so combine.py's scoring can
be reused.

Usage (requires the SDK: pip install ./sdk):
    python leaderboard/v2_research/frontier_references.py --exclude model [--workers 10]
    python leaderboard/v2_research/frontier_references.py --exclude family
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from multiprocessing import Pool

from swe_trace_sdk import match, trace as trace_api

import reference_variants as rv
from components import components
from reference_variants import BENCH, HERE, REFERENCES, protocol

FRONTIER = {"opus-4.5", "opus-4.6", "gpt-5.2-codex", "gpt-5.3-codex"}
FAMILY = {"sonnet-4.5": "anthropic", "opus-4.5": "anthropic", "opus-4.6": "anthropic",
          "gpt-4o": "openai", "gpt-4.1": "openai", "gpt-5.2-codex": "openai", "gpt-5.3-codex": "openai",
          "gemini-2.5-pro": "google"}


def frontier_donors(rows: list[dict], seed: int, exclude: str) -> dict[str, dict[str, list[str]]]:
    """{task: {model: donor ids}} using v1's shuffle order, frontier runs only."""
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)
    rng = random.Random(seed)
    out = {}
    for task in sorted(by_task):
        runs = sorted(by_task[task], key=lambda r: r["trajectory_id"])
        order = [r for r in runs if r["passed"] == "True"]
        rng.shuffle(order)
        pool = [r for r in order if r["model"] in FRONTIER]
        out[task] = {}
        for model in sorted({r["model"] for r in runs}):
            same = (lambda r: r["model"] == model) if exclude == "model" else (lambda r: FAMILY[r["model"]] == FAMILY[model])
            out[task][model] = [r["trajectory_id"] for r in pool if not same(r)][: protocol.K]
    return out


def score_unit(unit) -> list[dict]:
    seed, task, donors_by_model, v1_draw, task_rows = unit
    task_dir = BENCH / "trajectories" / task
    cache, refs, out = {}, {}, []

    def load(tid):
        if tid not in cache:
            cache[tid] = trace_api.load(str(task_dir / f"{tid}.json"), format="trace")
        return cache[tid]

    for r in sorted(task_rows, key=lambda r: r["trajectory_id"]):
        donors = donors_by_model[r["model"]]
        fallback = len(donors) < protocol.MIN_DONORS
        if fallback:
            donors, _ = protocol.reference_for(v1_draw, task, r["model"], r["trajectory_id"])
        key = tuple(donors)
        if key not in refs:
            merged = trace_api.merge([rv.tag_donor(load(d), f"d{i}") for i, d in enumerate(donors)], use_llm=False)
            refs[key] = (merged, rv.core_reference(merged, 2) or merged)
        merged, core = refs[key]
        cand, passed = load(r["trajectory_id"]), r["passed"] == "True"
        base = {"trajectory_id": r["trajectory_id"], "task_id": task, "model": r["model"], "passed": passed,
                "draw": seed, "fallback": fallback}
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
    ap.add_argument("--exclude", choices=["model", "family"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rows = protocol.load_annotations()
    v1 = json.loads(REFERENCES.read_text(encoding="utf-8"))["draws"]
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)
    units = []
    for seed in protocol.SEEDS:
        donors = frontier_donors(rows, seed, args.exclude)
        units += [(str(seed), task, donors[task], v1[str(seed)], by_task[task]) for task in sorted(by_task)]
    start, out = time.time(), []
    with Pool(args.workers) as pool:
        for i, unit_rows in enumerate(pool.imap_unordered(score_unit, units), 1):
            out.extend(unit_rows)
            if i % 50 == 0 or i == len(units):
                print(f"{i}/{len(units)} task-draws ({time.time() - start:.0f}s)", flush=True)
    out.sort(key=lambda r: (r["draw"], r["task_id"], r["trajectory_id"], r["strategy"]))
    path = HERE / "results" / f"components_frontier_{args.exclude}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    n_fb = sum(r["fallback"] for r in out if r["strategy"] == "rich")
    print(f"Wrote {len(out)} rows -> {path.relative_to(protocol.ROOT)} ({n_fb} run-draws fell back to v1 donors)")


if __name__ == "__main__":
    main()
