"""Score AgentLens-Bench runs against alternative reference constructions.

Research prototype for AgentLens-Bench v2. Every run is scored under the five
v1 draws (same donor lists as leaderboard/references/v1.json) against:

  merged      the v1 reference: the PTA merged from all k donors (sanity check,
              should reproduce leaderboard/results/v1_scores.csv)
  core2       the merged PTA restricted to states that at least 2 distinct
              donors reach; dropped states are contracted, so their
              predecessors connect to their successors
  core3       as core2 with a majority threshold (3 of 5 donors); falls back to
              core2 when no root-to-terminal path survives
  closest     each donor on its own; the run keeps its best score
  matchfirst  the merged PTA, but the matcher picks the reference path with
              the most matched states first, instead of the path with the
              most intent stages first
  normcmd     the merged PTA after relabelling terminal states by their first
              real command (a leading "cd DIR &&", "export ..." or "VAR=..."
              is stripped) in the donors and the run; the SDK labels
              "cd /testbed && pytest" as terminal:cd
  normcore2   normcmd and core2 combined

Scoring is deterministic and makes no LLM calls. Writes one row per run,
draw and variant to leaderboard/v2_research/results/variant_scores.csv.

Usage (requires the SDK: pip install ./sdk):
    python leaderboard/v2_research/reference_variants.py [--workers 10]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

from swe_trace_sdk import match, trace as trace_api
from swe_trace_sdk.models import Trace, Transition

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import protocol  # noqa: E402

HERE = Path(__file__).resolve().parent
BENCH = protocol.ROOT / "agentlens-bench"
REFERENCES = HERE.parent / "references" / f"{protocol.VERSION}.json"
OUT = HERE / "results" / "variant_scores.csv"

VARIANTS = ("merged", "core2", "core3", "closest", "matchfirst", "normcmd", "normcore2")
_ORIGINAL_IS_BETTER = match._is_better


def _match_first(candidate, current_best) -> bool:
    """Path choice that prefers the reference path the run follows most closely."""
    if candidate.matched != current_best.matched:
        return candidate.matched > current_best.matched
    if abs(candidate.coverage - current_best.coverage) > 1e-9:
        return candidate.coverage > current_best.coverage
    return _gt_stages(candidate) > _gt_stages(current_best)


def _gt_stages(pm) -> int:
    return len({getattr(s, "intent_stage", "") for s in pm.gt_seq} - {""})


def tag_donor(tr: Trace, tag: str) -> Trace:
    """Copy of a trace whose state ids carry the donor tag, so merged states record their donors."""
    out = Trace(metadata=dict(tr.metadata))
    rename = {sid: f"{tag}:{sid}" for sid in tr.states}
    for sid, s in tr.states.items():
        s2 = trace_api._copy_state(s, rename[sid])
        out.states[s2.state_id] = s2
    out.initial_state = rename.get(tr.initial_state, tr.initial_state)
    out.transitions = [
        Transition(t.transition_id, rename.get(t.from_state, t.from_state), rename.get(t.to_state, t.to_state),
                   t.action_type, dict(t.action_data or {}), t.step, dict(t.metadata or {}))
        for t in tr.transitions
    ]
    return out


_CMD_PREFIX = re.compile(
    r"^\s*(?:(?:cd|source|export)\s+[^&;]+(?:&&|;)\s*|[A-Za-z_][A-Za-z0-9_]*=\S*\s+)+"
)


def normalize_terminal_labels(tr: Trace) -> Trace:
    """Copy of a trace whose terminal states are labelled by their first real command."""
    out = Trace(initial_state=tr.initial_state, metadata=dict(tr.metadata),
                transitions=list(tr.transitions), branches=dict(tr.branches))
    for sid, s in tr.states.items():
        s2 = trace_api._copy_state(s, sid)
        entry = getattr(s, "log_entry", None)
        cmd = (getattr(entry, "args", None) or {}).get("command", "") if entry else ""
        if (s2.resulting_state or "").startswith("terminal:") and cmd.strip():
            stripped = _CMD_PREFIX.sub("", cmd).strip() or cmd.strip()
            base = re.sub(r"^python[\d.]*$", "python", stripped.split()[0].lower())
            s2.resulting_state = f"terminal:{base}"
        out.states[sid] = s2
    return out


def support(state) -> int:
    """Number of distinct donors whose states were merged into this state."""
    return len({oid.split(":", 1)[0] for oid in state.metadata.get("original_ids", []) if ":" in oid})


def core_reference(merged: Trace, min_support: int) -> Trace | None:
    """Restrict a merged PTA to states reached by at least ``min_support`` donors.

    Dropped states are contracted: every kept state links to the kept states
    reachable from it through dropped states only. A kept state becomes a
    terminal when such a path leads to a dropped real terminal. Returns None
    when no root-to-terminal path survives.
    """
    keep = {sid for sid, s in merged.states.items() if sid == merged.initial_state or support(s) >= min_support}
    out_edges: dict[str, list[Transition]] = defaultdict(list)
    for t in merged.transitions:
        out_edges[t.from_state].append(t)
    real_terminals = set(merged.metadata.get("real_terminal_ids", []))

    core = Trace(metadata={k: v for k, v in merged.metadata.items() if k != "real_terminal_ids"})
    core.initial_state = merged.initial_state
    for sid in sorted(keep, key=lambda s: merged.states[s].step):
        core.states[sid] = merged.states[sid]

    terminals, seen_edges = set(), set()
    for sid in keep:
        if sid in real_terminals:
            terminals.add(sid)
        stack, visited = [t for t in out_edges[sid]], set()
        while stack:
            t = stack.pop()
            if t.to_state in visited:
                continue
            visited.add(t.to_state)
            if t.to_state in keep:
                if (sid, t.to_state) not in seen_edges:
                    seen_edges.add((sid, t.to_state))
                    core.transitions.append(Transition(f"c{len(core.transitions)}", sid, t.to_state, t.action_type,
                                                       dict(t.action_data or {}), merged.states[t.to_state].step))
            else:
                if t.to_state in real_terminals:
                    terminals.add(sid)
                stack.extend(out_edges[t.to_state])
    core.transitions.sort(key=lambda t: int(t.transition_id[1:]))
    core.metadata["real_terminal_ids"] = sorted(terminals)
    if len(core.states) < 2 or not match._enumerate_paths(core):
        return None
    return core


def assess(candidate: Trace, reference: Trace, passed: bool) -> dict:
    result = match.run(candidate, reference, use_llm=False)
    report = match.quality_assessment(result, candidate, reference, passed=passed)
    m = result.metrics
    return {
        "quality_score": report.quality_score,
        "coverage": round(m.coverage_percent, 1),
        "precision": round(m.precision_percent, 1),
        "stage_completeness": round(m.stage_completeness, 3),
        "ref_path_len": m.total_ground_truth_states,
    }


def score_unit(unit: tuple[str, str, dict, list[dict]]) -> list[dict]:
    """Score every run of one task under one draw, for every variant."""
    seed, task, draw, task_rows = unit
    task_dir = BENCH / "trajectories" / task
    cache: dict[str, Trace] = {}

    def load(tid: str) -> Trace:
        if tid not in cache:
            cache[tid] = trace_api.load(str(task_dir / f"{tid}.json"), format="trace")
        return cache[tid]

    normalized: dict[str, Trace] = {}

    def load_norm(tid: str) -> Trace:
        if tid not in normalized:
            normalized[tid] = normalize_terminal_labels(load(tid))
        return normalized[tid]

    refs: dict[tuple, dict] = {}
    out = []
    for r in sorted(task_rows, key=lambda r: r["trajectory_id"]):
        donors, fallback = protocol.reference_for(draw, task, r["model"], r["trajectory_id"])
        key = tuple(donors)
        if key not in refs:
            merged = trace_api.merge([tag_donor(load(d), f"d{i}") for i, d in enumerate(donors)], use_llm=False)
            norm = trace_api.merge([tag_donor(load_norm(d), f"d{i}") for i, d in enumerate(donors)], use_llm=False)
            refs[key] = {"merged": merged, "core2": core_reference(merged, 2), "core3": core_reference(merged, 3),
                         "normcmd": norm, "normcore2": core_reference(norm, 2)}
        ref = refs[key]
        candidate = load(r["trajectory_id"])
        passed = r["passed"] == "True"
        base = {"trajectory_id": r["trajectory_id"], "task_id": task, "model": r["model"], "passed": passed,
                "draw": seed, "fallback": fallback}

        out.append({**base, "variant": "merged", "core_fallback": False, **assess(candidate, ref["merged"], passed)})
        for v in ("core2", "core3"):
            reference = ref[v] or (ref["core2"] if v == "core3" else None) or ref["merged"]
            out.append({**base, "variant": v, "core_fallback": ref[v] is None, **assess(candidate, reference, passed)})
        per_donor = [assess(candidate, load(d), passed) for d in donors]
        out.append({**base, "variant": "closest", "core_fallback": False,
                    **max(per_donor, key=lambda a: (a["quality_score"], a["coverage"]))})
        match._is_better = _match_first
        try:
            out.append({**base, "variant": "matchfirst", "core_fallback": False, **assess(candidate, ref["merged"], passed)})
        finally:
            match._is_better = _ORIGINAL_IS_BETTER
        norm_candidate = load_norm(r["trajectory_id"])
        out.append({**base, "variant": "normcmd", "core_fallback": False, **assess(norm_candidate, ref["normcmd"], passed)})
        out.append({**base, "variant": "normcore2", "core_fallback": ref["normcore2"] is None,
                    **assess(norm_candidate, ref["normcore2"] or ref["normcmd"], passed)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--draws", nargs="*", help="limit to these seeds (default: all five)")
    args = ap.parse_args()

    refs = json.loads(REFERENCES.read_text(encoding="utf-8"))
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in protocol.load_annotations():
        by_task[r["task_id"]].append(r)
    units = [(seed, task, draw, by_task[task])
             for seed, draw in refs["draws"].items() if not args.draws or seed in args.draws
             for task in sorted(by_task)]

    start = time.time()
    rows: list[dict] = []
    with Pool(args.workers) as pool:
        for i, unit_rows in enumerate(pool.imap_unordered(score_unit, units), 1):
            rows.extend(unit_rows)
            if i % 25 == 0 or i == len(units):
                print(f"{i}/{len(units)} task-draws ({time.time() - start:.0f}s)", flush=True)

    rows.sort(key=lambda r: (r["draw"], r["task_id"], r["trajectory_id"], VARIANTS.index(r["variant"])))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {OUT.relative_to(protocol.ROOT)}")


if __name__ == "__main__":
    main()
