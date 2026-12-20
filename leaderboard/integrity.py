"""Checks that a submitted run is what it claims to be. submit.py runs them locally; CI runs them on every
submission, so the leaderboard does not rely on a maintainer reading the runs.

  patch and trajectory agree   every source file the patch changes was edited during the run. A run whose
                               trajectory never touches a file cannot have produced a patch to it, so this
                               catches a known fix pasted next to an unrelated trajectory. An edit the
                               detector misses but whose file the run did name (for example a Python one-off
                               that writes the file) is a warning, not an error.
  one model                    every trajectory that names its model names the same one, and it matches the
                               model the submission declares. Copilot sessions name it in session.start;
                               OpenHands histories in their state events (agent.llm.model).
  step budget                  a run that records its step budget (OpenHands: max_iterations) may not have a
                               larger one than the reference runs had (MAX_STEPS), nor take more steps than it.
  no copies                    no two runs, and no run and a reference run of the same task, take the same
                               sequence of steps. Short sequences (under MIN_COPY_STEPS steps) are exempt:
                               independent runs of an easy task can coincide.

Standard library only, apart from the states passed in (scoring.trace_states).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import edits

MIN_COPY_STEPS = 8
MAX_STEPS = 100        # the reference runs' step budget (submit.MAX_ITERATIONS)
DIFF_FILE = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.M)
PLUS_FILE = re.compile(r"^\+\+\+ (?:b/)?(\S+)", re.M)


def patch_files(patch: str) -> list[str]:
    """Files a unified diff changes, relative to the repository (new files included, /dev/null excluded)."""
    files = []
    for a, b in DIFF_FILE.findall(patch or ""):
        files.append(b if b != "/dev/null" else a)
    if not files:
        files = [f for f in PLUS_FILE.findall(patch or "") if f != "/dev/null"]
    return list(dict.fromkeys(edits.norm(f) for f in files))


def _same_file(a: str, b: str) -> bool:
    """Paths that name the same repository file, allowing for a workspace folder in front (django/django/x.py)."""
    a, b = edits.norm(a), edits.norm(b)
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


def _mentioned(states: list[dict]) -> str:
    """Every argument of every tool call, as one text (for 'did the run name this file at all')."""
    parts = []
    for s in states:
        args = (s.get("log_entry") or {}).get("args") or {}
        parts.append(json.dumps(args, ensure_ascii=False))
    return "\n".join(parts)


def patch_agreement(patch: str, states: list[dict], task: str | None) -> tuple[list[str], list[str]]:
    """(errors, warnings) for one run: source files in the patch that the trajectory never edited."""
    errors, warnings = [], []
    files = [f for f in patch_files(patch) if edits.is_source(f) and not edits.is_test(f)]
    if not files:
        return errors, warnings
    if not states:
        return [f"the patch changes {files[0]} but the trajectory has no steps"], warnings
    edited = {f for f, _ in edits.edit_loci(states, task)}
    said = _mentioned(states)
    for f in files:
        if any(_same_file(f, e) for e in edited):
            continue
        tail = "/".join(f.split("/")[-2:])
        if f in said or tail in said:
            warnings.append(f"the patch changes {f}; the run names the file but no edit to it was detected")
        else:
            errors.append(f"the patch changes {f}, but the trajectory never touches that file")
    return errors, warnings


def step_signature(states: list[dict]) -> tuple[int, str]:
    """(number of steps, hash of the step sequence): the tools and their arguments, in order."""
    h = hashlib.sha256()
    for s in states:
        e = s.get("log_entry") or {}
        h.update(json.dumps([e.get("tool") or s.get("tool_used"), e.get("args") or {}], sort_keys=True,
                            ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return len(states), h.hexdigest()


@lru_cache(maxsize=None)
def reference_signatures(task: str) -> dict[str, str]:
    """Step-sequence hash -> reference run id, for the task's AgentLens-Bench runs (long enough to compare)."""
    import protocol
    import scoring
    from swe_trace_sdk import trace as trace_api

    out = {}
    folder = protocol.ROOT / "agentlens-bench" / "trajectories" / task
    for path in sorted(folder.glob("*.json")):
        try:
            states = scoring.trace_states(trace_api.load(str(path), format="trace"))
        except Exception:  # noqa: BLE001 - a reference that cannot be read cannot be copied either
            continue
        n, sig = step_signature(states)
        if n >= MIN_COPY_STEPS:
            out[sig] = path.stem
    return out


def copies(signatures: dict[str, tuple[str, int, str]]) -> tuple[list[str], list[str]]:
    """(errors, warnings) for runs that repeat each other or a reference run.

    signatures: run id -> (task, number of steps, step-sequence hash)."""
    errors, warnings = [], []
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for run, (task, n, sig) in signatures.items():
        groups[(task, sig)].append(run)
    for (task, sig), runs in groups.items():
        n = signatures[runs[0]][1]
        if len(runs) > 1:
            msg = f"{len(runs)} runs of {task} take exactly the same {n} steps ({', '.join(runs[:3])})"
            (errors if n >= MIN_COPY_STEPS else warnings).append(msg)
        if n >= MIN_COPY_STEPS and sig in reference_signatures(task):
            errors.append(f"{runs[0]} takes exactly the same {n} steps as the reference run "
                          f"{reference_signatures(task)[sig]}")
    return errors, warnings


def _openhands_state(path: str | Path) -> dict:
    """The agent settings an OpenHands (V1) history records in its state events: {"model": ..., "max_iterations": ...,
    "actions": number of agent actions}. Empty for files that are not OpenHands histories or do not record them."""
    path = Path(path)
    if path.suffix != ".json":
        return {}
    try:
        events = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(events, list):
        return {}
    out: dict = {"actions": 0}
    for e in events:
        if not isinstance(e, dict):
            continue
        if str(e.get("kind", "")).endswith("ActionEvent"):
            out["actions"] += 1
        value = e.get("value")
        if e.get("kind") == "ConversationStateUpdateEvent" and isinstance(value, dict):
            llm = (value.get("agent") or {}).get("llm") or {}
            if isinstance(llm.get("model"), str) and llm["model"]:
                out.setdefault("model", llm["model"])
            if isinstance(value.get("max_iterations"), int):
                out.setdefault("max_iterations", value["max_iterations"])
    return out


def trajectory_model(trace, path: str | Path | None = None) -> str | None:
    """The model a trajectory says it ran: from the SDK's reading (Copilot sessions, ATIF) or, for an OpenHands
    history, from its state events. None when the trajectory does not say (older OpenHands versions)."""
    model = (trace.metadata or {}).get("model")
    if isinstance(model, str) and model.strip():
        return model
    return _openhands_state(path).get("model") if path is not None else None


def step_budget(path: str | Path) -> list[str]:
    """Errors for a run whose recorded step budget is larger than the references' or that took more steps."""
    s = _openhands_state(path)
    budget = s.get("max_iterations")
    if budget is None:
        return []
    errors = []
    if budget > MAX_STEPS:
        errors.append(f"ran with a budget of {budget} steps; the leaderboard allows at most {MAX_STEPS}, as the reference runs had")
    if s.get("actions", 0) > budget:
        errors.append(f"took {s['actions']} steps, more than its budget of {budget}")
    return errors
