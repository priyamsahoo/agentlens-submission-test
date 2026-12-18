"""Adapters for the formats the SDK has always read.

Each adapter wraps the existing reader unchanged, so traces are identical to what
``trace.load(path, format=...)`` produced before adapters existed.

Detection is exact, by top-level shape:

========= ===================================================================
trace     a JSON object with ``states`` and ``transitions`` (a saved Trace)
atif      a JSON object whose ``schema_version`` starts with ``ATIF``
chatlog   a JSON object with a ``prompts`` list (``chat-export-logs.json``)
openhands a JSON array of events, or an object holding them under ``history``
========= ===================================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

from ..models import Trace
from .base import Document, TrajectoryAdapter

__all__ = ["SavedTraceAdapter", "ATIFAdapter", "ChatlogAdapter", "OpenHandsAdapter"]


def _no_options(adapter: TrajectoryAdapter, options: dict) -> None:
    if options:
        raise TypeError(f"format {adapter.name!r} takes no options (got {', '.join(sorted(options))})")


class SavedTraceAdapter(TrajectoryAdapter):
    name = "trace"
    description = "a Trace JSON saved by the SDK (Trace.save)"
    filenames = ()

    def sniff(self, doc: Document) -> bool:
        data = doc.json_or_none()
        return isinstance(data, dict) and "states" in data and "transitions" in data

    def load(self, path: Path, **options: Any) -> Trace:
        _no_options(self, options)
        from ..io import load_saved_trace

        return load_saved_trace(path)

    def find(self, directory: Path) -> List[Path]:
        return []  # saved traces have no fixed file name; load them by path


class ATIFAdapter(TrajectoryAdapter):
    name = "atif"
    description = "an ATIF trajectory.json (Harbor's Agent Trajectory Interchange Format)"
    filenames = ("trajectory.json",)

    def sniff(self, doc: Document) -> bool:
        data = doc.json_or_none()
        return isinstance(data, dict) and str(data.get("schema_version", "")).startswith("ATIF")

    def load(self, path: Path, *, inline_subagents: bool = True, **options: Any) -> Trace:
        _no_options(self, options)
        from .._generator_atif import ATIFTraceGenerator

        return ATIFTraceGenerator(inline_subagents=inline_subagents).generate(str(path))

    def find(self, directory: Path) -> List[Path]:
        from ..io import find_atif_trajectory_files

        # The helper returns a top-level trajectory.json without checking it; keep only ATIF files.
        return [p for p in find_atif_trajectory_files(directory) if self.sniff(Document(p))]


class ChatlogAdapter(TrajectoryAdapter):
    name = "chatlog"
    description = "a VS Code Copilot Chat export (chat-export-logs.json)"
    filenames = ("chat-export-logs.json",)

    def sniff(self, doc: Document) -> bool:
        data = doc.json_or_none()
        return isinstance(data, dict) and isinstance(data.get("prompts"), list)

    def load(self, path: Path, **options: Any) -> Trace:
        _no_options(self, options)
        from .._generator import TraceGenerator

        return TraceGenerator().generate(str(path))


class OpenHandsAdapter(TrajectoryAdapter):
    name = "openhands"
    description = "an OpenHands trajectory (V0 or V1 events, or an output.jsonl record with history)"
    filenames = ("trajectory_openhands.json", "trajectory.json")

    def sniff(self, doc: Document) -> bool:
        data = doc.json_or_none()
        if isinstance(data, list):
            return True
        # An OpenHands/benchmarks output.jsonl record: instance_id plus the event history. Other
        # harnesses' files with a "history" key (e.g. SWE-agent's .traj, which has "trajectory") are not.
        return (
            isinstance(data, dict)
            and isinstance(data.get("history"), list)
            and "instance_id" in data
            and not {"schema_version", "trajectory", "states"} & set(data)
            and all(isinstance(e, dict) for e in data["history"][:5])
        )

    def load(self, path: Path, **options: Any) -> Trace:
        _no_options(self, options)
        from .._generator_openhands import OpenHandsTraceGenerator

        return OpenHandsTraceGenerator().generate(str(path))


# Detection order: the JSON-object formats with a distinguishing key first, then OpenHands.
def builtin_adapters() -> List[TrajectoryAdapter]:
    """The built-in adapters, in detection order (the JSON-object formats with a distinguishing key first)."""
    return [SavedTraceAdapter(), ATIFAdapter(), ChatlogAdapter(), OpenHandsAdapter()]
