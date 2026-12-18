"""Trajectory adapters: one per harness, each turning that harness's logs into a Trace.

>>> from swe_trace_sdk import adapters, trace
>>> adapters.names()
['trace', 'atif', 'chatlog', 'openhands', 'copilot']
>>> adapters.detect("runs/task-1/events.jsonl")
'copilot'
>>> t = trace.load("runs/task-1/events.jsonl", format="auto")

To support a new harness, subclass :class:`TrajectoryAdapter` and register it, either with
:func:`register` or through the ``swe_trace_sdk.adapters`` entry-point group of your own
package. The rest of the SDK works on the resulting traces and needs no change. See
``builder.build_trace`` for turning canonical log entries into a trace, and the SDK README
for the canonical tool names and argument keys an adapter should produce.
"""

from .base import (
    ENTRY_POINT_GROUP,
    Document,
    TrajectoryAdapter,
    adapters,
    detect,
    find_trajectories,
    get,
    names,
    register,
    unregister,
)
from .builder import build_trace

__all__ = [
    "ENTRY_POINT_GROUP",
    "Document",
    "TrajectoryAdapter",
    "adapters",
    "build_trace",
    "detect",
    "find_trajectories",
    "get",
    "names",
    "register",
    "unregister",
]
