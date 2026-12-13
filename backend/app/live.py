"""In-process live-progress channels for long-running document jobs.

While the authoring/revision model streams its output, the background job
publishes lightweight "writing" snapshots here and the ``/projects/{id}/live``
SSE endpoint relays them to the UI. Only the latest snapshot is retained, so
memory stays constant, reconnects are cheap, and multiple subscribers are fine.

This is deliberately in-memory: the app runs as a single uvicorn process.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Channel:
    version: int = 0
    latest: dict[str, Any] | None = None
    terminal: dict[str, Any] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def publish(self, event: dict[str, Any]) -> None:
        with self._lock:
            self.latest = event
            self.version += 1

    def finish(self, event: dict[str, Any]) -> None:
        with self._lock:
            self.terminal = event
            self.version += 1


_channels: dict[str, Channel] = {}
_registry_lock = threading.Lock()


def begin(project_id: str) -> Channel:
    """Open a fresh channel for a job; replaces any previous run's channel."""

    channel = Channel()
    with _registry_lock:
        _channels[project_id] = channel
    return channel


def publish(project_id: str, event: dict[str, Any]) -> None:
    channel = _channels.get(project_id)
    if channel is not None and channel.terminal is None:
        channel.publish(event)


def finish(project_id: str, event: dict[str, Any]) -> None:
    channel = _channels.get(project_id)
    if channel is not None:
        channel.finish(event)


def channel(project_id: str) -> Channel | None:
    return _channels.get(project_id)
