"""Thread-safe shared memory / task board for a single screening run."""
from __future__ import annotations

from datetime import datetime, timezone
from threading import RLock
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SharedTaskBoard:
    """Stores agent states, outputs, evidence and execution history."""

    AGENTS = ("Orchestrator Agent", "Researcher Agent", "Analyst Agent", "Executor Agent", "Validator Agent", "Orchestrator Review")

    def __init__(self) -> None:
        self._lock = RLock()
        self._tasks: dict[str, dict[str, Any]] = {
            name: {"agent": name, "status": "pending", "started_at": None,
                   "completed_at": None, "summary": "", "output_count": 0}
            for name in self.AGENTS
        }
        self._evidence: list[dict[str, str]] = []
        self._history: list[dict[str, str]] = []
        self._final_result: dict[str, Any] = {"status": "pending", "summary": ""}

    def start(self, agent: str, summary: str = "") -> None:
        with self._lock:
            task = self._tasks.setdefault(agent, {"agent": agent, "status": "pending", "started_at": None,
                                                  "completed_at": None, "summary": "", "output_count": 0})
            task.update(status="running", started_at=_now(), completed_at=None, summary=summary)
            self._history.append({"time": _now(), "event": "started", "agent": agent, "detail": summary})

    def complete(self, agent: str, summary: str = "", output_count: int = 0) -> None:
        with self._lock:
            task = self._tasks[agent]
            task.update(status="completed", completed_at=_now(), summary=summary, output_count=output_count)
            self._history.append({"time": _now(), "event": "completed", "agent": agent, "detail": summary})

    def fail(self, agent: str, error: str) -> None:
        with self._lock:
            task = self._tasks[agent]
            task.update(status="failed", completed_at=_now(), summary=error)
            self._history.append({"time": _now(), "event": "failed", "agent": agent, "detail": error})

    def add_evidence(self, candidate_id: str, field: str, snippet: str) -> None:
        if not snippet:
            return
        with self._lock:
            self._evidence.append({"candidate_id": candidate_id, "field": field, "snippet": snippet})

    def set_final_result(self, status: str, summary: str) -> None:
        with self._lock:
            self._final_result = {"status": status, "summary": summary, "completed_at": _now()}
            self._history.append({"time": _now(), "event": "final_result", "agent": "Orchestrator", "detail": summary})

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "tasks": [dict(task) for task in self._tasks.values()],
                "evidence": [dict(item) for item in self._evidence],
                "history": [dict(item) for item in self._history],
                "final_result": dict(self._final_result),
            }
