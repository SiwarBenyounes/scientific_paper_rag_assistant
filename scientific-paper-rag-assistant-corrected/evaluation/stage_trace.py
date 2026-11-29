"""Structured evaluation-only stage traces."""

from __future__ import annotations

from typing import Any

from backend.core.stage_instrumentation import StageStatus


class StageTrace:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def record_stage(
        self,
        stage: str,
        *,
        status: StageStatus,
        duration_ms: float | None,
        details: dict[str, Any],
        error: str | None = None,
    ) -> None:
        event: dict[str, Any] = {
            "stage": stage,
            "status": status,
            "duration_ms": duration_ms,
            "details": dict(details),
        }
        if error is not None:
            event["error"] = error
        self.events.append(event)

    def latest(self, stage: str) -> dict[str, Any] | None:
        return next(
            (event for event in reversed(self.events) if event["stage"] == stage),
            None,
        )

    def first_failure(self) -> dict[str, Any] | None:
        return next(
            (event for event in self.events if event["status"] == "failed"),
            None,
        )
