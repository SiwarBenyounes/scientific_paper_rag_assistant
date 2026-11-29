"""Optional stage instrumentation hooks used by the evaluation runner."""

from __future__ import annotations

from contextlib import contextmanager
import time
from typing import Any, Iterator, Literal, Protocol


StageStatus = Literal["ok", "failed", "skipped", "fallback"]


class StageRecorder(Protocol):
    def record_stage(
        self,
        stage: str,
        *,
        status: StageStatus,
        duration_ms: float | None,
        details: dict[str, Any],
        error: str | None = None,
    ) -> None: ...


@contextmanager
def timed_stage(
    recorder: StageRecorder | None,
    stage: str,
    *,
    details: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Record a stage; use the yielded mapping for details added during the stage."""
    stage_details = dict(details or {})
    if recorder is None:
        yield stage_details
        return

    started = time.perf_counter()
    try:
        yield stage_details
    except Exception as exc:
        recorder.record_stage(
            stage,
            status="failed",
            duration_ms=round((time.perf_counter() - started) * 1000, 3),
            details=stage_details,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    else:
        recorder.record_stage(
            stage,
            status="ok",
            duration_ms=round((time.perf_counter() - started) * 1000, 3),
            details=stage_details,
        )
