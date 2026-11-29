"""Atomic checkpoint helpers for resumable evaluation runs."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON to a sibling temporary file then atomically replace target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def load_checkpoint(
    path: Path,
    *,
    dataset_sha256: str,
    top_k: int,
    pdf_files: list[str],
) -> dict[str, dict[str, Any]]:
    """Load prior rows only when the run inputs match exactly."""
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "dataset_sha256": dataset_sha256,
        "top_k": top_k,
        "pdf_files": pdf_files,
    }
    actual = {key: payload.get(key) for key in expected}
    if actual != expected:
        raise ValueError(
            "Checkpoint inputs do not match this run. Use a new checkpoint or "
            "remove the old checkpoint explicitly."
        )
    rows = payload.get("results", [])
    if not isinstance(rows, list):
        raise ValueError("Checkpoint results must be a list.")
    return {str(row["id"]): row for row in rows if isinstance(row, dict) and "id" in row}

