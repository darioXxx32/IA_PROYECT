"""Atomic, per-process status files used by the local live dashboard."""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    # On Windows, a concurrent API reader or antivirus scanner can briefly
    # hold the destination while it is opened. Retry the atomic swap briefly.
    for attempt in range(12):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(0.02)


class StatusReporter:
    """Writes a separate heartbeat file for one coordinator or one farm."""

    def __init__(self, path: Path, **initial: Any):
        self.path = path
        self._lock = threading.Lock()
        initial_time = utc_now()
        self._state: dict[str, Any] = {"updated_at": initial_time, "event_at": initial_time,
                                      "pid": os.getpid(), **initial}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.flush()

    def update(self, **fields: Any) -> None:
        with self._lock:
            now = utc_now()
            if fields:
                self._state.update(fields)
                self._state["event_at"] = now
            self._state["updated_at"] = now
            write_json_atomic(self.path, self._state)

    def flush(self) -> None:
        self.update()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def start_heartbeat(self, seconds: float = 3.0) -> None:
        if self._thread and self._thread.is_alive():
            return

        def beat() -> None:
            while not self._stop.wait(seconds):
                self.flush()

        self._thread = threading.Thread(target=beat, daemon=True, name="live-status-heartbeat")
        self._thread.start()

    def stop_heartbeat(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1)


def process_is_fresh(payload: dict[str, Any], max_age_seconds: float = 12.0) -> bool:
    value = payload.get("updated_at")
    if not isinstance(value, str):
        return False
    try:
        updated = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return time.time() - updated.timestamp() <= max_age_seconds
