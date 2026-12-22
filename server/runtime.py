"""In-memory live log broadcaster + control-dir activity tracker for ByeMark server."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any


def get_control_dir() -> Path:
    d = Path(os.environ.get("BYEMARK_CONTROL_DIR", "/tmp/byemark_ctrl" if os.name != "nt" else ".byemark_ctrl"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def touch_activity(reason: str = "") -> None:
    """Record latest job or terminal activity timestamp for 30m idle auto-shutdown."""
    try:
        ctrl = get_control_dir()
        (ctrl / "last_activity.ts").write_text(f"{time.time():.3f}", encoding="utf-8")
    except Exception:
        pass


def set_active_job_count(count: int) -> None:
    """Record how many jobs are actively running so idle watchdog never interrupts a job."""
    try:
        ctrl = get_control_dir()
        (ctrl / "active_jobs.count").write_text(str(max(0, int(count))), encoding="utf-8")
        touch_activity("active_jobs")
    except Exception:
        pass


def trigger_shutdown() -> None:
    ctrl = get_control_dir()
    (ctrl / "shutdown.flag").write_text(f"{time.time():.3f}", encoding="utf-8")


class LogHub:
    """Thread-safe ring buffer that fans out server/pipeline logs to WebSocket subscribers."""

    def __init__(self, max_lines: int = 250) -> None:
        self._buffer: deque[dict[str, Any]] = deque(maxlen=max_lines)
        self._lock = threading.Lock()
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []

    def emit(self, line: str, level: str = "INFO") -> None:
        text = line.rstrip("\r\n")
        if not text:
            return
        entry = {"type": "log", "ts": round(time.time(), 2), "level": level, "line": text}
        with self._lock:
            self._buffer.append(entry)
            subs = list(self._subscribers)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(self._enqueue_nowait, q, entry)
            except Exception:
                pass

    @staticmethod
    def _enqueue_nowait(q: asyncio.Queue, item: dict[str, Any]) -> None:
        if q.full():
            try:
                q.get_nowait()
            except Exception:
                pass
        try:
            q.put_nowait(item)
        except Exception:
            pass

    def history(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._buffer)

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        with self._lock:
            self._subscribers.append((loop, q))
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers = [(lp, sq) for (lp, sq) in self._subscribers if sq is not q]


class _HubLoggingHandler(logging.Handler):
    def __init__(self, hub: LogHub) -> None:
        super().__init__()
        self.hub = hub

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self.hub.emit(msg, level=record.levelname)
        except Exception:
            pass


log_hub = LogHub()


def install_log_capture() -> None:
    """Attach LogHub to uvicorn/fastapi/byemark loggers so Kaggle logs stream over WS."""
    handler = _HubLoggingHandler(log_hub)
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "byemark", "server"):
        lg = logging.getLogger(name)
        if not any(isinstance(h, _HubLoggingHandler) for h in lg.handlers):
            lg.addHandler(handler)
            if lg.level == logging.NOTSET:
                lg.setLevel(logging.INFO)
