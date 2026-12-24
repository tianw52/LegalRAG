"""Chat step timing: what the chat is doing now, and how long that usually takes.

Every chat message is a list of steps (read the sources, search again, build a
graph, write, check the answer …).  ``StepClock`` sends two events per step:

    {"event": "step_start", "id", "kind", "message", "estimate"}
    {"event": "step_end", "id", "kind", "duration_s", "ok"}

``estimate`` is ``{"median_s", "low_s", "high_s", "n"}`` from the real
durations of earlier steps of the same kind and model (``StepTimes``), or null
while there are fewer than ``MIN_SAMPLES``.  The range is the 10th-90th
percentile, so about 8 of 10 runs fall inside it.

Durations are kept in memory (last ``KEEP`` per kind and model) and appended to
``logs/chat_step_times.jsonl`` so estimates survive a restart.  The same steps
go into the message's trace (``trace.data["chat_steps"]``) for profiling.
"""

from __future__ import annotations

import json
import logging
import statistics
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TIMES_FILE = Path("logs/chat_step_times.jsonl")
KEEP = 50
MIN_SAMPLES = 3
RANGE_Q = (0.1, 0.9)
LOAD_LINES = 5000

STEP_TEXT = {
    "think": "Reading the sources and your message",
    "think_more": "Reading the results",
    "write": "Writing the answer",
    "verify": "Checking the answer against the sources",
    "summary": "Summarising the earlier messages",
}


def _quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile of an already sorted list (q in 0..1)."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


class StepTimes:
    """Recent step durations per (kind, model), with a file so they survive restarts."""

    def __init__(self, path: Path | None = TIMES_FILE, keep: int = KEEP) -> None:
        self.path = path
        self.keep = keep
        self._data: dict[tuple[str, str], deque[float]] = defaultdict(lambda: deque(maxlen=self.keep))
        self._lock = threading.Lock()
        self._loaded = path is None

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.path or not self.path.exists():
            return
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()[-LOAD_LINES:]
        except OSError as exc:
            logger.warning("Could not read %s: %s", self.path, exc)
            return
        for line in lines:
            try:
                row = json.loads(line)
                if row.get("ok", True):
                    self._data[(row["kind"], row.get("model") or "")].append(float(row["duration_s"]))
            except (ValueError, KeyError, TypeError):
                continue

    def add(self, kind: str, model: str, duration_s: float, ok: bool = True) -> None:
        with self._lock:
            self._load()
            if ok:
                self._data[(kind, model)].append(duration_s)
            if self.path:
                row = {"at": datetime.now(UTC).isoformat(timespec="seconds"), "kind": kind, "model": model,
                       "duration_s": round(duration_s, 3), "ok": ok}
                try:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    with self.path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
                except OSError as exc:
                    logger.warning("Could not write %s: %s", self.path, exc)

    def estimate(self, kind: str, model: str) -> dict[str, Any] | None:
        with self._lock:
            self._load()
            vals = sorted(self._data.get((kind, model), ()))
        if len(vals) < MIN_SAMPLES:
            return None
        lo_q, hi_q = RANGE_Q
        return {
            "median_s": round(statistics.median(vals), 1),
            "low_s": round(_quantile(vals, lo_q), 1),
            "high_s": round(_quantile(vals, hi_q), 1),
            "n": len(vals),
        }


_TIMES: StepTimes | None = None


def step_times() -> StepTimes:
    """The process-wide store (created on first use)."""
    global _TIMES
    if _TIMES is None:
        _TIMES = StepTimes()
    return _TIMES


class StepClock:
    """Times the steps of one chat message and sends step_start / step_end events."""

    def __init__(self, emit: Callable[[dict[str, Any]], None], model: str = "",
                 times: StepTimes | None = None, record: list[dict[str, Any]] | None = None) -> None:
        self.emit = emit
        self.model = model
        self.times = times if times is not None else step_times()
        self.record = record if record is not None else []
        self._open: dict[str, tuple[str, float, str, dict | None]] = {}
        self._n = 0
        self._t0 = time.perf_counter()

    def start(self, kind: str, message: str | None = None) -> str:
        self._n += 1
        step_id = f"s{self._n}"
        message = message or STEP_TEXT.get(kind, kind)
        estimate = self.times.estimate(kind, self.model)
        self._open[step_id] = (kind, time.perf_counter(), message, estimate)
        self.emit({"event": "step_start", "id": step_id, "kind": kind, "message": message, "estimate": estimate})
        return step_id

    def progress(self, step_id: str | None, text: str) -> None:
        """What an open step has produced so far (real output, never a guess)."""
        if step_id in self._open:
            self.emit({"event": "step_progress", "id": step_id, "text": text})

    def end(self, step_id: str | None, ok: bool = True) -> float | None:
        if not step_id or step_id not in self._open:
            return None
        kind, t, message, estimate = self._open.pop(step_id)
        duration = time.perf_counter() - t
        self.times.add(kind, self.model, duration, ok)
        self.record.append({"kind": kind, "message": message, "start_s": round(t - self._t0, 3),
                            "duration_s": round(duration, 3), "ok": ok, "estimate": estimate})
        self.emit({"event": "step_end", "id": step_id, "kind": kind, "duration_s": round(duration, 1), "ok": ok})
        return duration

    def end_kind(self, *kinds: str, ok: bool = True) -> None:
        """End every open step of these kinds (all open steps when none given)."""
        for step_id, (kind, _, _, _) in list(self._open.items()):
            if not kinds or kind in kinds:
                self.end(step_id, ok)

    def is_open(self, *kinds: str) -> bool:
        return any(k in kinds for k, _, _, _ in self._open.values())
