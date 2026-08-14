"""
Jobs
====
Run the pipeline in the background, one at a time, and let something else watch.

A render is minutes of work behind a single blocking call that prints as it
goes. The app needs three things from that: to start it without blocking the
request, to know which stage it is on, and to show the same output the terminal
would have shown. So a job owns a thread, a stage, and a rolling log, and the
web layer only ever reads those.

Jobs run strictly one at a time. Not a simplification — two renders on one
machine contend for the same ffmpeg threads and the same API rate limits, and
finish later than they would have run in sequence.
"""

from __future__ import annotations

import io
import itertools
import json
import os
import queue
import re
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from config import PROJECTS_DIR
from modules.pipeline import STAGE_LABELS, STAGE_ORDER, Event

# Enough scrollback to cover a whole render's chatter without holding a
# five-minute film's worth of ffmpeg progress lines in memory forever.
MAX_LOG_LINES = 4000

# Progress bars repaint with a carriage return. Kept verbatim they turn a log
# into thousands of near-identical lines, so a line ending in \r replaces the
# previous one instead of following it.
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

_ids = itertools.count(1)


@dataclass
class Job:
    kind: str
    title: str
    params: dict = field(default_factory=dict)

    id: str = field(default_factory=lambda: f"job-{next(_ids)}")
    status: str = "queued"           # queued | running | done | failed | cancelled
    stage: str = ""
    stage_index: int = 0
    stage_total: int = len(STAGE_ORDER)
    detail: str = ""
    error: str = ""
    project: str = ""                # slug, once one exists
    video: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    finished_at: float = 0.0

    _log: list[str] = field(default_factory=list, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _cancelled: bool = False

    # ── Log ──────────────────────────────────────────────────────────────
    def write(self, text: str) -> None:
        """Append captured output, folding carriage-return repaints together."""
        if not text:
            return
        with self._lock:
            for chunk in text.replace("\r\n", "\n").split("\n"):
                clean = _ANSI.sub("", chunk).rstrip()
                if not clean:
                    continue
                # A repaint of the same progress bar: replace, do not append.
                if self._log and _same_bar(self._log[-1], clean):
                    self._log[-1] = clean
                else:
                    self._log.append(clean)
            if len(self._log) > MAX_LOG_LINES:
                del self._log[: len(self._log) - MAX_LOG_LINES]

    def log_since(self, cursor: int) -> tuple[int, list[str]]:
        with self._lock:
            return len(self._log), list(self._log[cursor:])

    @property
    def log_length(self) -> int:
        with self._lock:
            return len(self._log)

    # ── State ────────────────────────────────────────────────────────────
    @property
    def progress(self) -> float:
        if self.status == "done":
            return 1.0
        if not self.stage_index:
            return 0.0
        return min(1.0, (self.stage_index - 1) / max(self.stage_total, 1))

    @property
    def elapsed(self) -> float:
        if not self.started_at:
            return 0.0
        return (self.finished_at or time.time()) - self.started_at

    def cancel(self) -> bool:
        """Only a job that has not started can be stopped cleanly."""
        if self.status != "queued":
            return False
        self._cancelled = True
        self.status = "cancelled"
        self.finished_at = time.time()
        return True

    def snapshot(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "status": self.status,
            "stage": self.stage,
            "stage_label": STAGE_LABELS.get(self.stage, self.detail or ""),
            "stage_index": self.stage_index,
            "stage_total": self.stage_total,
            "progress": self.progress,
            "project": self.project,
            "video": self.video,
            "error": self.error,
            "elapsed": self.elapsed,
            "created_at": self.created_at,
        }


def _same_bar(previous: str, current: str) -> bool:
    """Two lines are the same repainting progress bar if they share a prefix."""
    head = current.split(":")[0]
    return bool(head) and len(head) < 40 and previous.startswith(head) and "%" in current


class _Tee(io.TextIOBase):
    """Write to the job's log and to the real stream, so both stay useful."""

    def __init__(self, job: Job, passthrough):
        self.job = job
        self.passthrough = passthrough

    def write(self, text: str) -> int:  # noqa: D102
        self.job.write(text)
        try:
            self.passthrough.write(text)
        except Exception:  # noqa: BLE001 — a closed terminal must not kill a render
            pass
        return len(text)

    def flush(self) -> None:  # noqa: D102
        try:
            self.passthrough.flush()
        except Exception:  # noqa: BLE001
            pass


# Where finished jobs are remembered between restarts.
#
# The queue used to live entirely in memory, so restarting the app — which
# happens on every code change — erased it. Everything the user had made that
# session vanished from the Queue tab while the videos sat on disk, which read
# as "the queue is broken" because from the outside it is.
#
# Only the record is restored, never the work: a job that was running when the
# process died is shown as interrupted rather than silently resumed, because
# resuming something whose thread is gone is how you get two renders writing to
# one file.
# Keep queue history beside this installation's generated projects. The old
# home-wide cache made a brand-new clone display jobs created by another copy
# of the app on the same user account.
HISTORY = Path(os.getenv("JOB_HISTORY", PROJECTS_DIR / ".jobs.json"))
HISTORY_LIMIT = 60


class Runner:
    """A single-worker queue. Submit callables, watch them run."""

    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.order: list[str] = []
        self._queue: queue.Queue[tuple[Job, Callable[[Job], Any]]] = queue.Queue()
        self._lock = threading.Lock()
        self._restore()
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    # ── Persistence ──────────────────────────────────────────────────────
    def _restore(self) -> None:
        try:
            saved = json.loads(HISTORY.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 — a missing or corrupt file is not news
            return

        for entry in saved[-HISTORY_LIMIT:]:
            try:
                job = Job(
                    id=entry["id"], kind=entry.get("kind", ""),
                    title=entry.get("title", ""), params={},
                )
                # `progress` and `elapsed` are computed, not stored.
                for field in ("stage", "stage_index", "stage_total",
                              "project", "video", "error", "created_at"):
                    if entry.get(field) is not None:
                        setattr(job, field, entry[field])
                # Nothing is mid-flight after a restart, whatever the file says.
                job.status = ("interrupted" if entry.get("status") in
                              ("running", "queued") else entry.get("status", "done"))
                self.jobs[job.id] = job
                self.order.append(job.id)
            except Exception:  # noqa: BLE001
                continue

    def _persist(self) -> None:
        try:
            with self._lock:
                ids = self.order[-HISTORY_LIMIT:]
                rows = [self.jobs[i].snapshot() for i in ids if i in self.jobs]
            HISTORY.parent.mkdir(parents=True, exist_ok=True)
            HISTORY.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        except Exception:  # noqa: BLE001 — bookkeeping must never fail a render
            pass

    # ── Submission ───────────────────────────────────────────────────────
    def submit(self, job: Job, work: Callable[[Job], Any]) -> Job:
        with self._lock:
            self.jobs[job.id] = job
            self.order.append(job.id)
        self._persist()
        self._queue.put((job, work))
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def listing(self, limit: int = 40) -> list[dict]:
        with self._lock:
            ids = self.order[-limit:][::-1]
        return [self.jobs[i].snapshot() for i in ids if i in self.jobs]

    @property
    def busy(self) -> bool:
        return any(j.status == "running" for j in self.jobs.values())

    # ── The worker ───────────────────────────────────────────────────────
    def _loop(self) -> None:
        import contextlib
        import sys

        while True:
            job, work = self._queue.get()
            if job._cancelled:
                continue

            job.status = "running"
            job.started_at = time.time()
            tee_out, tee_err = _Tee(job, sys.__stdout__), _Tee(job, sys.__stderr__)

            try:
                with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
                    work(job)
                job.status = "done"
            except Exception as exc:  # noqa: BLE001 — a failed job is data, not a crash
                job.status = "failed"
                # Some failures are a sentence, not a stack. An empty API
                # balance is the user's to fix and there is nothing in the
                # traceback that helps them do it.
                if type(exc).__name__ == "OutOfCredit":
                    job.error = str(exc)
                    job.write(f"❌  {exc}")
                else:
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.write(traceback.format_exc())
            finally:
                job.finished_at = time.time()
                # Written after every job rather than on shutdown: the app is
                # killed far more often than it is closed politely, and a
                # history that only survives a clean exit is no history.
                self._persist()
                self._queue.task_done()


def listener_for(job: Job) -> Callable[[Event], None]:
    """A pipeline listener that keeps the job's stage in step with the run."""

    def on_event(event: Event) -> None:
        job.stage = event.stage
        job.stage_index = event.step
        job.stage_total = event.total
        job.detail = event.label
        if event.status == "start":
            job.write(f"▶  [{event.step}/{event.total}] {event.label}…")
        elif event.status == "failed":
            job.write(f"❌  {event.label} — {event.detail}")

    return on_event


runner = Runner()
