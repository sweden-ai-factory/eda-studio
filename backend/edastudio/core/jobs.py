"""Background jobs for long computations (model training): progress, cancel, result.

A job runs in its own thread on a fixed session object, so switching datasets in the UI while a model trains is
safe. Only one job trains at a time (they compete for the same CPU cores); later jobs wait in the queue.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from .errors import UserError

log = logging.getLogger("edastudio")

_RUN_LOCK = threading.Lock()  # one training at a time
_JOBS: dict[str, "Job"] = {}
_JOBS_LOCK = threading.Lock()
KEEP_FINISHED = 30


class Cancelled(Exception):
    pass


@dataclass
class Job:
    id: str
    kind: str
    dataset: str
    key: str  # what it computes, e.g. "predict:nn:Titer" - the UI finds a running job by it
    title: str
    status: str = "queued"  # queued | running | done | error | cancelled
    progress: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: str | None = None
    hint: str | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    # ---------------------------------------------------------------- called by the worker
    def update(self, **kw: Any) -> None:
        """Merge progress fields; raises Cancelled when the user pressed Cancel."""
        self.progress = {**self.progress, **kw}
        if self.cancel_event.is_set():
            raise Cancelled()

    def check(self) -> None:
        if self.cancel_event.is_set():
            raise Cancelled()

    def to_json(self, with_result: bool = False) -> dict[str, Any]:
        out = {
            "id": self.id, "kind": self.kind, "key": self.key, "title": self.title, "status": self.status,
            "progress": self.progress, "error": self.error, "hint": self.hint,
            "seconds": round((self.finished or time.time()) - self.started, 1),
        }
        if with_result and self.status == "done":
            out["result"] = self.result
        return out


def start(kind: str, key: str, title: str, dataset: str, fn: Callable[[Job], Any], on_done: Callable[[Any], None] | None = None) -> Job:
    """Run `fn(job)` in the background. A job with the same key that is still running is cancelled first."""
    with _JOBS_LOCK:
        for j in _JOBS.values():
            if j.key == key and j.dataset == dataset and j.status in ("queued", "running"):
                j.cancel_event.set()
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, dataset=dataset, key=key, title=title)
        _JOBS[job.id] = job
        _prune()

    def worker() -> None:
        with _RUN_LOCK:
            if job.cancel_event.is_set():
                job.status, job.finished = "cancelled", time.time()
                return
            job.status = "running"
            job.started = time.time()
            try:
                res = fn(job)
                job.check()
                job.result = res
                if on_done is not None:
                    on_done(res)
                job.status = "done"
            except Cancelled:
                job.status = "cancelled"
            except UserError as exc:
                job.status, job.error, job.hint = "error", exc.message, exc.hint
            except MemoryError:
                job.status, job.error, job.hint = "error", "Not enough memory for this model.", "Use the Quick preset or fewer rows/variables."
            except Exception as exc:  # noqa: BLE001
                log.error("Job %s (%s) failed:\n%s", job.id, job.title, traceback.format_exc())
                job.status, job.error = "error", f"{exc.__class__.__name__}: {exc}"
                job.hint = "Details are in the log file (%APPDATA%/EDA Studio/eda_studio.log)."
            finally:
                job.finished = time.time()
                log.info("Job %s %s: %s after %.1fs", job.kind, job.key, job.status, job.finished - job.started)

    threading.Thread(target=worker, name=f"job-{job.id}", daemon=True).start()
    return job


def get(job_id: str) -> Job:
    job = _JOBS.get(job_id)
    if job is None:
        raise UserError("This computation is no longer available.", "Start it again.", status=404)
    return job


def cancel(job_id: str) -> Job:
    job = get(job_id)
    job.cancel_event.set()
    if job.status == "queued":
        job.status = "cancelled"
    return job


def active(dataset: str, kind: str | None = None) -> list[Job]:
    return [j for j in _JOBS.values() if j.dataset == dataset and j.status in ("queued", "running") and (kind is None or j.kind == kind)]


def any_running() -> bool:
    """True while any training is queued or running (the launcher does not stop then)."""
    return any(j.status in ("queued", "running") for j in list(_JOBS.values()))


def _prune() -> None:
    done = sorted((j for j in _JOBS.values() if j.status not in ("queued", "running")), key=lambda j: j.finished or 0)
    for j in done[:-KEEP_FINISHED]:
        _JOBS.pop(j.id, None)
