"""Progress, results and cancelling of background computations (model training)."""

from __future__ import annotations

from fastapi import APIRouter

from ..core import jobs
from ..core.registry import ModuleSpec
from ..core.session import current

router = APIRouter()


@router.get("/active")
def active(kind: str | None = None):
    s = current()
    return {"jobs": [j.to_json() for j in jobs.active(s.id, kind)]}


@router.get("/{job_id}")
def status(job_id: str, result: bool = True):
    return jobs.get(job_id).to_json(with_result=result)


@router.post("/{job_id}/cancel")
def cancel(job_id: str):
    return jobs.cancel(job_id).to_json()


MODULE = ModuleSpec(id="jobs", title="Background jobs", router=router, order=5)
