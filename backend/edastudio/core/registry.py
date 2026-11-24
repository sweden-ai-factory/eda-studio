"""Plug-in registry for analysis modules.

A module is any python file in ``edastudio/modules`` that defines::

    MODULE = ModuleSpec(id="mymodule", title="My module", router=router, order=50)

Its FastAPI ``router`` is mounted automatically under ``/api/<id>``. That is
all that is needed on the backend to add a new analysis - see README.md.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from dataclasses import dataclass, field

from fastapi import APIRouter

log = logging.getLogger("edastudio")

# Used as a fallback when package scanning is unavailable (e.g. some frozen builds).
BUILTIN_MODULES = ("dataset", "univariate", "pca", "clustering", "tsne", "pls", "embed", "predict", "forecast", "jobs", "report", "about")


@dataclass
class ModuleSpec:
    id: str
    title: str
    router: APIRouter
    order: int = 100
    description: str = ""
    tags: list[str] = field(default_factory=list)


def discover() -> list[ModuleSpec]:
    from .. import modules as pkg

    specs: list[ModuleSpec] = []
    names = sorted(m.name for m in pkgutil.iter_modules(pkg.__path__))
    if not names:  # frozen builds without a file system view of the package
        names = list(BUILTIN_MODULES)
    for name in names:
        if name.startswith("_"):
            continue
        try:
            mod = importlib.import_module(f"{pkg.__name__}.{name}")
        except Exception:  # noqa: BLE001 - a broken plug-in must not take the app down
            log.exception("Failed to import module %s", name)
            continue
        spec = getattr(mod, "MODULE", None)
        if isinstance(spec, ModuleSpec):
            specs.append(spec)
    specs.sort(key=lambda s: s.order)
    return specs
