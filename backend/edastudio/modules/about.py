"""About EDA Studio: version, license, citation and the bundled open-source components."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter

from .. import __version__
from ..core.registry import ModuleSpec

router = APIRouter()

AUTHOR = "Benedikt Neyses"
COPYRIGHT = "Copyright 2026 Benedikt Neyses"
LICENSE_NAME = "Apache License 2.0"
REPOSITORY = "https://github.com/sweden-ai-factory/eda-studio"
CITATION = f"Data analysis was performed with EDA Studio {__version__} (Benedikt Neyses, Sweden AI Factory; {REPOSITORY})."


def _find(name: str) -> Path | None:
    """The file in the app's assets (packaged app) or, during development, at the repository root."""
    here = Path(__file__).resolve()
    candidates = [here.parents[1] / "assets" / name, here.parents[3] / name]
    try:
        from ..server import resource_dir

        candidates.insert(1, resource_dir() / "edastudio" / "assets" / name)
    except Exception:  # noqa: BLE001
        pass
    return next((c for c in candidates if c.exists()), None)


@router.get("")
def about():
    lic = _find("LICENSE.txt")
    third = _find("third_party.json")
    return {
        "name": "EDA Studio",
        "version": __version__,
        "author": AUTHOR,
        "copyright": COPYRIGHT,
        "license_name": LICENSE_NAME,
        "repository": REPOSITORY,
        "citation": CITATION,
        "license": lic.read_text(encoding="utf-8") if lic else "The license file is missing from this installation.",
        "third_party": json.loads(third.read_text(encoding="utf-8")) if third else [],
    }


MODULE = ModuleSpec(id="about", title="About", router=router, order=1)
