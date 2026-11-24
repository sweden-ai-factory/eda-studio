"""Per-user app data (recent files, temp uploads)."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from .. import APP_NAME


def app_dir() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home())
    p = Path(base) / APP_NAME
    p.mkdir(parents=True, exist_ok=True)
    return p


def upload_dir() -> Path:
    p = Path(tempfile.gettempdir()) / "eda_studio_uploads"
    p.mkdir(parents=True, exist_ok=True)
    return p


def is_upload(path: str | Path) -> bool:
    """True for files copied into the temporary upload folder (drag & drop in a browser)."""
    try:
        return Path(path).resolve().is_relative_to(upload_dir().resolve())
    except OSError:
        return False


def _recent_file() -> Path:
    return app_dir() / "recent.json"


def recent() -> list[dict[str, Any]]:
    try:
        items = json.loads(_recent_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for it in items:
        if isinstance(it, dict) and it.get("path") and Path(it["path"]).exists() and not is_upload(it["path"]):
            out.append(it)
    return out


def add_recent(path: str, kind: str, rows: int | None = None, cols: int | None = None, title: str | None = None, n_datasets: int | None = None) -> None:
    p = str(Path(path).resolve())
    if is_upload(p):
        return  # temp uploads are not worth remembering
    items = [it for it in recent() if it.get("path") != p]
    items.insert(0, {"path": p, "name": Path(p).name, "kind": kind, "opened": time.time(), "rows": rows, "cols": cols, "title": title, "n_datasets": n_datasets})
    try:
        _recent_file().write_text(json.dumps(items[:12], indent=1), encoding="utf-8")
    except OSError:
        pass


def remove_recent(path: str) -> None:
    items = [it for it in recent() if it.get("path") != path]
    try:
        _recent_file().write_text(json.dumps(items, indent=1), encoding="utf-8")
    except OSError:
        pass
