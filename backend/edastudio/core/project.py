"""Project files (.edaproj): a zip with the data (CSV) + JSON manifest.

No pickles - opening a project file can never execute code.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .. import __version__
from .errors import UserError
from .infer import column_profile
from .io import ImportOptions
from .session import DatasetConfig, Selection, Session

FORMAT = 2


def _dtype_tag(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "bool"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_numeric_dtype(s):
        return "float"
    return "text"


def _manifest(session: Session, ui: dict | None) -> dict:
    return {
        "id": session.id,
        "title": session.title,
        "name": session.name,
        "source": {k: v for k, v in session.source.items() if k != "project"},
        "import_options": session.import_options.model_dump(),
        "notes": session.notes,
        "config": session.config.model_dump(),
        "derived": session.derived,
        "dtypes": {c: _dtype_tag(session.df[c]) for c in session.df.columns},
        "columns": list(session.df.columns),
        "selections": [{**s.to_json(), "rows": s.rows.tolist()} for s in session.selections],
        "sel_counter": session._sel_counter,
        "ui": ui or {},
    }


def _csv(session: Session) -> str:
    buf = io.StringIO()
    session.df.to_csv(buf, index=False, date_format="%Y-%m-%dT%H:%M:%S.%f")
    return buf.getvalue()


TRAINED_PREFIXES = ("predict:", "forecast:")


def _trained_results(s: Session) -> dict:
    """Results of trained models (minutes of work) are kept in the project; everything else is recomputed quickly."""
    out = {}
    for k, v in s.results.items():
        if isinstance(k, str) and k.startswith(TRAINED_PREFIXES) and isinstance(v, dict):
            out[k] = {**v, "_current": v.get("version") == s.version}
    return out


def _restore_results(s: Session, trained: dict) -> None:
    for k, v in trained.items():
        if isinstance(v, dict) and k.startswith(TRAINED_PREFIXES):
            current = v.pop("_current", False)
            v["version"] = s.version if current else -1  # still valid for the saved settings -> not stale after reopening
            s.results[k] = v


def save(sessions: list[Session], path: str, name: str, active: str | None, uis: dict[str, dict] | None = None) -> str:
    """Write a project with one or more datasets. Layout: manifest.json + datasets/<id>/{manifest.json,data.csv}."""
    p = Path(path)
    if p.suffix.lower() != ".edaproj":
        p = p.with_suffix(".edaproj")
    uis = uis or {}
    manifest = {
        "format": FORMAT,
        "app_version": __version__,
        "name": name,
        "active": active,
        "datasets": [s.id for s in sessions],
    }
    tmp = p.with_suffix(".edaproj.tmp")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            z.writestr("manifest.json", json.dumps(manifest, indent=1, default=str))
            for s in sessions:
                z.writestr(f"datasets/{s.id}/manifest.json", json.dumps(_manifest(s, uis.get(s.id, s.ui)), indent=1, default=str))
                z.writestr(f"datasets/{s.id}/data.csv", _csv(s))
                trained = _trained_results(s)
                if trained:
                    z.writestr(f"datasets/{s.id}/models.json", json.dumps(trained, default=str))
        tmp.replace(p)
    except OSError as exc:
        raise UserError(f"Could not save project: {exc}") from exc
    return str(p)


def _session(manifest: dict, raw: bytes, path: str) -> Session:
    dtypes = manifest.get("dtypes", {})
    df = pd.read_csv(io.BytesIO(raw), low_memory=False, keep_default_na=True, na_values=[""])
    df.columns = manifest.get("columns", list(df.columns))
    for c, t in dtypes.items():
        if c not in df.columns:
            continue
        if t == "datetime":
            df[c] = pd.to_datetime(df[c], errors="coerce")
        elif t == "float":
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        elif t == "bool":
            df[c] = df[c].map({True: True, False: False, "True": True, "False": False})
        else:
            df[c] = df[c].astype("string").astype(object).where(df[c].notna(), None)
    s = Session(
        df=df, name=manifest.get("name", Path(path).stem), source={**manifest.get("source", {}), "project": str(path)},
        import_options=ImportOptions(**manifest.get("import_options", {})), notes=manifest.get("notes", []),
        title=manifest.get("title") or "",
    )
    if manifest.get("id"):
        s.id = str(manifest["id"])
    s.profiles = {c: column_profile(df[c]) for c in df.columns}
    s.config = DatasetConfig(**manifest["config"])
    s.derived = [c for c in manifest.get("derived", []) if c in df.columns]
    s._sel_counter = int(manifest.get("sel_counter", 0))
    for sel in manifest.get("selections", []):
        rows = np.asarray(sel.get("rows", []), dtype=int)
        rows = rows[(rows >= 0) & (rows < len(df))]
        s.selections.append(Selection(id=sel["id"], name=sel["name"], color=sel["color"], rows=rows, source=sel.get("source", "lasso")))
    # make sure every column has a config entry
    from .infer import suggest_role
    from .session import ColumnConfig

    for c in df.columns:
        if c not in s.config.columns:
            p = s.profiles[c]
            s.config.columns[c] = ColumnConfig(kind=p["detected"], role=suggest_role(p))
    ui = manifest.get("ui", {}) or {}
    s.ui = {k: ui[k] for k in ("enabled", "page", "pageState") if k in ui}
    s.bump()
    return s


def load(path: str) -> dict:
    """Returns {"name", "active", "sessions": [Session]} - also reads single-dataset projects of format 1."""
    try:
        with zipfile.ZipFile(path) as z:
            manifest = json.loads(z.read("manifest.json"))
            if manifest.get("format", 0) > FORMAT:
                raise UserError("This project was saved with a newer version of EDA Studio.", "Update EDA Studio to open it.")
            if "datasets" in manifest:
                parts = [(json.loads(z.read(f"datasets/{d}/manifest.json")), z.read(f"datasets/{d}/data.csv")) for d in manifest["datasets"]]
                names = set(z.namelist())
                trained = {d: json.loads(z.read(f"datasets/{d}/models.json")) for d in manifest["datasets"] if f"datasets/{d}/models.json" in names}
            else:  # format 1: one dataset at the root
                parts = [(manifest, z.read("data.csv"))]
                trained = {}
    except UserError:
        raise
    except (OSError, KeyError, zipfile.BadZipFile, ValueError) as exc:
        raise UserError(f"Not a valid EDA Studio project: {exc}") from exc
    sessions = [_session(m, raw, path) for m, raw in parts]
    for sess in sessions:
        _restore_results(sess, trained.get(sess.id) or {})
    if not sessions:
        raise UserError("This project contains no datasets.")
    if "datasets" in manifest:
        name, active = manifest.get("name") or Path(path).stem, manifest.get("active")
    else:
        ui = manifest.get("ui", {}) or {}
        name, active = ui.get("projectName") or Path(path).stem, sessions[0].id
    return {"name": name, "active": active if any(s.id == active for s in sessions) else sessions[0].id, "sessions": sessions}
