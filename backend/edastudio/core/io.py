"""Robust tabular file import (CSV/TSV/TXT and Excel).

* detects encoding, delimiter, decimal separator and header row
* cleans column names, drops empty rows/columns
* converts text columns that are really numbers or dates
Every automatic decision is reported back so the UI can show it and let the
user override it in the import dialog.
"""

from __future__ import annotations

import csv
import io
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel

from .errors import UserError

EXCEL_EXT = {".xlsx", ".xlsm", ".xls"}
TEXT_EXT = {".csv", ".tsv", ".txt", ".dat", ".tab"}
ENCODINGS = ["utf-8-sig", "utf-8", "cp1252", "latin-1"]
SEPARATORS = [",", ";", "\t", "|"]
NA_VALUES = ["", "NA", "N/A", "n/a", "na", "NaN", "nan", "NULL", "null", "None", "none", "#N/A", "#NA", "#VALUE!", "#DIV/0!", "?", "-nan"]

_NUM_DOT = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_NUM_COMMA = re.compile(r"^[+-]?(\d+,\d*|,\d+)([eE][+-]?\d+)?$")
_NUM_COMMA_THOUSANDS = r"^[+-]?(\d{1,3}(\.\d{3})+|\d+)?(,\d*)?([eE][+-]?\d+)?$"
_DATE_HINT =re.compile(r"\d{1,4}[-/.:]\d{1,2}")
_DAYFIRST = re.compile(r"^\s*\d{1,2}\.\d{1,2}\.\d{2,4}")


class ImportOptions(BaseModel):
    sep: str = ","
    decimal: str = "."
    encoding: str = "utf-8"
    header: bool = True
    skip_rows: int = 0
    sheet: str | None = None
    parse_dates: bool = True
    columns: list[str] | None = None  # columns to import (cleaned names, None = all non-empty)


def file_kind(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    if ext in EXCEL_EXT:
        return "excel"
    return "text"


# --------------------------------------------------------------------------- sniff
def _detect_encoding(raw: bytes) -> str:
    for enc in ENCODINGS:
        try:
            raw.decode(enc)
            return enc
        except UnicodeDecodeError:
            # a multi-byte char may be cut at the end of the sample
            try:
                raw[:-4].decode(enc)
                return enc
            except UnicodeDecodeError:
                continue
    return "latin-1"


def _detect_sep(lines: list[str]) -> str:
    best, best_score = ",", -1.0
    for sep in SEPARATORS:
        try:
            counts = [len(r) for r in csv.reader(lines[:80], delimiter=sep) if r]
        except csv.Error:
            continue
        if not counts:
            continue
        vals, freq = np.unique(counts, return_counts=True)
        mode = int(vals[np.argmax(freq)])
        if mode < 2:
            continue
        consistency = freq.max() / len(counts)
        score = consistency * 10 + min(mode, 50) / 50
        if score > best_score:
            best, best_score = sep, score
    return best


def _detect_decimal(lines: list[str], sep: str) -> str:
    if sep == ",":
        return "."
    dot = comma = 0
    for row in csv.reader(lines[1:200], delimiter=sep):
        for f in row:
            f = f.strip()
            if _NUM_COMMA.match(f) and "," in f:
                comma += 1
            elif _NUM_DOT.match(f) and "." in f:
                dot += 1
    return "," if comma > dot else "."


def _looks_numeric(field: str) -> bool:
    f = field.strip()
    return bool(f) and bool(_NUM_DOT.match(f) or _NUM_COMMA.match(f))


def sniff(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise UserError(f"File not found: {path}")
    kind = file_kind(p)
    size = p.stat().st_size
    if kind == "excel":
        sheets = excel_sheets(path)
        opts = ImportOptions(sheet=sheets[0] if sheets else None)
        return {"kind": "excel", "size": size, "sheets": sheets, "options": opts.model_dump()}
    with open(p, "rb") as fh:
        raw = fh.read(512 * 1024)
    if b"\x00" in raw[:4096] and not raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise UserError("This does not look like a text/CSV file.", "Choose a .csv, .tsv, .txt or Excel file.")
    enc = _detect_encoding(raw)
    text = raw.decode(enc, errors="replace")
    lines = text.splitlines()
    if len(raw) == 512 * 1024 and len(lines) > 1:
        lines = lines[:-1]  # last line may be truncated
    lines = [ln for ln in lines if ln.strip()]
    if not lines:
        raise UserError("The file is empty.")
    sep = _detect_sep(lines)
    dec = _detect_decimal(lines, sep)
    header = True
    try:
        first = next(csv.reader([lines[0]], delimiter=sep))
        if first and sum(_looks_numeric(f) for f in first) / len(first) > 0.8:
            header = False
    except (csv.Error, StopIteration):
        pass
    if enc == "utf-8-sig" and not raw.startswith(b"\xef\xbb\xbf"):
        enc = "utf-8"
    opts = ImportOptions(sep=sep, decimal=dec, encoding=enc, header=header)
    return {"kind": "text", "size": size, "sheets": [], "options": opts.model_dump()}


def excel_sheets(path: str) -> list[str]:
    try:
        xl = pd.ExcelFile(path)
        return [str(s) for s in xl.sheet_names]
    except Exception as exc:  # noqa: BLE001
        raise UserError(f"Could not open Excel file: {exc}") from exc


# --------------------------------------------------------------------------- read
# The whole-file read made for the column profile in the import dialog is reused by the import itself.
_FULL: dict[str, Any] = {}


def _cache_key(path: str, options: ImportOptions) -> tuple:
    st = Path(path).stat()
    return (str(Path(path).resolve()), st.st_mtime_ns, st.st_size, tuple(sorted(options.model_dump(exclude={"columns"}).items())))


def clear_cache() -> None:
    _FULL.clear()


def _read_full(path: str, options: ImportOptions) -> tuple[pd.DataFrame, list[str]]:
    """Whole file, cleaned and typed, empty columns kept (cached for the dialog -> import round trip)."""
    key = _cache_key(path, options)
    if _FULL.get("key") != key:
        _FULL.clear()
        df, notes = _read_raw(path, options, None)
        _FULL.update(key=key, df=df, notes=notes)
    return _FULL["df"], list(_FULL["notes"])


def read_table(path: str, options: ImportOptions, nrows: int | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Read and clean a file for import. Returns (dataframe, list of human readable notes).

    Completely empty columns are dropped; `options.columns` (if given) selects the columns to import.
    """
    if nrows is None:
        df, notes = _read_full(path, options)
    else:
        df, notes = _read_raw(path, options, nrows)
    empty = [c for c in df.columns if df[c].isna().all()]
    keep = [c for c in df.columns if c not in empty]
    if options.columns is not None:
        wanted = set(options.columns)
        n_before = len(keep)
        keep = [c for c in keep if c in wanted]
        if n_before > len(keep):
            notes.append(f"{n_before - len(keep)} column(s) left out at import (deselected).")
    if empty:
        notes.append(f"{len(empty)} completely empty column(s) not imported.")
    if not keep:
        raise UserError("No columns selected for import.", "Select at least one column in the import dialog.")
    return df[keep], notes


def _read_raw(path: str, options: ImportOptions, nrows: int | None) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    kind = file_kind(path)
    header = 0 if options.header else None
    try:
        if kind == "excel":
            df = pd.read_excel(
                path, sheet_name=options.sheet or 0, header=header, skiprows=options.skip_rows or None,
                nrows=nrows, na_values=NA_VALUES,
            )
        else:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                df = pd.read_csv(
                    path, sep=options.sep, decimal=options.decimal, encoding=options.encoding,
                    header=header, skiprows=options.skip_rows or None, nrows=nrows,
                    na_values=NA_VALUES, keep_default_na=True, on_bad_lines="warn",
                    low_memory=False, skipinitialspace=True, encoding_errors="replace",
                )
            bad = sum(str(w.message).count("Skipping line") + str(w.message).count("Expected") for w in caught)
            if bad:
                notes.append(f"{bad} malformed line(s) were skipped (wrong number of fields).")
    except UserError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise UserError("The file contains no data.") from exc
    except Exception as exc:  # noqa: BLE001
        raise UserError(f"Could not read the file: {exc}", "Try a different delimiter or encoding in the import dialog.") from exc

    if not options.header:
        df.columns = [f"Column {i + 1}" for i in range(df.shape[1])]
    df = clean_frame(df, options, notes)
    if df.shape[1] == 0 or df.shape[0] == 0:
        raise UserError("No usable rows/columns found in the file.", "Check the delimiter and header settings.")
    return df, notes


def _clean_names(cols: list[Any]) -> list[str]:
    out: list[str] = []
    seen: dict[str, int] = {}
    for i, c in enumerate(cols):
        name = "" if c is None or (isinstance(c, float) and np.isnan(c)) else str(c).strip()
        if not name or name.lower().startswith("unnamed:"):
            name = f"Column {i + 1}"
        base = name
        if name in seen:
            seen[base] += 1
            name = f"{base} ({seen[base]})"
        seen.setdefault(name, 0)
        out.append(name)
    return out


def clean_frame(df: pd.DataFrame, options: ImportOptions, notes: list[str]) -> pd.DataFrame:
    """Clean names, drop empty rows, convert text columns to numbers/dates. Empty columns are kept (see read_table)."""
    df = df.copy()
    df.columns = _clean_names(list(df.columns))
    n0 = len(df)
    df = df.dropna(axis=0, how="all").reset_index(drop=True)
    if len(df) < n0:
        notes.append(f"{n0 - len(df)} completely empty row(s) removed.")

    for col in list(df.columns):
        s = df[col]
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        s_str = s.astype("string").str.strip()
        s_str = s_str.mask(s_str == "")
        nonnull = s_str.dropna()
        if nonnull.empty:
            df[col] = s_str.astype(object)
            continue
        # numbers stored as text (e.g. decimal comma, thousands, stray spaces)
        conv = _try_numeric(nonnull, options.decimal)
        if conv is not None:
            n_bad = int(conv.isna().sum())
            full = _try_numeric(s_str, options.decimal, force=True)
            df[col] = full
            if n_bad:
                notes.append(f"'{col}': {n_bad} non-numeric entr{'y' if n_bad == 1 else 'ies'} set to missing.")
            continue
        # dates
        if options.parse_dates:
            dt = _try_datetime(nonnull)
            if dt is not None:
                df[col] = _to_datetime(s_str, dt)
                continue
        df[col] = s_str.astype(object).where(s_str.notna(), None)
    return df


def _try_numeric(s: pd.Series, decimal: str, force: bool = False) -> pd.Series | None:
    sample = s if force else s.iloc[:5000]
    txt = sample.astype("string")
    if not force:
        # keep codes with leading zeros (e.g. "00123") as text identifiers
        if txt.str.match(r"^0\d+$").mean() > 0.2:
            return None
    t = txt.str.replace(" ", "", regex=False).str.replace(" ", "", regex=False)
    if decimal == ",":
        # '.' is only a thousands separator in proper groups (1.234.567,5) - never in dates like 01.03.2026
        ok = t.str.match(_NUM_COMMA_THOUSANDS)
        t = t.where(ok.fillna(False), None).str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    num = pd.to_numeric(t, errors="coerce")
    if force:
        return num.astype(float)
    ok = num.notna().mean()
    if ok >= 0.95:
        return num
    return None


def _try_datetime(s: pd.Series) -> dict | None:
    sample = s.iloc[:500].astype(str)
    if sample.str.contains(_DATE_HINT).mean() < 0.9:
        return None
    dayfirst = sample.str.match(_DAYFIRST).mean() > 0.5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fmt in (None, "mixed"):
            try:
                parsed = pd.to_datetime(sample, errors="coerce", dayfirst=dayfirst, format=fmt)
            except (ValueError, TypeError):
                continue
            if parsed.notna().mean() >= 0.9:
                return {"dayfirst": dayfirst, "format": fmt}
    return None


def _to_datetime(s: pd.Series, how: dict) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = pd.to_datetime(s, errors="coerce", dayfirst=how["dayfirst"], format=how["format"])
    if getattr(out.dt, "tz", None) is not None:
        out = out.dt.tz_convert(None)
    return out


def preview(path: str, options: ImportOptions, nrows: int = 60) -> dict[str, Any]:
    """First rows, all columns (whether a column is empty is only known from the whole file - see `profile`)."""
    df, notes = _read_raw(path, options, nrows)
    rows = [[_cell(v) for v in r] for r in df.itertuples(index=False, name=None)]
    return {"columns": list(df.columns), "rows": rows, "notes": notes, "dtypes": {c: _dtype_label(df[c]) for c in df.columns}}


def profile(path: str, options: ImportOptions) -> dict[str, Any]:
    """Per-column facts from the WHOLE file, for choosing the columns to import."""
    df, notes = _read_full(path, options)
    n = len(df)
    cols = []
    for c in df.columns:
        s = df[c]
        n_missing = int(s.isna().sum())
        nonnull = s.dropna()
        try:
            n_unique = int(nonnull.nunique()) if len(nonnull) <= 2_000_000 else None
        except TypeError:
            n_unique = int(nonnull.astype(str).nunique())
        first = None
        if n_missing and len(nonnull):
            first = int(np.argmax(s.notna().to_numpy()))
        cols.append({
            "name": c,
            "dtype": _dtype_label(s),
            "n_missing": n_missing,
            "missing": n_missing / n if n else 0.0,
            "n_unique": n_unique,
            "empty": n_missing == n,
            "constant": n_unique == 1,
            "first_row": first,  # first row with a value (late-starting sensors)
        })
    n_empty = sum(c["empty"] for c in cols)
    if n_empty:
        notes.append(f"{n_empty} column(s) are completely empty in the whole file - they are left out.")
    return {"n_rows": n, "columns": cols, "notes": notes}


def _dtype_label(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    return "text"


def _cell(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, float):
        return None if np.isnan(v) else v
    if isinstance(v, (pd.Timestamp,)):
        return None if pd.isna(v) else v.isoformat(sep=" ")
    if isinstance(v, np.generic):
        return _cell(v.item())
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return str(v) if not isinstance(v, (int, bool)) else v


def read_bytes_csv(data: bytes, **kw) -> pd.DataFrame:  # used by tests
    return pd.read_csv(io.BytesIO(data), **kw)
