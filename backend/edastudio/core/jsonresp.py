"""Fast JSON responses that understand numpy / pandas values (NaN -> null)."""

from __future__ import annotations

import datetime as _dt
import math
from typing import Any

import numpy as np
import orjson
import pandas as pd
from fastapi.responses import Response

_OPTS = orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_NON_STR_KEYS


def _default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        if o.dtype.kind in "fiub":
            return o.astype(float if o.dtype.kind == "f" else o.dtype).tolist()
        if o.dtype.kind == "M":
            return [None if pd.isna(v) else pd.Timestamp(v).isoformat() for v in o]
        return [to_jsonable(v) for v in o.tolist()]
    if isinstance(o, (pd.Timestamp, _dt.datetime, _dt.date)):
        return None if pd.isna(o) else o.isoformat()
    if isinstance(o, np.generic):
        return to_jsonable(o.item())
    if isinstance(o, pd.Series):
        return _default(o.to_numpy())
    if isinstance(o, pd.Index):
        return _default(o.to_numpy())
    if o is pd.NA or o is pd.NaT:
        return None
    if isinstance(o, set):
        return list(o)
    if hasattr(o, "model_dump"):
        return o.model_dump()
    return str(o)


def to_jsonable(v: Any) -> Any:
    """Convert a single scalar into something JSON friendly."""
    if v is None:
        return None
    if isinstance(v, float):
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(v, np.generic):
        return to_jsonable(v.item())
    if isinstance(v, (pd.Timestamp, _dt.datetime, _dt.date)):
        return None if pd.isna(v) else v.isoformat()
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def dumps(content: Any) -> bytes:
    return orjson.dumps(content, default=_default, option=_OPTS)


class JSONResponse(Response):
    media_type = "application/json"

    def render(self, content: Any) -> bytes:
        return dumps(content)


def finite_list(arr: Any, digits: int | None = None) -> list:
    """numpy -> list with NaN/inf -> None and optional rounding (smaller payloads)."""
    a = np.asarray(arr, dtype=float)
    if digits is not None:
        a = np.round(a, digits)
    out = a.tolist()
    if not np.all(np.isfinite(a)):
        bad = ~np.isfinite(a)
        if a.ndim == 1:
            for i in np.flatnonzero(bad):
                out[i] = None
        else:
            for idx in zip(*np.nonzero(bad)):
                ref = out
                for k in idx[:-1]:
                    ref = ref[k]
                ref[idx[-1]] = None
    return out
