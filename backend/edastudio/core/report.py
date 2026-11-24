"""Report-section registry for the LLM analysis export.

Any module can contribute a section to the export:

    from ..core.report import report_section

    @report_section("my_method", "My method", order=75)
    def my_section(ctx: ReportContext) -> str | None:
        return "markdown text"      # or None to skip the section

Sections are called in `order`; each one is isolated - an exception becomes a short
note in the document instead of breaking the export.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .session import Session


@dataclass
class ReportContext:
    session: Session
    detail: str = "detailed"  # 'standard' | 'detailed'
    sections: set[str] | None = None  # None = all
    facts: dict[str, Any] = field(default_factory=dict)  # machine-readable appendix
    notes: list[str] = field(default_factory=list)  # caveats collected along the way

    @property
    def detailed(self) -> bool:
        return self.detail == "detailed"

    def cap(self, standard: int, detailed: int) -> int:
        return detailed if self.detailed else standard


@dataclass
class ReportSection:
    id: str
    title: str
    order: int
    fn: Callable[[ReportContext], str | None]


SECTIONS: list[ReportSection] = []


def report_section(sid: str, title: str, order: int = 100):
    def deco(fn):
        SECTIONS[:] = [s for s in SECTIONS if s.id != sid] + [ReportSection(sid, title, order, fn)]
        SECTIONS.sort(key=lambda s: s.order)
        return fn

    return deco


# ----------------------------------------------------------------------------- formatting helpers
def num(v: Any, digits: int = 3) -> str:
    """Compact number formatting for prose and tables."""
    if v is None:
        return "–"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(x):
        return "–"
    if x == 0:
        return "0"
    a = abs(x)
    if a >= 1e6 or a < 1e-3:
        return f"{x:.{digits - 1}e}"
    if x.is_integer():
        return str(int(x))
    decimals = max(0, digits - 1 - int(math.floor(math.log10(a))))  # `digits` significant digits
    return f"{x:.{decimals}f}"


def pct(v: float | None, digits: int = 1) -> str:
    return "–" if v is None or not np.isfinite(v) else f"{100 * v:.{digits}f}%"


def pval(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return "–"
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def table(header: list[str], rows: list[list[Any]], align_right_from: int = 1) -> str:
    """GitHub-flavoured Markdown table."""
    if not rows:
        return "_(none)_"
    esc = lambda s: str(s).replace("|", "\\|").replace("\n", " ")
    out = ["| " + " | ".join(esc(h) for h in header) + " |"]
    out.append("|" + "|".join(" ---: " if i >= align_right_from else " --- " for i in range(len(header))) + "|")
    for r in rows:
        out.append("| " + " | ".join(esc(c) for c in r) + " |")
    return "\n".join(out)


def bullets(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items) if items else "_(none)_"
