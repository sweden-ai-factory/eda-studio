"""Native services for the browser UI: Windows open/save dialogs, writing exported files, Explorer.

The UI runs in the user's web browser, which cannot show native dialogs or write to a chosen path. The local
server does it instead. These routes are mounted only by the launcher (never in --serve development mode), and the
launcher's access check (see server.AccessGuard) keeps other web pages from calling them.
"""

from __future__ import annotations

import base64
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel

from .core.errors import UserError

log = logging.getLogger("edastudio")

FILE_TYPES: dict[str, list[tuple[str, str]]] = {
    "data": [("Data files", "*.csv *.tsv *.txt *.dat *.tab *.xlsx *.xlsm *.xls"), ("All files", "*.*")],
    "project": [("EDA Studio project", "*.edaproj"), ("All files", "*.*")],
    "any": [("Data or project", "*.csv *.tsv *.txt *.dat *.tab *.xlsx *.xlsm *.xls *.edaproj"), ("All files", "*.*")],
    "csv": [("CSV file", "*.csv")],
    "png": [("PNG image", "*.png")],
    "svg": [("SVG image", "*.svg")],
    "html": [("HTML file", "*.html")],
    "md": [("Markdown report", "*.md"), ("Text file", "*.txt")],
    "json": [("JSON file", "*.json")],
}
EXT = {"project": ".edaproj", "csv": ".csv", "png": ".png", "svg": ".svg", "html": ".html", "md": ".md", "json": ".json"}

_dialog_lock = threading.Lock()
# paths the user picked in a save dialog of this session: the only places /write may create files
_save_targets: set[str] = set()


class Presence:
    """Which browser tabs are open, so the launcher can stop after the last one is closed."""

    def __init__(self) -> None:
        self.tabs: dict[str, float] = {}
        self.ever_seen = False
        self.last_close = 0.0
        self.lock = threading.Lock()

    def beat(self, tab: str) -> None:
        with self.lock:
            self.tabs[tab] = time.monotonic()
            self.ever_seen = True

    def close(self, tab: str) -> None:
        with self.lock:
            self.tabs.pop(tab, None)
            self.last_close = time.monotonic()

    def open_tabs(self, stale_after: float = 600) -> int:
        """Tabs that reported recently. A tab that went silent without closing (sleep, crash) counts for 10 minutes."""
        now = time.monotonic()
        with self.lock:
            return sum(1 for t in self.tabs.values() if now - t < stale_after)


PRESENCE = Presence()


def _focus_window(hwnd: int) -> None:
    """Bring the dialog's owner to the front: the browser has the focus when the user clicks "Open"."""
    if sys.platform != "win32" or not hwnd:
        return
    import ctypes

    user32 = ctypes.windll.user32
    fg = user32.GetForegroundWindow()
    fg_thread = user32.GetWindowThreadProcessId(fg, None)
    me = ctypes.windll.kernel32.GetCurrentThreadId()
    user32.AttachThreadInput(me, fg_thread, True)
    try:
        user32.SetForegroundWindow(hwnd)
        user32.BringWindowToTop(hwnd)
    finally:
        user32.AttachThreadInput(me, fg_thread, False)


def _run_dialog(kind: str, **options) -> str | None:
    """Show a tkinter file dialog (the native Windows dialog) on top of everything; one at a time."""
    if not _dialog_lock.acquire(timeout=0.5):
        raise UserError("A file dialog is already open", "Finish or cancel the open dialog first - it may be behind the browser window.")
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        try:
            _focus_window(root.winfo_id())
        except Exception:  # noqa: BLE001
            log.debug("Could not bring the dialog to the front", exc_info=True)
        try:
            fn = filedialog.askopenfilename if kind == "open" else filedialog.asksaveasfilename
            res = fn(parent=root, **options)
        finally:
            root.destroy()
        return str(Path(res)) if res else None
    finally:
        _dialog_lock.release()


class OpenBody(BaseModel):
    kind: str = "data"


class SaveBody(BaseModel):
    default_name: str
    kind: str = "csv"


class WriteBody(BaseModel):
    path: str
    payload: str
    encoding: str = "text"


class PathBody(BaseModel):
    path: str


class TabBody(BaseModel):
    tab: str


def router() -> APIRouter:
    r = APIRouter()

    @r.get("/info")
    def info():
        return {"native": True}

    @r.post("/open")
    def open_dialog(body: OpenBody):
        return {"path": _run_dialog("open", title="Open", filetypes=FILE_TYPES.get(body.kind, FILE_TYPES["any"]))}

    @r.post("/save")
    def save_dialog(body: SaveBody):
        ext = EXT.get(body.kind, "")
        path = _run_dialog("save", title="Save as", initialfile=body.default_name, defaultextension=ext,
                           filetypes=FILE_TYPES.get(body.kind, [("All files", "*.*")]))
        if not path:
            return {"path": None}
        if ext and not path.lower().endswith((ext, ".txt") if body.kind == "md" else ext):
            path += ext
        _save_targets.add(str(Path(path).resolve()))
        return {"path": path}

    @r.post("/write")
    def write_file(body: WriteBody):
        p = Path(body.path).resolve()
        if str(p) not in _save_targets:
            raise UserError("This file was not chosen in a save dialog", "Use Save or Export again and pick the location.", status=403)
        if body.encoding == "base64":
            p.write_bytes(base64.b64decode(body.payload))
        else:
            p.write_text(body.payload, encoding="utf-8-sig" if p.suffix.lower() == ".csv" else "utf-8")
        return {"path": str(p)}

    @r.post("/reveal")
    def reveal(body: PathBody):
        p = Path(body.path)
        if sys.platform == "win32" and p.exists():
            subprocess.Popen(["explorer", "/select,", str(p)])
        return {"ok": True}

    @r.post("/heartbeat")
    def heartbeat(body: TabBody):
        PRESENCE.beat(body.tab)
        return {"ok": True}

    @r.post("/closing")
    def closing(body: TabBody):
        PRESENCE.close(body.tab)
        return {"ok": True}

    return r
