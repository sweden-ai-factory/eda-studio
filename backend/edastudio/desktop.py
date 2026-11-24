"""Entry point: runs the analysis engine locally and shows the app in the default web browser.

    python -m edastudio            # app: engine + browser tab + tray icon
    python -m edastudio --serve    # engine only, no access key (development), default port 8765

Starting the app again while it runs opens another tab of the running instance. The engine stops when the user
chooses Quit in the tray menu, or a couple of minutes after the last EDA Studio tab was closed.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import secrets
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import APP_NAME, __version__
from .core.appdata import app_dir

log = logging.getLogger("edastudio")

PREFERRED_PORT = 47821  # fixed, so the browser keeps the app's settings (theme, defaults) between runs
IDLE_GRACE = 120  # seconds after the last tab closed before the engine stops


def setup_logging() -> Path:
    path = app_dir() / "eda_studio.log"
    handler = RotatingFileHandler(path, maxBytes=2_000_000, backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    if sys.stderr is not None:
        root.addHandler(logging.StreamHandler())
    # the windowed build has no console: libraries that print (progress bars of model downloads / loading) need a sink
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    return path


def free_port(preferred: int | None = None) -> int:
    if preferred:
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", preferred))
                return preferred
            except OSError:
                pass
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _icon_path() -> Path | None:
    """The app icon of the theme the user interface was built with (frontend/dist/icon.ico)."""
    from .server import static_dir

    sd = static_dir()
    return sd / "icon.ico" if sd is not None and (sd / "icon.ico").exists() else None


# --------------------------------------------------------------------------- single instance
def _instance_file() -> Path:
    return app_dir() / "running.json"


def _running_instance() -> dict | None:
    """The instance started earlier, if it still answers."""
    try:
        info = json.loads(_instance_file().read_text(encoding="utf-8"))
        with urllib.request.urlopen(f"http://127.0.0.1:{int(info['port'])}/api/health", timeout=1.5) as r:
            if json.load(r).get("app") == APP_NAME:
                return info
    except Exception:  # noqa: BLE001
        pass
    return None


def _app_url(port: int, key: str) -> str:
    return f"http://127.0.0.1:{port}/?key={key}"


# --------------------------------------------------------------------------- start-up page
# The engine listens at once and shows this page (refreshing itself) while the analysis modules load.
STARTING = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="1">
<title>Starting EDA Studio</title><style>
:root{color-scheme:light dark;--bg:#fff;--text:#222;--muted:#5a5a5a;--line:#e3e3e3;--acc:#009ca6}
@media (prefers-color-scheme:dark){:root{--bg:#131719;--text:#eceFEF;--muted:#a9b2b5;--line:#2f383c;--acc:#4fc3ca}}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);font:16px/1.55 Lato,'Segoe UI',system-ui,sans-serif}
.c{height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:14px}
h1{margin:0;font-size:28px;font-weight:700}p{margin:0;color:var(--muted);font-size:14px}
.bar{width:220px;height:3px;background:var(--line);overflow:hidden;border-radius:2px}
.bar i{display:block;height:100%;width:40%;background:var(--acc);animation:m 1.3s ease-in-out infinite}
@keyframes m{0%{transform:translateX(-100%)}100%{transform:translateX(250%)}}
</style></head><body><div class="c"><h1>EDA Studio</h1><div class="bar"><i></i></div><p>Starting the analysis engine…</p></div></body></html>""".encode("utf-8")


class Starting:
    """ASGI app that answers with the start-up page until the real app is built, then hands every request to it."""

    def __init__(self) -> None:
        self.app = None
        self.failed: str | None = None

    async def __call__(self, scope, receive, send):
        if self.app is not None:
            return await self.app(scope, receive, send)
        if scope["type"] == "lifespan":  # the real app has no start-up hooks
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif msg["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] != "http":
            return
        body = STARTING if not self.failed else self.failed.encode("utf-8")
        status = 503 if scope.get("path", "").startswith("/api/") else 200
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"text/html; charset=utf-8"), (b"cache-control", b"no-store")]})
        await send({"type": "http.response.body", "body": body})


# --------------------------------------------------------------------------- tray
def _tray(port: int, key: str, quit_event: threading.Event):
    import pystray
    from PIL import Image

    ico = _icon_path()
    image = Image.open(ico) if ico else Image.new("RGB", (64, 64), (0, 156, 166))
    menu = pystray.Menu(
        pystray.MenuItem(f"Open {APP_NAME}", lambda: webbrowser.open(_app_url(port, key)), default=True),
        pystray.MenuItem("Show the log folder", lambda: os.startfile(app_dir())),  # noqa: S606
        pystray.Menu.SEPARATOR,
        pystray.MenuItem(f"Quit {APP_NAME}", lambda icon: (quit_event.set(), icon.stop())),
    )
    return pystray.Icon("edastudio", image, f"{APP_NAME} {__version__} - running", menu)


def _jobs_running() -> bool:
    try:
        from .core.jobs import any_running

        return any_running()
    except Exception:  # noqa: BLE001
        return False


def _watch_tabs(quit_event: threading.Event, icon) -> None:
    """Stop after the last EDA Studio tab was closed (not while a model is training)."""
    from .native import PRESENCE

    while not quit_event.wait(10):
        if not PRESENCE.ever_seen or PRESENCE.open_tabs():
            continue
        if time.monotonic() - PRESENCE.last_close < IDLE_GRACE or _jobs_running():
            continue
        log.info("No EDA Studio tab open any more - stopping")
        quit_event.set()
        if icon is not None:
            icon.stop()


def run_app(port: int | None = None) -> None:
    t0 = time.perf_counter()
    other = _running_instance()
    if other:
        log.info("Already running on port %s - opening another tab", other["port"])
        webbrowser.open(_app_url(int(other["port"]), other["key"]))
        return
    port = free_port(port or PREFERRED_PORT)
    key = secrets.token_urlsafe(24)

    import uvicorn

    shell = Starting()
    config = uvicorn.Config(shell, host="127.0.0.1", port=port, log_level="warning", access_log=False, log_config=None, lifespan="on")
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True, name="eda-server").start()
    for _ in range(1500):
        if server.started:
            break
        time.sleep(0.02)
    webbrowser.open(_app_url(port, key))  # shows the start-up page until the engine is ready
    try:
        from .server import create_app

        shell.app = create_app(key=key, port=port, native=True)
    except Exception as exc:  # noqa: BLE001
        log.exception("The analysis engine failed to load")
        shell.failed = f"<p style='font-family:sans-serif'>EDA Studio could not start: {exc.__class__.__name__}. See the log in {app_dir()}.</p>"
        raise
    log.info("Engine ready on http://127.0.0.1:%s after %.1fs", port, time.perf_counter() - t0)
    inst = _instance_file()
    inst.write_text(json.dumps({"port": port, "key": key, "pid": os.getpid()}), encoding="utf-8")

    quit_event = threading.Event()
    icon = None
    try:
        icon = _tray(port, key, quit_event)
    except Exception:  # noqa: BLE001
        log.exception("No tray icon - the app stops when its last tab is closed")
    threading.Thread(target=_watch_tabs, args=(quit_event, icon), daemon=True, name="eda-tabs").start()
    try:
        if icon is not None:
            icon.run()  # blocks until Quit (or the tab watcher stops it)
        else:
            quit_event.wait()
    finally:
        server.should_exit = True
        try:
            if json.loads(inst.read_text(encoding="utf-8")).get("pid") == os.getpid():
                inst.unlink()
        except (OSError, ValueError):
            pass
        log.info("%s stopped", APP_NAME)


def _message(text: str) -> None:
    if sys.platform == "win32":
        ctypes.windll.user32.MessageBoxW(0, text, APP_NAME, 0x10 | 0x10000)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="edastudio", description=f"{APP_NAME} {__version__}")
    ap.add_argument("--serve", action="store_true", help="run the engine only, without access key (development)")
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args(argv)
    logfile = setup_logging()
    log.info("%s %s starting (log: %s)", APP_NAME, __version__, logfile)
    if args.serve:
        import uvicorn

        from .server import create_app

        uvicorn.run(create_app(), host="127.0.0.1", port=args.port or 8765, log_level="info", log_config=None)
        return
    try:
        run_app(args.port)
    except Exception as exc:  # noqa: BLE001
        log.exception("EDA Studio failed to start")
        _message(f"{APP_NAME} could not start.\n\n{exc.__class__.__name__}: {str(exc)[:300]}\n\nLog: {logfile}")


if __name__ == "__main__":
    main()
