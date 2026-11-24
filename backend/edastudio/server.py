"""FastAPI application: mounts all discovered modules and serves the UI."""

from __future__ import annotations

import hmac
import logging
import sys
import traceback
from http.cookies import SimpleCookie
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import APP_NAME, __version__
from .core.errors import UserError
from .core.jsonresp import JSONResponse
from .core.registry import discover
from .core.session import REQUEST_DATASET

log = logging.getLogger("edastudio")


def resource_dir() -> Path:
    """Folder with bundled resources (works from source and in a PyInstaller build)."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[2]


def static_dir() -> Path | None:
    for cand in (resource_dir() / "frontend" / "dist", resource_dir() / "web"):
        if (cand / "index.html").exists():
            return cand
    return None


class DatasetHeader:
    """Pure ASGI middleware: the X-EDA-Dataset header selects the dataset a request works on."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        did = next((v.decode("latin-1") for k, v in scope.get("headers", []) if k == b"x-eda-dataset"), None)
        token = REQUEST_DATASET.set(did or None)
        try:
            await self.app(scope, receive, send)
        finally:
            REQUEST_DATASET.reset(token)


COOKIE = "eda_key"

LOCKED_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>EDA Studio</title>
<style>body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;font:16px/1.55 Lato,'Segoe UI',system-ui,sans-serif;
color:#222;background:#fff}div{max-width:460px;padding:24px}h1{font-size:24px;margin:0 0 8px}p{margin:0;color:#5a5a5a}</style></head>
<body><div><h1>Open EDA Studio from its shortcut</h1><p>EDA Studio is running on this computer, but this browser tab was not opened by it.
Use the EDA Studio shortcut or the EDA Studio icon in the taskbar's notification area to open it.</p></div></body></html>"""


class AccessGuard:
    """Only the browser tab opened by the launcher may use the app.

    The launcher opens ``/?key=<random key>``; that request sets a SameSite=Strict, HttpOnly cookie and redirects.
    Every other request needs the cookie, so other web pages (cross-site requests carry no SameSite=Strict cookie)
    cannot read data or trigger the native dialogs, and a Host check blocks DNS-rebinding tricks.
    """

    def __init__(self, app, key: str, port: int):
        self.app = app
        self.key = key
        self.hosts = {f"127.0.0.1:{port}".encode(), f"localhost:{port}".encode()}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        if headers.get(b"host") not in self.hosts:
            return await HTMLResponse("Bad host", status_code=400)(scope, receive, send)
        path = scope.get("path", "")
        if path == "/api/health":
            return await self.app(scope, receive, send)
        query = scope.get("query_string", b"").decode("latin-1")
        given = next((kv.split("=", 1)[1] for kv in query.split("&") if kv.startswith("key=")), None)
        if given is not None and path == "/":
            if not hmac.compare_digest(given, self.key):
                return await HTMLResponse(LOCKED_PAGE, status_code=403)(scope, receive, send)
            resp = RedirectResponse("/", status_code=303)
            resp.set_cookie(COOKIE, self.key, httponly=True, samesite="strict", path="/")
            return await resp(scope, receive, send)
        jar = SimpleCookie()
        try:
            jar.load(headers.get(b"cookie", b"").decode("latin-1"))
        except Exception:  # noqa: BLE001
            pass
        cookie = jar.get(COOKIE)
        if cookie is not None and hmac.compare_digest(cookie.value, self.key):
            return await self.app(scope, receive, send)
        if path.startswith("/api/"):
            return await JSONResponse({"error": "Not allowed", "hint": "Open EDA Studio from its shortcut."}, status_code=403)(scope, receive, send)
        if path.startswith("/assets/"):
            return await self.app(scope, receive, send)  # fonts and scripts are public anyway
        return await HTMLResponse(LOCKED_PAGE, status_code=403)(scope, receive, send)


def create_app(*, key: str | None = None, port: int | None = None, native: bool = False) -> FastAPI:
    """The app. The launcher passes ``key``/``port`` (access guard) and ``native`` (Windows dialogs for the browser UI)."""
    app = FastAPI(title=APP_NAME, version=__version__, default_response_class=JSONResponse)
    app.add_middleware(DatasetHeader)
    if key:
        app.add_middleware(AccessGuard, key=key, port=port)

    @app.exception_handler(UserError)
    async def _user_error(_: Request, exc: UserError):
        return JSONResponse({"error": exc.message, "hint": exc.hint}, status_code=exc.status)

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception):
        log.error("Unhandled error: %s\n%s", exc, traceback.format_exc())
        return JSONResponse(
            {"error": f"Unexpected error: {exc.__class__.__name__}: {exc}", "hint": "This looks like a bug - the details were written to the log."},
            status_code=500,
        )

    modules = discover()
    for spec in modules:
        app.include_router(spec.router, prefix=f"/api/{spec.id}", tags=[spec.id])

    if native:
        from .native import router as native_router

        app.include_router(native_router(), prefix="/api/native", tags=["native"])

    @app.get("/api/health")
    def health():
        return {"ok": True, "app": APP_NAME, "version": __version__}

    @app.get("/api/modules")
    def list_modules():
        return [{"id": m.id, "title": m.title, "order": m.order, "description": m.description} for m in modules]

    sd = static_dir()
    if sd is not None:
        app.mount("/assets", StaticFiles(directory=sd / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str):
            f = (sd / full_path).resolve()
            if full_path and f.is_file() and sd.resolve() in f.parents:
                return FileResponse(f)
            return FileResponse(sd / "index.html", headers={"Cache-Control": "no-cache"})

    return app
