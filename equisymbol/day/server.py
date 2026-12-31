"""Loopback-only streaming transport. No database, cookies or request logs."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import traceback
import sys
from aiohttp import web
from PIL import Image

from ..immediate import HEADERS, HOST
from .desk import BadInput, Cancelled, pdf_page

HERE = Path(__file__).with_name("static")
FILES = {
    "/": ("index.html", "text/html"),
    "/day.css": ("day.css", "text/css"),
    "/day.js": ("day.js", "text/javascript"),
}
LIMIT = 48 << 20
HEAD = {**HEADERS, "Permissions-Policy": "microphone=(), geolocation=(), camera=()"}
INPUT = (
    ValueError,
    KeyError,
    IndexError,
    TypeError,
    OSError,
    UnicodeError,
    RecursionError,
    OverflowError,
    Image.DecompressionBombError,
)


def unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise BadInput("input")
        result[k] = v
    return result


def reason(exc):
    if isinstance(exc, BadInput):
        return str(exc)
    if isinstance(exc, INPUT):
        return "input"
    # Never put prompt text or local file names on the wire or stderr.
    place = traceback.extract_tb(exc.__traceback__)[-1:]
    print(
        "Local reader:",
        type(exc).__name__,
        [(s.name, s.lineno) for s in place],
        file=sys.stderr,
    )
    return "model"


def app_for(desk, port):
    host = f"{HOST}:{port}"

    def problem(error, code=400):
        return web.json_response(dict(error=error), status=code, headers=HEAD)

    @web.middleware
    async def local(req, handler):
        if req.headers.getall("Host", []) != [host]:
            return problem("host")
        if req.method == "POST" and (
            req.headers.getall("Origin", []) != ["http://" + host]
            or req.content_type != "application/json"
            or "Content-Encoding" in req.headers
        ):
            return problem("origin", 403)
        try:
            return await handler(req)
        except web.HTTPRequestEntityTooLarge:
            return problem("size", 413)

    app = web.Application(middlewares=[local], client_max_size=LIMIT)
    from .capture import Inspect

    inspect = Inspect()
    active = None
    busy = False
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="desk")

    async def cleanup(_app):
        if active:
            active.set()
        pool.shutdown(wait=True, cancel_futures=True)

    app.on_shutdown.append(cleanup)

    async def main(req):
        name, mime = FILES[req.path]
        return web.Response(
            body=(HERE / name).read_bytes(),
            content_type=mime,
            charset="utf-8",
            headers=HEAD,
        )

    async def about(req):
        return web.json_response(desk.about(), headers=HEAD)

    async def work(req):
        nonlocal busy, active
        if busy:
            return problem("busy", 409)
        busy = True
        token = active = threading.Event()
        loop = asyncio.get_running_loop()
        try:
            try:
                data = json.loads(
                    await asyncio.wait_for(req.read(), timeout=20),
                    object_pairs_hook=unique,
                )
            except (TimeoutError, asyncio.TimeoutError):
                return problem("size", 408)
            except INPUT as exc:
                return problem(reason(exc))
            if req.path == "/ink":
                try:
                    reply = await loop.run_in_executor(pool, inspect, data)
                    return web.json_response(reply, headers=HEAD)
                except INPUT as exc:
                    return problem("size" if str(exc) == "size" else "eye")
                except Exception as exc:
                    return problem(reason(exc), 500)
            if req.path == "/page":
                try:
                    img = await loop.run_in_executor(pool, pdf_page, data)
                    return web.json_response(img, headers=HEAD)
                except Exception:
                    return problem("pdf")
            send = web.StreamResponse(
                headers={**HEAD, "Content-Type": "application/x-ndjson; charset=utf-8"}
            )
            await send.prepare(req)
            progress = asyncio.Queue(maxsize=1)

            def publish(text):
                if token.is_set():
                    return
                if not progress.empty():
                    progress.get_nowait()
                progress.put_nowait(text)

            def pulse(text):
                loop.call_soon_threadsafe(publish, text)

            async def line(obj):
                await send.write(
                    (
                        json.dumps(
                            obj,
                            ensure_ascii=False,
                            allow_nan=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    ).encode()
                )

            task = loop.run_in_executor(pool, desk.answer, data, pulse, token)
            try:
                while not task.done():
                    if req.transport is None or req.transport.is_closing():
                        token.set()
                        break
                    try:
                        text = await asyncio.wait_for(progress.get(), timeout=0.10)
                        await line({"partial": text})
                    except (TimeoutError, asyncio.TimeoutError):
                        continue
                answer = await asyncio.shield(task)
                if not token.is_set():
                    await line({"result": answer})
            except (Cancelled, ConnectionError, asyncio.CancelledError):
                token.set()
                if not task.cancelled():
                    try:
                        await asyncio.shield(task)
                    except Exception:
                        pass
            except Exception as exc:
                await line({"error": reason(exc)})
            finally:
                token.set()
            return send
        finally:
            token.set()
            busy = False
            active = None

    for path in FILES:
        app.router.add_get(path, main)
    app.router.add_get("/about", about)
    app.router.add_post("/ink", work)
    app.router.add_post("/page", work)
    app.router.add_post("/answer", work)
    return app
