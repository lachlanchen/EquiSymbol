"""Opt-in documents tab on the existing local desk."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import threading
from aiohttp import web

from . import files
from .desk import BadInput, Cancelled
from .server import app_for, INPUT, HERE, HEAD, unique

EXTRAS = {"/files.css": "text/css", "/files.js": "text/javascript"}
# Default status. Change an eligibility flag only with a pinned held result.
POLICY = dict(find="experimental", calculate="experimental", arm="both")


def extend(desk, port):
    app = app_for(desk, port)
    busy = False
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="paper")
    active = None

    async def cleanup(_):
        if active:
            active.set()
        pool.shutdown(wait=True, cancel_futures=True)

    app.on_shutdown.append(cleanup)

    def problem(error, status=400):
        return web.json_response(dict(error=error), status=status, headers=HEAD)

    @web.middleware
    async def paper(req, handler):
        # The original request boundary checks host, origin, size and encoding first.
        nonlocal busy
        if req.method == "POST":
            if busy:
                return problem("busy", 409)
            busy = True
            try:
                return await handler(req)
            finally:
                busy = False
        answer = await handler(req)
        if req.path == "/" and answer.status == 200:
            page = answer.text
            if page.count("</head>") != 1 or page.count("</body>") != 1:
                return problem("layout", 500)
            page = page.replace(
                "</head>", '<link rel="stylesheet" href="/files.css" /></head>'
            )
            page = page.replace("</body>", '<script src="/files.js"></script></body>')
            return web.Response(
                text=page, content_type="text/html", charset="utf-8", headers=HEAD
            )
        if req.path == "/about" and answer.status == 200:
            return web.json_response(
                {**json.loads(answer.text), "files": POLICY}, headers=HEAD
            )
        return answer

    async def asset(req):
        return web.Response(
            body=(HERE / req.path.lstrip("/")).read_bytes(),
            content_type=EXTRAS[req.path],
            charset="utf-8",
            headers=HEAD,
        )

    async def handle(req):
        nonlocal active
        try:
            data = json.loads(
                await asyncio.wait_for(req.read(), timeout=25), object_pairs_hook=unique
            )
        except (TimeoutError, asyncio.TimeoutError):
            return problem("size", 408)
        except INPUT:
            return problem("input")
        send = web.StreamResponse(
            headers={**HEAD, "Content-Type": "application/x-ndjson; charset=utf-8"}
        )
        await send.prepare(req)

        async def line(obj):
            body = (
                json.dumps(
                    obj, allow_nan=False, ensure_ascii=False, separators=(",", ":")
                )
                + "\n"
            )
            await send.write(body.encode("utf8"))

        token = active = threading.Event()
        loop = asyncio.get_running_loop()
        messages = asyncio.Queue()

        def execute():
            def pulse(fields):
                loop.call_soon_threadsafe(messages.put_nowait, fields)

            return files.work(desk, data, pulse, token, arithmetic=POLICY["arm"])

        task = loop.run_in_executor(pool, execute)
        try:
            while not task.done():
                if req.transport is None or req.transport.is_closing():
                    token.set()
                    break
                try:
                    state = await asyncio.wait_for(messages.get(), timeout=0.12)
                except (TimeoutError, asyncio.TimeoutError):
                    continue
                await line(dict(progress=state))
            try:
                result = await asyncio.shield(task)
            except BadInput as e:
                await line(dict(error=str(e)))
            except (ValueError, TypeError, KeyError, UnicodeError, OverflowError):
                await line(dict(error="unsupported"))
            except Cancelled:
                pass
            except Exception:
                await line(dict(error="document"))
            else:
                if not token.is_set():
                    await line(dict(result=result))
        except (ConnectionError, asyncio.CancelledError):
            token.set()
            try:
                await asyncio.shield(task)
            except Exception:
                pass
        finally:
            token.set()
            active = None
        return send

    app.middlewares.append(paper)
    for url in EXTRAS:
        app.router.add_get(url, asset)
    app.router.add_post("/files", handle)
    return app
