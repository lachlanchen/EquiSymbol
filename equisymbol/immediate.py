"""Single-reader clipboard for the local workstation. No persistent history."""

from __future__ import annotations
import argparse
import asyncio
import base64
import binascii
import fcntl
import json
import os
from pathlib import Path
import time
from aiohttp import web
from PIL import Image

HOST = "127.0.0.1"
PORT = 8269
PUBLIC = Path(__file__).with_name("clipboard_ui")
CONTENT = {
    "/": ("index.html", "text/html"),
    "/reader.css": ("reader.css", "text/css"),
    "/reader.js": ("reader.js", "text/javascript"),
}
HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
}
LIMIT = 16 << 20


def field(obj):
    if (
        not isinstance(obj, dict)
        or set(obj) != {"kind", "data"}
        or not isinstance(obj["data"], str)
    ):
        raise ValueError("field")
    key, raw = obj["kind"], obj["data"]
    if key == "text":
        if not raw.strip() or len(raw) > 8192:
            raise ValueError("length")
        raw.encode("utf-8")
        return raw
    if key == "ids":
        if len(raw) > 150000:
            raise ValueError("ids")
        values = json.loads(raw)
        if (
            not isinstance(values, list)
            or not 0 < len(values) <= 8192
            or any(
                not isinstance(v, int) or isinstance(v, bool) or v < 0 or v > 2**31 - 1
                for v in values
            )
        ):
            raise ValueError("ids")
        return values
    if key != "pixels" or len(raw) > 4 * ((LIMIT + 2) // 3):
        raise ValueError("payload")
    blob = base64.b64decode(raw, validate=True)
    if not 0 < len(blob) <= LIMIT:
        raise ValueError("size")
    return blob


def encode(blob):
    return base64.b64encode(blob).decode("ascii")


def read(engine, obj):
    from . import reading_switch as sw
    from .ask_page import overlay

    start = time.perf_counter_ns()
    if not isinstance(obj, dict) or set(obj) != {"question", "page"}:
        raise ValueError("request")
    page, query = (field(obj[k]) for k in ("page", "question"))
    state = engine.ask(query, page)
    stop = time.perf_counter_ns()
    out = state.reply
    data = state.record()
    p, q = sw.observe(page), sw.observe(query)
    shots = {}
    for k, part in (("answer", out.answer), ("original", out.original)):
        if part is not None:
            proof, cells = sw.print_run.proof(part.ink)
            blob = sw.png(proof)
            shots[k] = dict(
                png=encode(blob),
                eqg=encode(part.payload),
                cells=cells,
                sha=sw.tag(blob),
            )
    original = p.picture()
    if out.region:
        if (
            p.marks is not None
            or not out.original
            or len(out.original.ink) != len(out.region)
        ):
            raise ArithmeticError("Inconsistent crop count")
        for glyph, box in zip(out.original.ink.cells, out.region, strict=True):
            piece = p.source.crop(box).convert("RGBA")
            if (
                piece.size != (glyph.width, glyph.height)
                or piece.tobytes() != glyph.rgba
            ):
                raise ArithmeticError("Source cut mismatch")
        original = overlay(original, out.region)
    for side, view, sheet in (("page", p, original), ("question", q, q.picture())):
        shot = sheet.copy()
        shot.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        shots[side] = dict(png=encode(sw.png(shot)), size=list(sheet.size))
        if view.marks is not None:
            shots[side]["eqg"] = encode(view.marks.payload)
    return dict(reading=data, images=shots, inference_ms=(stop - start) * 1e-6)


def server(engine, *, cpu, port=PORT, handle=read):
    address = f"{HOST}:{port}"

    @web.middleware
    async def local(req, handler):
        if req.headers.getall("Host", []) != [address]:
            return web.Response(status=400, headers=HEADERS)
        if req.method == "POST" and (
            req.headers.getall("Origin", []) != ["http://" + address]
            or req.content_type != "application/json"
            or "Content-Encoding" in req.headers
        ):
            return web.Response(status=403, headers=HEADERS)
        return await handler(req)

    app = web.Application(middlewares=[local], client_max_size=44 << 20)

    async def front(req):
        name, mime = CONTENT[req.path]
        return web.Response(
            body=(PUBLIC / name).read_bytes(),
            headers=HEADERS,
            content_type=mime,
            charset="utf-8",
        )

    async def about(req):
        return web.json_response(
            {"about": {"cpu": cpu, "clipboard": 1, "size": LIMIT}}, headers=HEADERS
        )

    async def answer(req):
        try:
            item = await req.json()
            reply = handle(engine, item)
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            OverflowError,
            OSError,
            RecursionError,
            UnicodeError,
            binascii.Error,
            Image.DecompressionBombError,
        ):
            return web.json_response(dict(error="input"), status=400, headers=HEADERS)
        except web.HTTPRequestEntityTooLarge:
            return web.json_response(dict(error="size"), status=413, headers=HEADERS)
        except Exception as e:
            # Keep private words, file contents and model internals off the wire and the terminal.
            print("Reading failed", type(e).__name__, flush=True)
            return web.json_response(dict(error="failure"), status=500, headers=HEADERS)
        return web.json_response(
            reply,
            headers=HEADERS,
            dumps=lambda x: json.dumps(
                x, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ),
        )

    for path in CONTENT:
        app.router.add_get(path, front)
    app.router.add_get("/room", about)
    app.router.add_post("/reading", answer)
    return app


async def serve(cpu):
    from . import reading_switch as sw

    lock = None
    try:
        if not cpu:
            path = sw.ROOT.parent / "ImagizedLanguageModel/artifacts/ilm_gpu0.lock"
            if path.is_file():
                lock = path.open("rb")
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise SystemExit(
                        "The GPU is busy. Use --quick --cpu for the local reader."
                    )
        import torch

        torch.set_num_threads(1)
        if not cpu:
            torch.cuda.set_per_process_memory_fraction(0.82, 0)
        # The optical reader resolves legacy weight names at load time only.
        # Restore the caller's directory before opening the HTTP listener.
        original = os.open(".", os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.chdir(sw.ROOT)
            model = sw.Reader.load(native_only=cpu, device="cpu" if cpu else "cuda:0")
        finally:
            try:
                os.fchdir(original)
            finally:
                os.close(original)
        runner = web.AppRunner(
            server(model, cpu=cpu), access_log=None, auto_decompress=False
        )
        await runner.setup()
        try:
            await web.TCPSite(runner, HOST, PORT).start()
            print(
                f"Open http://{HOST}:{PORT}/ on this computer. Ctrl+C to close.",
                flush=True,
            )
            await asyncio.Event().wait()
        finally:
            await runner.cleanup()
    finally:
        if lock:
            lock.close()


def main():
    p = argparse.ArgumentParser(description="Ask a short question about a local page.")
    p.add_argument("--cpu", action="store_true")
    cpu = p.parse_args().cpu
    os.umask(0o077)
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        CUDA_VISIBLE_DEVICES="-1" if cpu else "0",
    )
    try:
        asyncio.run(serve(cpu))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
