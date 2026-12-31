"""Assemble a new question from visible ink. There is no implicit dialogue state."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import subprocess
import os
import asyncio
import socket
import sys

from aiohttp import web

from . import reader, server, surrounding, visual, workbook
from .desk import BadInput, check
from .. import linked_question as link


def assemble(row):
    """Handle one composition without loading or calling the answering model."""
    if set(row) != {"mode", "before", "after", "strip"} or row["mode"] != "insert":
        raise BadInput("question")
    before, after = row["before"], row["after"]
    if (
        not isinstance(before, str)
        or not isinstance(after, str)
        or len(before) + len(after) >= 256
    ):
        raise BadInput("question")
    try:
        before.encode("utf-8")
        after.encode("utf-8")
        raw = workbook.field(row["strip"])
        if not isinstance(raw, bytes):
            raise ValueError
        middle = link.marks(raw)
        joined = link.insert(before, middle, after)
        cells = link.marks(joined.packet)
    except (ValueError, OSError, TypeError, IndexError, KeyError, OverflowError):
        raise BadInput("question") from None
    if cells.cells[joined.start : joined.stop] != middle.cells:
        raise ArithmeticError("Insert changed a mark")
    record = workbook.Record()
    strip = record.add("question", cells)
    if strip["packet"] != workbook.digest(joined.packet):
        raise ArithmeticError("Unexpected question encoding")
    centre = record.add("centre", middle)
    return dict(
        centre=centre,
        from_packet=workbook.digest(raw),
        start=joined.start,
        stop=joined.stop,
        strip=strip,
        blobs=record.blobs,
    )


class Desk(surrounding.Desk):
    def answer(self, row, pulse=None, cancel=None):
        if isinstance(row, dict) and row.get("mode") == "insert":
            with self.lock:
                check(cancel)
                result = assemble(row)
                check(cancel)
                return result
        return super().answer(row, pulse, cancel)


def splice(value, where, replacement):
    if value.count(where) != 1:
        raise RuntimeError("Visual reader layout changed")
    return value.replace(where, replacement)


def assets():
    """Add the composer to the pinned reader at its three lifecycle hooks."""
    root = visual.HERE
    script = (root / "lens.js").read_text()
    script = splice(
        script, "  boot();", (root / "composer.js").read_text() + "\n  boot();"
    )
    script = splice(
        script,
        "  function clearAll() {",
        "  function clearAll() {\n    composer.clear();",
    )
    script = splice(
        script,
        "    displayMode(ready, running);",
        "    displayMode(ready, running);\n    composer.sync(ready, running);",
    )
    # Insert beside the main dialog. Both live in one shadow root.
    dialog = (root / "composer.html").read_text()
    if "<script" in dialog or "template>" in dialog or dialog.count("<dialog ") != 1:
        raise RuntimeError("Unexpected question editor")
    css = (root / "lens.css").read_text() + "\n" + (root / "composer.css").read_text()
    return script, dialog, css


def application(desk, port):
    app = visual.application(desk, port)
    script, dialog, css = assets()

    @web.middleware
    async def editor(req, handler):
        response = await handler(req)
        if response.status != 200 or req.path not in ("/", "/lens.js", "/lens.css"):
            return response
        if req.path == "/":
            body = splice(response.text, "</template>", dialog + "</template>")
        else:
            body = script if req.path == "/lens.js" else css
        return web.Response(
            text=body,
            headers=server.HEAD,
            content_type=response.content_type,
            charset="utf-8",
        )

    # The existing loopback host, origin and content-type checks remain outermost.
    app.middlewares.insert(1, editor)
    return app


async def serve(args):
    with socket.socket() as s:
        s.settimeout(0.2)
        if not s.connect_ex((visual.HOST, args.port)):
            raise RuntimeError(
                "Another reader is open. Close it before starting this one."
            )
    other = None
    if args.writer:
        if visual.available() < 24 << 20:
            raise RuntimeError(
                "Insufficient memory for the optional writer. Use ilm-link without --writer."
            )
        other = visual.open_desk("8b").other
    desk = Desk(other)
    app = web.AppRunner(
        application(desk, args.port),
        access_log=None,
        auto_decompress=False,
        shutdown_timeout=15,
    )
    await app.setup()
    try:
        await web.TCPSite(app, visual.HOST, args.port).start()
        print(
            "EquiSymbol · Visual reader with reusable glyphs. Press Ctrl+C to close.",
            flush=True,
        )
        visual.boot.show(args.port, not args.no_browser)
        await asyncio.Event().wait()
    finally:
        await app.cleanup()


def main():
    if sys.argv[1:2] == ["ask"]:
        from .linked_run import run

        return run(sys.argv[2:])
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Read a page, save the marks or insert them into a new question.",
        epilog="Use ilm-link ask --help for file and terminal access to the bilingual reader.",
    )
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--writer",
        action="store_true",
        help="Add chat and PDF tools using the local Qwen3-VL-8B companion on GPU 0. The visual reader still answers on the CPU.",
    )
    parser.add_argument("--port", type=int, default=visual.PORT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check the editor and restore the added readers, then exit.",
    )
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a local port between 1024 and 65535.")
    if not args.writer or args.check:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch

    torch.set_num_threads(1)
    try:
        if args.check:
            desk = Desk()
            assets()
            for key in (reader.styles.KEY, reader.KEY, surrounding.KEY):
                desk.load(key)
                print(key, desk.about()["lens"]["readers"][key]["pin"], flush=True)
            if args.writer:
                visual.boot.inspect("8b")
        else:
            from ..view_cli import gpu

            with gpu() if args.writer else nullcontext():
                asyncio.run(serve(args))
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as err:
        print(err, file=sys.stderr)
        return 1
    return 0
