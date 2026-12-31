"""One local foreground desk for native visual reading and optional writing."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import nullcontext
import os
from pathlib import Path
import socket
import sys
import subprocess

from aiohttp import web

from ..immediate import PORT
from . import boot, server, workbook

HERE = server.HERE
HOST = server.HOST
ASSETS = {
    "/lens.css": "text/css",
    "/lens.js": "text/javascript",
    "/leaf.js": "text/javascript",
}
ROOT = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="color-scheme" content="light">
<meta name="theme-color" content="#faf9f5">
<title>EquiSymbol · Visual reader</title>
<link rel="icon" href="data:,">
</head>
<body><noscript>Enable JavaScript to read documents on this device.</noscript></body>
</html>"""


def application(desk, port):
    if desk.other is None:
        app = server.app_for(desk, port)
    else:
        from . import papers

        app = papers.extend(desk, port)
    inner = (HERE / "lens.html").read_text()
    if "<script" in inner or "</template>" in inner:
        raise RuntimeError("Invalid visual desk")
    tag = (
        '<template id="visual-desk">' + inner + "</template>"
        '<script defer src="/leaf.js"></script>'
        '<script defer src="/lens.js"></script>'
    )

    @web.middleware
    async def decorate(req, handler):
        response = await handler(req)
        if req.path == "/" and response.status == 200:
            html = ROOT if desk.other is None else response.text
            if html.count("</body>") != 1:
                raise RuntimeError("Update the daily desk frame")
            return web.Response(
                text=html.replace("</body>", tag + "</body>"),
                content_type="text/html",
                charset="utf-8",
                headers=server.HEAD,
            )
        return response

    async def asset(req):
        return web.Response(
            body=(HERE / req.path[1:]).read_bytes(),
            content_type=ASSETS[req.path],
            charset="utf-8",
            headers=server.HEAD,
        )

    async def sample(req):
        from ..immediate import encode
        from ..page_packets import digest

        root = boot.ROOT / "evidence/stream-v1/marked-evidence/example"
        signatures = {
            "page.eqg": "38d4e373701af13a8b532df1ad426dad93de029e0b0f469aa11a88f6d0defdb0",
            "001/question.eqg": "8e97d0d9f1cda949e610326d6c9fe39c464b9eac2412050664513b98edfd87c9",
            "002/question.eqg": "34ee9f45295d40bcac95585f2aec4dc680002b4bdf718a48d1f7a7523ee6b5b0",
            "page.png": "e2b988a2b2a0c708d99725565949b012e5132622f8bdc316abb06096ce0eb66e",
            "001/question.png": "f3f182a47939a430791f6367f4c0c0b1e7563dd611b54bfbf7dc782e81a44cab",
            "002/question.png": "330ff6543b34a460961f9b7baec803342e0cf7169788408e014ce2ed428bf54a",
        }
        records = {}
        for name, stem in (
            ("page", "page"),
            ("first", "001/question"),
            ("next", "002/question"),
        ):
            parts = []
            for ext in (".eqg", ".png"):
                raw = (root / (stem + ext)).read_bytes()
                if digest(raw) != signatures[stem + ext]:
                    raise RuntimeError("Sample changed")
                parts.append(encode(raw))
            records[name] = dict(
                field=dict(kind="pixels", data=parts[0]), preview=parts[1]
            )
        return web.json_response(records, headers=server.HEAD)

    app.router.add_get("/example", sample)
    app.middlewares.append(decorate)
    for key in ASSETS:
        app.router.add_get(key, asset)
    return app


def available():
    return int(
        next(
            line
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        ).split()[1]
    )


def open_desk(writer):
    import torch

    torch.set_num_threads(1)
    other = None
    if writer != "off":
        from .desk import Desk

        used = int(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    "0",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ]
            )
        )
        if used > 900:
            raise RuntimeError("GPU 0 is occupied. Run ilm-glyphs without --writer.")
        print("Loading the optional local writer…", flush=True)
        other = Desk.load(writer)
    return workbook.Desk(other)


async def launch(args):
    with socket.socket() as sock:
        sock.settimeout(0.25)
        if not sock.connect_ex((HOST, args.port)):
            raise RuntimeError(
                "Port occupied. Close the existing desk or choose another port."
            )
    if available() < 24 << 20:
        raise RuntimeError("Less than 24 GiB of memory available.")
    desk = open_desk(args.writer)
    runner = web.AppRunner(
        application(desk, args.port),
        access_log=None,
        auto_decompress=False,
        shutdown_timeout=15,
    )
    await runner.setup()
    try:
        await web.TCPSite(runner, HOST, args.port).start()
        print("EquiSymbol · Visual reader. Press Ctrl+C here to close.", flush=True)
        boot.show(args.port, not args.no_browser)
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


def main():
    if sys.argv[1:2] == ["read"]:
        from .read import run

        return run(sys.argv[2:])
    if sys.argv[1:2] == ["ask"]:
        from .ask import run

        return run(sys.argv[2:])
    p = argparse.ArgumentParser(
        epilog="Use ilm-glyphs ask for one query or ilm-glyphs read for several on one page.",
        description="Read text or pictures and reuse the actual answer marks.",
    )
    p.add_argument(
        "--writer",
        choices=("off", "8b", "2b"),
        default="off",
        help="Also load the local companion for separate writing and PDF tasks",
    )
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument(
        "--check",
        action="store_true",
        help="Load and verify each native reader, then close",
    )
    args = p.parse_args()
    if not 1024 <= args.port <= 65535:
        p.error("Choose a loopback port in the range 1024–65535.")
    if args.writer == "off" or args.check:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    try:
        if args.check:
            desk = open_desk("off")
            application(desk, args.port)
            for key in ASSETS:
                if not (HERE / key[1:]).stat().st_size:
                    raise ValueError("Missing local interface")
            for key, spec in workbook.READERS.items():
                desk.load(key)
                print(key, spec["pin"], flush=True)
            if args.writer != "off":
                boot.inspect(args.writer)
            return 0
        from ..view_cli import gpu

        with gpu() if args.writer != "off" else nullcontext():
            asyncio.run(launch(args))
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
