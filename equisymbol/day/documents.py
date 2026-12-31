"""Opt-in PDF search and calculation. Same one GPU and daily reader."""

import argparse
import asyncio
from pathlib import Path
import os
import socket
import sys
import subprocess
from . import boot, papers

from .server import HOST
from ..immediate import PORT


async def launch(args):
    from aiohttp import web
    from .desk import Desk

    with socket.socket() as s:
        s.settimeout(0.3)
        if not s.connect_ex((HOST, args.port)):
            raise RuntimeError(
                "Port occupied. Close the earlier desk or choose another port."
            )
    info = Path("/proc/meminfo").read_text().splitlines()
    if (
        int(next(x for x in info if x.startswith("MemAvailable:")).split()[1])
        < 24 << 20
    ):
        raise RuntimeError("Less than 24 GiB available for the desk.")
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
        raise RuntimeError("GPU 0 is in use. You can use ilm-open --lines offline.")
    print("Loading EquiSymbol Lines and the document desk…", flush=True)
    desk = Desk.load(args.writer)
    runner = web.AppRunner(
        papers.extend(desk, args.port),
        access_log=None,
        auto_decompress=False,
        shutdown_timeout=15,
    )
    await runner.setup()
    try:
        await web.TCPSite(runner, HOST, args.port).start()
        print(
            "Keep this window open. Ctrl+C closes the desk and releases the GPU.",
            flush=True,
        )
        boot.show(args.port, not args.no_browser)
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


def main():
    p = argparse.ArgumentParser(
        description="Read a trusted PDF locally. Search and examine the original marks."
    )
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--writer", choices=("8b", "native", "2b"), default=boot.profile())
    p.add_argument("--no-browser", action="store_true")
    p.add_argument(
        "--check", action="store_true", help="Verify local files without using a GPU."
    )
    a = p.parse_args()
    if not 1024 <= a.port <= 65535:
        p.error("Use a port between 1024 and 65535")
    os.chdir(boot.ROOT)
    os.umask(0o077)
    try:
        from .. import visible_book
        import pymupdf

        if not hasattr(pymupdf, "open") or not all(
            (boot.HERE / name[1:]).is_file() for name in papers.EXTRAS
        ):
            raise RuntimeError("Document reader is incomplete")
        if a.check:
            visible_book.load()
            boot.inspect(a.writer)
            print("PDF tools verified.")
            return 0
        from ..view_cli import gpu

        with gpu():
            asyncio.run(launch(a))
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0
