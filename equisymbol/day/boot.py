"""Start the local browser or inspect the files required for this installation."""

import argparse
import asyncio
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

from .server import app_for, FILES, HERE, HOST
from ..immediate import PORT

ROOT = Path(__file__).resolve().parents[2]


def profile():
    try:
        from .choice import DEFAULT

        return DEFAULT
    except ModuleNotFoundError:
        return "2b"


def show(port, opening):
    url = f"http://{HOST}:{port}/"
    print("Open " + url + " on this computer.", flush=True)
    if opening and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        try:
            subprocess.Popen(
                ["/usr/bin/xdg-open", url],
                start_new_session=True,
                stdin=subprocess.DEVNULL,
            )
        except OSError:
            print("Open the link above in your browser.", file=sys.stderr)


def existing(port, size):
    with socket.socket() as test:
        test.settimeout(0.3)
        if test.connect_ex((HOST, port)):
            return False
    conn = HTTPConnection(HOST, port, timeout=1.5)
    try:
        conn.request("GET", "/about")
        r = conn.getresponse()
        body = json.loads(r.read(4096)) if r.status == 200 else {}
        return body.get("native") == "EquiSymbol Lines" and body.get("writer") == size
    except Exception:
        return False
    finally:
        conn.close()


def inspect(size):
    from .. import reading_switch as sw
    from .. import ink_choice, page_auto

    for name, _ in FILES.values():
        if not (HERE / name).is_file():
            raise OSError("Missing app asset " + name)
    from .. import draft_reader

    sw.Reader.load(native_only=True, device="cpu", graphs=False)
    draft_reader.load("cpu")
    print("Lines and Hands verified.")
    if size != "native":
        ink_choice.restore("photo", page_auto.PHOTO, "cpu")
        from research.reading_field.study import folder

        path, rev = folder(size)
        print(size, rev)
    print("Verified the local model files and interface. No generation requested.")


async def serve(size, port, opening):
    from .desk import Desk
    from aiohttp import web

    with socket.socket() as s:
        s.settimeout(0.2)
        if not s.connect_ex((HOST, port)):
            raise RuntimeError(
                "Port in use. Close the earlier desk or choose another port."
            )
    if (
        int(
            next(
                x
                for x in Path("/proc/meminfo").read_text().splitlines()
                if x.startswith("MemAvailable:")
            ).split()[1]
        )
        < 24 << 20
    ):
        raise RuntimeError("Less than 24 GiB available for the desk.")
    used = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ]
    )
    if int(used) > 900:
        raise RuntimeError(
            "GPU 0 is in use. Try the offline Lines reader with ilm-open --lines."
        )
    print("Opening EquiSymbol Lines and verifying local files…", flush=True)
    model = Desk.load(size)
    runner = web.AppRunner(app_for(model, port), access_log=None, auto_decompress=False)
    await runner.setup()
    try:
        await web.TCPSite(runner, HOST, port).start()
        print(
            "This window runs the reader. Ctrl+C closes it and releases the GPU.",
            flush=True,
        )
        show(port, opening)
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


def main():
    p = argparse.ArgumentParser(
        description="Use the foreground local visual desk. Quit with Ctrl+C."
    )
    p.add_argument(
        "--writer",
        choices=["2b", "8b", "native"],
        default=profile(),
        help="Load one local companion or run only EquiSymbol Lines.",
    )
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument(
        "--no-browser",
        action="store_true",
        help="Print the URL without opening the browser.",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Verify the weight files without reserving a GPU.",
    )
    a = p.parse_args()
    if not 1024 <= a.port <= 65535:
        p.error("Use port 1024 to 65535")
    os.chdir(ROOT)
    os.umask(0o077)
    try:
        if a.check:
            inspect(a.writer)
            return 0
        if existing(a.port, a.writer):
            print("Using the open desk.")
            show(a.port, not a.no_browser)
            return 0
        from ..view_cli import gpu

        with gpu():
            asyncio.run(serve(a.writer, a.port, not a.no_browser))
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0
