"""A loopback browser for the visual writer. Each tab owns its page history."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
from contextlib import ExitStack
from time import monotonic

import torch

from . import runtime, workspace

FILES = Path(__file__).parent / "studio"
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}
# Identical input images to the small reader. No answer files are served.
for sample in ("train", "umbrella", "parcel", "calendar"):
    for part, ext, fmt in (("page", "png", "png"), ("question", "jpg", "jpeg")):
        for variant in range(2):
            name = f"{sample}-{part}-{variant}.{ext}"
            ASSETS["/examples/" + name] = (
                FILES.parent.parent / "sight_ui" / "examples" / name,
                "image/" + fmt,
            )
MAX_BODY = 46 << 20


class Studio(ThreadingHTTPServer):
    daemon_threads = False
    block_on_close = True

    def __init__(self, port, model, *, library=None, automatic=None):
        if automatic is not None and (
            automatic.library is not library or automatic.model is not model
        ):
            raise ValueError("Select one shared reader")
        self.automatic = automatic
        super().__init__(("127.0.0.1", port), Handler)
        self.model = model
        self.library = library
        self.sessions = OrderedDict()
        self.running = threading.Lock()
        self.allowed = {f"{h}:{self.server_port}" for h in ("localhost", "127.0.0.1")}

    def dispatch(self, key, msg, send):
        with self.running:
            for k, (stamp, old) in list(self.sessions.items()):
                if stamp + 1200 < monotonic():
                    self.sessions.pop(k)
                    old.close()
            if msg["op"] == "hello":
                if key in self.sessions:
                    self.sessions.pop(key)[1].close()
                while len(self.sessions) >= 2:
                    self.sessions.popitem(last=False)[1][1].close()
                active = workspace.Workspace(
                    self.model, library=self.library, automatic=self.automatic
                )
                self.sessions[key] = monotonic(), active
                return dict(
                    **active.state(),
                    model=self.model.about,
                    selector=self.model.locator is not None,
                    library=self.library.about if self.library else None,
                    scans=workspace.plates.available(self.library),
                    automatic=self.automatic.about if self.automatic else None,
                )
            if key not in self.sessions:
                raise ValueError("This tab has expired. Please reload.")
            _, active = self.sessions[key]
            self.sessions.move_to_end(key)
            if msg["op"] == "leave":
                self.sessions.pop(key)
                active.close()
                return dict(closed=True)
            try:
                return active.process(msg, send)
            finally:
                self.sessions[key] = monotonic(), active

    def server_close(self):
        super().server_close()
        for _, active in self.sessions.values():
            active.close()
        self.sessions.clear()


class Handler(BaseHTTPRequestHandler):
    timeout = 15
    server_version = "EquiSymbol"
    sys_version = ""
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):
        # A photograph, URL or question can contain private material.
        pass

    def begin(self, status, mime, length=None):
        self.send_response(status)
        self.send_header(
            "Content-Type",
            mime if mime.startswith("image/") else mime + "; charset=utf-8",
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'self'; script-src 'self'; connect-src 'self'; "
            "img-src data: blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        name = self.path.partition("?")[0]
        if name not in ASSETS:
            return self.begin(404, "text/plain", 0)
        file, mime = ASSETS[name]
        body = (FILES / file).read_bytes()
        self.begin(200, mime, len(body))
        self.wfile.write(body)

    def send(self, data):
        line = json.dumps(
            data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        self.wfile.write(line.encode() + b"\n")
        self.wfile.flush()

    def do_POST(self):
        host = self.headers.get("Host")
        if self.path != "/turn":
            return self.begin(404, "text/plain", 0)
        if (
            host not in self.server.allowed
            or self.headers.get("Origin") != "http://" + host
            or self.headers.get_content_type() != "application/json"
            or self.headers.get("Transfer-Encoding")
        ):
            return self.begin(403, "text/plain", 0)
        try:
            n = int(self.headers.get("Content-Length", ""))
            if not 1 <= n <= MAX_BODY:
                return self.begin(413, "text/plain", 0)
            msg = json.loads(self.rfile.read(n))
            if not isinstance(msg, dict) or not isinstance(msg.get("op"), str):
                raise ValueError()
            session = msg.pop("session", None)
            if not isinstance(session, str) or not re.fullmatch(
                "[0-9a-f]{32}", session
            ):
                raise ValueError()
        except (UnicodeError, ValueError, RecursionError):
            return self.begin(400, "text/plain", 0)
        self.begin(200, "application/x-ndjson")
        try:
            result = self.server.dispatch(session, msg, self.send)
            self.send(dict(event="done", **result))
        except (BrokenPipeError, ConnectionResetError):
            return
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.send(
                dict(
                    event="error",
                    message="Device memory full. Close unused tabs and try a shorter page.",
                )
            )
        except (
            ValueError,
            KeyError,
            OSError,
            IndexError,
            TypeError,
            OverflowError,
            RecursionError,
        ) as e:
            self.send(
                dict(
                    event="error",
                    message=str(e)[:240]
                    if isinstance(e, ValueError)
                    else "Invalid input. Check the page and question.",
                )
            )
        except Exception as e:
            print("Read failed", type(e).__name__, flush=True)
            self.send(
                dict(
                    event="error",
                    message="No reply was substituted. Retry with a shorter page or start again.",
                )
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default=8193, type=int)
    ap.add_argument("--device", choices=["0", "1", "cpu"], default="cpu")
    ap.add_argument("--model", required=True, choices=runtime.ARMS)
    ap.add_argument("--expected", help="SHA-256 of the visual update")
    ap.add_argument("--pointer", help="SHA-256 of the visual location receipt")
    ap.add_argument(
        "--library",
        choices=["untouched", "adapted"],
        help="Also read pictured dictionary questions",
    )
    ap.add_argument("--book-expected", help="Expected SHA-256 of trained book weights")
    ap.add_argument("--characters", help="SHA-256 of the private character edition")
    ap.add_argument(
        "--inline",
        choices=["split", "flat"],
        help="Enable the optional mixed reply writer",
    )
    ap.add_argument("--inline-expected", help="SHA-256 of the mixed writer weights")
    args = ap.parse_args()
    if (
        args.inline
        and args.library != "adapted"
        or (args.inline_expected and not args.inline)
    ):
        ap.error("Provide --library adapted and --inline split or flat")
    if args.characters and not args.library:
        ap.error("Provide --library when adding the character edition")
    if args.book_expected and args.library != "adapted":
        ap.error("Provide --library adapted for this checksum")
    if not 1024 <= args.port < 65536:
        ap.error("Choose a local port from 1024 to 65535")
    with runtime.machine(args.device) as device:
        model = runtime.load(
            args.model, device=device, pointer=args.pointer, expected=args.expected
        )
        with ExitStack() as stack:
            library = None
            if args.library:
                from .reference import Reader

                library = stack.enter_context(
                    Reader.open(
                        model,
                        args.library,
                        expected=args.book_expected,
                        characters=args.characters,
                        mixed=args.inline,
                        inline_expected=args.inline_expected,
                    )
                )
            server = stack.enter_context(Studio(args.port, model, library=library))
            print(
                f"Visual dialogue on http://127.0.0.1:{server.server_port}/  {model.name}",
                flush=True,
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
