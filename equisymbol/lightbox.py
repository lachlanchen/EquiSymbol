"""Local browser interface for one verified EquiSymbol model and one open page.

The app serves its own assets only. User images and answers stay in memory.
Visit the printed loopback address in a browser on this computer.
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from threading import BoundedSemaphore
from urllib.parse import urlsplit

from PIL import Image
import torch

from .visual_workspace import open_model

UI = Path(__file__).with_name("lightbox_ui")
MIME = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
MAX_BODY = 34 << 20


class Local(ThreadingHTTPServer):
    """One browser workspace on the IPv4 loopback interface."""

    daemon_threads = True

    def __init__(self, workspace, port=0, *, examples=None):
        if not 0 <= port <= 65535:
            raise ValueError("Use an available local port")
        self.workspace = workspace
        self.actions = BoundedSemaphore(1)
        self.files = {k: ((UI / name).read_bytes(), mime) for k, (name, mime) in MIME.items()}
        if examples:
            for key in ("print", "mark"):
                name = Path(examples) / (key + ".png")
                if name.is_file():
                    self.files["/" + key + ".png"] = (name.read_bytes(), "image/png")
        super().__init__(("127.0.0.1", port), Browser)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = "http://" + self.host


class Browser(BaseHTTPRequestHandler):
    """Do not log URLs or payloads. The browser sends same-origin JSON only."""

    server: Local
    server_version = "EquiSymbol"
    sys_version = ""
    timeout = 30

    def log_message(self, format, *args):
        pass

    def send(self, status, payload, mime="application/json; charset=utf-8"):
        if not isinstance(payload, bytes):
            payload = json.dumps(
                payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'; "
            "font-src 'self'; base-uri 'none'; form-action 'none'; object-src 'none'",
        )
        self.end_headers()
        self.wfile.write(payload)

    def problem(self, status):
        self.send(status, dict(error=HTTPStatus(status).phrase))

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self.problem(403)
        try:
            path = urlsplit(self.path).path
        except ValueError:
            return self.problem(400)
        if path not in self.server.files:
            return self.problem(404)
        self.send(200, *self.server.files[path])

    def do_POST(self):
        if self.path != "/page":
            return self.problem(404)
        if self.headers.get("Host") != self.server.host or self.headers.get("Origin") != self.server.url:
            return self.problem(403)
        if self.headers.get_content_type() != "application/json" or self.headers.get(
            "Transfer-Encoding"
        ):
            return self.problem(415)
        sizes = self.headers.get_all("Content-Length", [])
        if len(sizes) != 1 or len(sizes[0]) > 9 or not sizes[0].isdecimal():
            return self.problem(411)
        total = int(sizes[0])
        if not 0 < total <= MAX_BODY:
            return self.problem(413)
        if not self.server.actions.acquire(timeout=3):
            return self.problem(429)
        try:
            data = self.rfile.read(total)
            if len(data) != total:
                return self.problem(400)
            value = json.loads(data)
            result = self.server.workspace.submit(value)
            self.send(200, result)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except (TypeError, ValueError, UnicodeError, IndexError, KeyError, RecursionError) as error:
            self.send(422, dict(error=str(error)[:240] or "Unable to read input"))
        except (OSError, Image.DecompressionBombError, SyntaxError):
            self.send(422, dict(error="Try a smaller, legible PNG or JPEG."))
        except Exception as error:
            print("Page operation failed", type(error).__name__, flush=True)
            self.problem(500)
        finally:
            self.server.actions.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--port", type=int, default=8182)
    options = parser.parse_args(argv)
    torch.set_num_threads(1)
    if not __debug__:
        raise RuntimeError("Enable model checks")
    if options.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    work = open_model(options.manifest, options.sha256, device=options.device)
    images = Path(__file__).resolve().parents[1] / "evidence/stream-v1/one-model/examples"
    with Local(work, options.port, examples=images) as server:
        print(json.dumps(work.info), flush=True)
        print(server.url + "/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
