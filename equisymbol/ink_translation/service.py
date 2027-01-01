"""Loopback interface. Only the per-request source is read. No history is saved."""

from base64 import b64decode, b64encode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
import json
import os
import secrets
import sys
import threading

from PIL import Image
from radial.stream_folio import png

WEB = Path(__file__).resolve().parent / "ui"
CAP = 16 << 20
PUBLIC = {
    "app.js": "text/javascript; charset=utf-8",
    "app.css": "text/css; charset=utf-8",
    "group.png": "image/png",
    "visit.png": "image/png",
}


def encode(raw):
    return b64encode(raw).decode("ascii")


def field(spec):
    if not isinstance(spec, dict):
        raise ValueError("Choose an input")
    kind = spec.get("kind")
    data = spec.get("value")
    if not isinstance(data, str):
        raise ValueError("Reading needs an image, text or a glyph file")
    if kind == "text":
        if len(data) > 81920:
            raise ValueError("Choose a shorter passage")
        if not data.strip():
            raise ValueError("Type or open something to read")
        return data
    if kind == "tokens":
        values = json.loads(data)
        if (
            not isinstance(values, list)
            or not values
            or len(values) > 16384
            or not all(
                isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 2**24
                for v in values
            )
        ):
            raise ValueError("Supply a JSON array of reading IDs")
        return values
    if kind != "file":
        raise ValueError("Unknown input")
    raw = b64decode(data, validate=True)
    if not 0 < len(raw) <= CAP:
        raise ValueError("Use a file up to 16 MiB")
    if raw.startswith((b"eqread01", b"eqglyph\x01")):
        return raw
    try:
        with Image.open(BytesIO(raw), formats=("PNG", "JPEG", "WEBP", "BMP")) as page:
            if page.width * page.height > 16_000_000:
                raise ValueError("Choose a smaller image")
            return page.copy()
    except (Image.DecompressionBombError, OSError) as err:
        raise ValueError("Open a PNG, JPEG, WebP, BMP or a glyph file") from err


def view(doc):
    if doc is None:
        return None

    def photo(layer):
        return encode(png(layer.picture)) if layer.picture else None

    return dict(
        text=doc.text,
        packet=encode(doc.eqr),
        cells=doc.record["count"],
        sha=doc.record["eqr_sha256"],
        anonymous=doc.record["anonymous"],
        original=photo(doc.original),
        marks=photo(doc.proposed),
        original_stream=encode(doc.original.payload),
        mark_stream=encode(doc.proposed.payload),
        ids=doc.proposed.description["ids"],
    )


class Local(ThreadingHTTPServer):
    # No second request may write through the shared reader until the current
    # pair has completed. The socket itself closes after each response.
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, desk, port=0):
        self.desk = desk
        self.lock = threading.Lock()
        self.key = secrets.token_hex(24)
        super().__init__(("127.0.0.1", port), Page)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = f"http://{self.host}"


class Page(BaseHTTPRequestHandler):
    server_version = "EquiSymbol"
    sys_version = ""

    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(45)

    def headers_for(self, kind, n=None):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        if n is not None:
            self.send_header("Content-Length", str(n))
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'; form-action 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.close_connection = True

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self.send_error(403)
        key = self.path[1:]
        if self.path == "/":
            content = (
                (WEB / "index.html")
                .read_text()
                .replace("%%ID%%", self.server.desk.writer.sha[:12])
                .replace("%%REQUEST%%", self.server.key)
            )
            raw = content.encode()
            typ = "text/html; charset=utf-8"
        elif key in PUBLIC:
            raw = (WEB / key).read_bytes()
            typ = PUBLIC[key]
        else:
            return self.send_error(404)
        self.headers_for(typ, len(raw))
        self.wfile.write(raw)

    def push(self, **data):
        self.wfile.write(
            json.dumps(
                data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode()
            + b"\n"
        )
        self.wfile.flush()

    def do_POST(self):
        if (
            self.path != "/read"
            or self.headers.get("Host") != self.server.host
            or self.headers.get("Origin") != self.server.url
            or self.headers.get("Content-Type") != "application/json"
            or self.headers.get("X-EquiSymbol") != self.server.key
        ):
            return self.send_error(403)
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or len(length) > 9 or not 0 < int(length) < 3 * CAP:
            return self.send_error(413)
        raw = self.rfile.read(int(length))
        if not self.server.lock.acquire(blocking=False):
            return self.send_error(409)
        try:
            self.headers_for("application/x-ndjson; charset=utf-8")
            try:
                args = json.loads(raw)
                if not isinstance(args, dict):
                    raise ValueError("Invalid reading request")
                mode = args.get("mode")
                original = field(args.get("p"))
                question = field(args.get("q")) if mode == "answer" else None

                def emit(i, cell):
                    self.push(
                        event="glyph", position=i, png=encode(png(cell.original()))
                    )

                result = self.server.desk.submit(
                    original, mode, question, progress=emit
                )
                self.push(
                    event="result",
                    source=view(result.source),
                    question=view(result.question),
                    answer=None if mode == "read" else view(result.reply),
                    trace=result.report,
                )
            except (
                ValueError,
                TypeError,
                KeyError,
                OverflowError,
                RecursionError,
            ) as e:
                self.push(event="error", message=str(e)[:240])
            except RuntimeError:
                self.push(
                    event="error",
                    message="The local reader stopped. Reopen this application.",
                )
        except (OSError, TimeoutError):
            pass
        finally:
            self.server.lock.release()


def serve(desk, port=0, launch=True):
    with Local(desk, port) as server:
        print("EquiSymbol · Read & Write   " + server.url + "/", flush=True)
        print("Use Ctrl+C to close this local reader.", flush=True)
        if launch:
            with open(os.devnull, "wb") as sink:
                try:
                    import subprocess

                    subprocess.Popen(
                        ["xdg-open", server.url + "/"], stdout=sink, stderr=sink
                    )
                except OSError:
                    print("Open the address above in a browser.", file=sys.stderr)
        try:
            server.serve_forever(0.3)
        except KeyboardInterrupt:
            pass
