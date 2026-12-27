"""Loopback desk. Nothing is published, uploaded or retained between requests."""

from base64 import b64decode, b64encode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from pathlib import Path
from time import perf_counter
from .surface import Surface, ask, files

MAXIMUM = 23 << 20
PAGES = {
    "/": ("desk.html", "text/html; charset=utf-8"),
    "/desk.css": ("desk.css", "text/css"),
    "/desk.js": ("desk.js", "text/javascript; charset=utf-8"),
}


def visible(part):
    kind = part["kind"]
    if kind == "text":
        return Surface.typed(part["value"], fixed=part.get("fixed", False))
    if kind == "tokens":
        return Surface.tokens(part["value"], fixed=part.get("fixed", False))
    if kind == "glyphs":
        return Surface.glyphs(b64decode(part["value"], validate=True))
    if kind == "photo":
        return Surface.photo(
            b64decode(part["value"], validate=True), part.get("layout", "auto")
        )
    raise ValueError("Unknown input kind")


def respond(net, stamp, request):
    start = perf_counter()
    source = visible(request["passage"])
    question = visible(request["ask"]) if request.get("ask") else None
    if question is None and request["passage"]["kind"] != "photo":
        raise ValueError("A single form requires the full page photograph")
    answer = ask(net, source, question)
    data = files(source, question, answer, stamp)
    seconds = perf_counter() - start
    return dict(
        ms=round(1000 * seconds, 2),
        status=answer.status,
        outputs={k: b64encode(v).decode("ascii") for k, v in data.items()},
    )


class Desk(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 6

    def __init__(self, net, stamp, port):
        self.net = net
        self.stamp = stamp
        self.lock = threading.Lock()
        super().__init__(("127.0.0.1", port), Handler)
        self.host = f"127.0.0.1:{self.server_port}"


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def send(self, data, code=200, kind="application/json; charset=utf-8"):
        body = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; base-uri 'none'; object-src 'none'; form-action 'none'; img-src 'self' data: blob:; frame-ancestors 'none'",
        )
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Type", kind)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self.send({}, 403)
        if self.path == "/model":
            return self.send(self.server.stamp)
        path = self.path.split("?")[0]
        if path not in PAGES:
            return self.send({}, 404)
        name, kind = PAGES[path]
        return self.send(Path(__file__).with_name(name).read_bytes(), kind=kind)

    def do_POST(self):
        if (
            self.path != "/read"
            or self.headers.get("Host") != self.server.host
            or self.headers.get("Origin") != "http://" + self.server.host
            or self.headers.get_content_type() != "application/json"
        ):
            return self.send({}, 403)
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = 0
        if not 0 < n <= MAXIMUM:
            return self.send({"error": "Use files of at most 8 MiB each."}, 413)
        if not self.server.lock.acquire(False):
            return self.send({"error": "The reader is busy. Try again shortly."}, 429)
        try:
            payload = json.loads(self.rfile.read(n))
            r = respond(self.server.net, self.server.stamp, payload)
        except (
            KeyError,
            TypeError,
            AttributeError,
            ValueError,
            OSError,
            OverflowError,
            RecursionError,
        ):
            return self.send(
                {
                    "error": "Use printed, horizontal text or a valid stream. Check the lengths and file format."
                },
                400,
            )
        except Exception as exc:
            print("Reader error", type(exc).__name__, flush=True)
            return self.send({"error": "Could not finish this reading."}, 500)
        finally:
            self.server.lock.release()
        self.send(r)

    def log_message(self, *args):
        pass


def serve(net, stamp, port):
    with Desk(net, stamp, port) as app:
        print(
            f"Open http://{app.host}/ in a browser on this computer. Ctrl+C to close.",
            flush=True,
        )
        try:
            app.serve_forever()
        except KeyboardInterrupt:
            pass
