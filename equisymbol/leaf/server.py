"""One in-process visual reader. The browser has no arbitrary filesystem API."""

from base64 import b64decode, b64encode
import json
from pathlib import Path

from PIL import Image

from equisymbol.ink_span.desk import Desk, Handler, MAXIMUM as REQUEST
from . import MAXIMUM, photo

PAGES = {
    "/": ("leaf.html", "text/html"),
    "/leaf.css": ("leaf.css", "text/css"),
    "/leaf.js": ("leaf.js", "text/javascript"),
}


def part(item):
    if not isinstance(item, dict):
        raise ValueError("Missing part")
    body = item.get("value")
    kind = item.get("kind")
    if kind == "text" and isinstance(body, str):
        return body
    if kind == "tokens" and isinstance(body, list):
        return body
    if kind in ("image", "glyphs") and isinstance(body, str):
        buf = b64decode(body, validate=True)
        if len(buf) > MAXIMUM:
            raise ValueError("Large file")
        return photo(buf) if kind == "image" else buf
    raise ValueError("Expected a field")


def respond(net, payload):
    if not isinstance(payload, dict):
        raise ValueError("Expected a request")
    choices = payload.get("options", [])
    if not isinstance(choices, list) or len(choices) > 6:
        raise ValueError("Too many choices")
    q = payload.get("ask")
    output = net.read(
        part(payload["passage"]),
        part(q) if q is not None else None,
        [part(p) for p in choices],
        fixed=payload.get("fixed", False),
    )
    return dict(
        report=output.report,
        files={k: b64encode(raw).decode("ascii") for k, raw in output.files.items()},
    )


class Route(Handler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.headers.get_all("Host") != [self.server.host]:
            return self.send({}, 403)
        if self.path == "/model":
            return self.send(self.server.stamp)
        page = self.path.partition("?")[0]
        if page not in PAGES:
            return self.send({}, 404)
        name, kind = PAGES[page]
        return self.send(
            Path(__file__).with_name(name).read_bytes(), kind=kind + "; charset=utf-8"
        )

    def do_POST(self):
        if (
            self.path != "/read"
            or self.headers.get_all("Host") != [self.server.host]
            or self.headers.get_all("Origin") != ["http://" + self.server.host]
            or self.headers.get_content_type() != "application/json"
            or self.headers.get_all("Transfer-Encoding")
            or len(self.headers.get_all("Content-Length", [])) != 1
        ):
            return self.send({}, 403)
        try:
            size = int(self.headers["Content-Length"])
        except ValueError:
            size = 0
        if not 0 < size <= REQUEST:
            return self.send(dict(error="size"), 413)
        if not self.server.lock.acquire(False):
            return self.send(dict(error="busy"), 429)
        try:
            try:
                reply = respond(self.server.net, json.loads(self.rfile.read(size)))
            except (
                TypeError,
                AttributeError,
                OSError,
                KeyError,
                IndexError,
                ValueError,
                OverflowError,
                RecursionError,
                Image.DecompressionBombError,
            ):
                return self.send(dict(error="input"), 400)
            except ArithmeticError:
                return self.send(dict(error="verify"), 422)
            except Exception as exc:
                print("Refused request", type(exc).__name__, flush=True)
                return self.send(dict(error="reader"), 500)
            return self.send(reply)
        finally:
            self.server.lock.release()


class Application(Desk):
    def __init__(self, reader, port=8199):
        super().__init__(reader, reader.stamp, port)
        self.RequestHandlerClass = Route
