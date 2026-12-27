"""Loopback-only reader with bounded input. No file URLs or outbound requests."""

from base64 import b64encode
import json
from pathlib import Path
from PIL import Image
from equisymbol.ink_span.desk import Desk
from equisymbol.leaf import server as prior

ROOT = Path(__file__).parent
PAGES = {
    "/": (ROOT / "read.html", "text/html"),
    "/leaf.css": (ROOT.parent / "leaf/leaf.css", "text/css"),
    "/read.css": (ROOT / "read.css", "text/css"),
    "/read.js": (ROOT / "read.js", "text/javascript"),
}


def respond(net, body):
    if not isinstance(body, dict):
        raise ValueError("Missing fields")
    options = body.get("options", [])
    if not isinstance(options, list) or len(options) not in (0, 2, 3, 4, 5, 6):
        raise ValueError("Use two to six choices")
    source = prior.part(body["passage"])
    query = None if body.get("ask") is None else prior.part(body["ask"])
    reply = net.read(
        source,
        query,
        [prior.part(x) for x in options],
        compose=body.get("compose", False),
    )
    return dict(
        report=reply.report,
        files={k: b64encode(v).decode("ascii") for k, v in reply.files.items()},
    )


class Route(prior.Route):
    def do_GET(self):
        if self.headers.get_all("Host") != [self.server.host]:
            return self.send({}, 403)
        if self.path == "/model":
            return self.send(self.server.stamp)
        address = self.path.partition("?")[0]
        if address not in PAGES:
            return self.send({}, 404)
        path, kind = PAGES[address]
        return self.send(path.read_bytes(), kind=kind + "; charset=utf-8")

    def do_POST(self):
        if (
            self.path != "/read"
            or self.headers.get_all("Host") != [self.server.host]
            or self.headers.get_all("Origin") != ["http://" + self.server.host]
            or len(self.headers.get_all("Content-Length", [])) != 1
            or self.headers.get_content_type() != "application/json"
            or self.headers.get_all("Transfer-Encoding")
        ):
            return self.send({}, 403)
        try:
            n = int(self.headers["Content-Length"])
        except ValueError:
            n = 0
        if not 0 < n <= prior.REQUEST:
            return self.send(dict(error="size"), 413)
        if not self.server.lock.acquire(False):
            return self.send(dict(error="busy"), 429)
        try:
            try:
                reply = respond(self.server.net, json.loads(self.rfile.read(n)))
            except (
                ValueError,
                TypeError,
                KeyError,
                OSError,
                RecursionError,
                OverflowError,
                IndexError,
                AttributeError,
                Image.DecompressionBombError,
            ):
                return self.send(dict(error="input"), 400)
            except ArithmeticError:
                return self.send(dict(error="verify"), 422)
            except Exception as err:
                print("Request failed", type(err).__name__, flush=True)
                return self.send(dict(error="reader"), 500)
            self.send(reply)
        finally:
            self.server.lock.release()


class Application(Desk):
    def __init__(self, reader, port=8201):
        super().__init__(reader, reader.stamp, port)
        self.RequestHandlerClass = Route
