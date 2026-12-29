"""Local document application. Private HTTP requests never open a client path."""

from base64 import b64decode, b64encode
import json
from pathlib import Path
from time import monotonic

from PIL import Image
from radial.stream_exchange import MAGIC
from equisymbol.ink_span.desk import Desk, Handler, PAGES
from .pages import MAX_FILE, sha
from .library import PDF_MAX

LIMIT = 2 * ((MAX_FILE + 2) // 3 * 4) + 65536


def decode_book(stream, size):
    """Length-delimited metadata followed by the exact PDF, without base64."""
    if size < 4 + 1 + 5:
        raise ValueError("Incomplete book header")
    length = stream.read(4)
    end = int.from_bytes(length, "big")
    pages = size - 4 - end
    if len(length) != 4 or not 1 <= end <= LIMIT or not 5 <= pages <= PDF_MAX:
        raise ValueError("Unexpected book request length")
    meta = json.loads(stream.read(end))
    if not isinstance(meta, dict) or "page" in meta:
        raise ValueError("Unexpected book metadata")
    raw = stream.read(pages)
    if len(raw) != pages or not raw.startswith(b"%PDF-"):
        raise ValueError("Incomplete book")
    return meta, raw


def part(item):
    if set(item) != {"kind", "value"}:
        raise ValueError("Unknown fields")
    kind, value = item["kind"], item["value"]
    if (
        kind == "text"
        and isinstance(value, str)
        and value.strip()
        and len(value) <= 8192
    ):
        return value
    if (
        kind == "ids"
        and isinstance(value, list)
        and 1 <= len(value) <= 8192
        and all(
            isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 2**31
            for v in value
        )
    ):
        return value
    if kind in ("photo", "eqg") and isinstance(value, str):
        binary = b64decode(value, validate=True)
        if 0 < len(binary) <= MAX_FILE and binary.startswith(MAGIC) == (kind == "eqg"):
            return binary
    raise ValueError("Unknown content")


def encode(result):
    return dict(
        record=result.record,
        files={k: b64encode(blob).decode("ascii") for k, blob in result.files.items()},
    )


class Route(Handler):
    def do_GET(self):
        if self.headers.get_all("Host") != [self.server.host]:
            return self.send({}, 403)
        if self.path == "/model":
            return self.send(self.server.stamp)
        path = self.path.partition("?")[0]
        if path not in PAGES:
            return self.send({}, 404)
        name, kind = PAGES[path]
        self.send(Path(__file__).with_name(name).read_bytes(), kind=kind)

    def do_POST(self):
        book = self.path == "/book"
        kind = "application/octet-stream" if book else "application/json"
        if (
            self.path not in {"/read", "/forget", "/book"}
            or self.headers.get_all("Host") != [self.server.host]
            or self.headers.get_all("Origin") != ["http://" + self.server.host]
            or self.headers.get_all("Content-Type") != [kind]
            or self.headers.get_all("Transfer-Encoding")
            or len(self.headers.get_all("Content-Length", [])) != 1
        ):
            return self.send({}, 403)
        try:
            size = int(self.headers["Content-Length"])
        except ValueError:
            size = 0
        if not 0 < size <= (LIMIT + 4 + PDF_MAX if book else LIMIT):
            return self.send(dict(error="size"), 413)
        if not self.server.lock.acquire(False):
            return self.send(dict(error="busy"), 409)
        # Complete the model transaction before advertising a finished response.
        # A browser can submit its next question while the previous send returns.
        try:
            if book:
                obj, raw = decode_book(self.rfile, size)
                response = self.server.respond(obj, book=raw)
            elif self.path == "/forget":
                self.server.forget()
                response = dict(cleared=True)
            else:
                response = self.server.respond(json.loads(self.rfile.read(size)))
            payload, status = json.dumps(response).encode(), 200
        except (
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            OverflowError,
            RecursionError,
            ValueError,
            OSError,
            Image.DecompressionBombError,
        ):
            payload, status = dict(error="input"), 400
        except ArithmeticError:
            payload, status = dict(error="verify"), 422
        except Exception as exc:
            print("Reading error", type(exc).__name__, flush=True)
            payload, status = dict(error="reader"), 500
        finally:
            self.server.lock.release()
        self.send(payload, status)


class Application(Desk):
    """One optional short-lived page observation. No text or answer cache."""

    def __init__(self, session, port=8269):
        super().__init__(session, session.about, port)
        self.RequestHandlerClass = Route
        self.forget()

    def forget(self):
        self.until = 0
        self.cached = None

    def service_actions(self):
        super().service_actions()
        if self.until and self.until <= monotonic() and self.lock.acquire(False):
            try:
                if self.until <= monotonic():
                    self.forget()
            finally:
                self.lock.release()

    def respond(self, obj, *, book=None):
        if not isinstance(obj, dict) or set(obj) - {
            "page",
            "question",
            "mode",
            "reuse",
        }:
            raise ValueError("Malformed request")
        mode = obj.get("mode")
        if mode not in self.net.modes:
            raise ValueError("Unknown mode")
        question = part(obj["question"])
        page = (
            book
            if book is not None
            else part(obj["page"])
            if obj.get("page") is not None
            else None
        )
        reuse = obj.get("reuse", False)
        if not isinstance(reuse, bool):
            raise ValueError("Use a boolean")
        started = monotonic()
        hit = False
        if reuse and isinstance(page, bytes) and not page.startswith(MAGIC):
            # The complete file must be supplied each time. No retrieval by ID.
            key = sha(page)
            if (
                self.cached is not None
                and self.until > started
                and self.cached[0] == key
            ):
                page = self.cached[1]
                hit = True
            else:
                self.forget()
                page = self.net.page(page)
            self.cached = (key, page)
            self.until = monotonic() + 120
        else:
            self.forget()
        answer = encode(self.net.ask(question, page=page, mode=mode))
        if self.cached is not None:
            self.until = monotonic() + 120
        answer["observation_reused"] = hit
        answer["seconds"] = monotonic() - started
        return answer


def serve(net, port):
    with Application(net, port) as desk:
        print(
            f"Open http://{desk.host}/ on this computer. Ctrl+C to close.", flush=True
        )
        try:
            desk.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            desk.forget()
