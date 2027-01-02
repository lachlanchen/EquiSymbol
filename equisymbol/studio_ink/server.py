"""A serial loopback desk. Keep no history or inputs on disk."""

from contextlib import contextmanager
from html import escape
import json
from pathlib import Path
import signal
import subprocess
from PIL import Image
from threading import Thread

from equisymbol.ink_translation import service
from . import active, desk, strip

UI = Path(__file__).resolve().parent / "ui"
EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / "evidence/stream-v1/pictured-reading/examples/columns.png"
)


def boxes(layer):
    data = layer.description
    if "boxes" in data:
        return data["boxes"]
    return [
        [x, y, x + w, y + h]
        for (x, y), (w, h) in zip(data["positions"], data["tiles"], strict=True)
    ]


def view(doc):
    if doc is None:
        return None
    data = service.view(doc)
    for name, layer in (("ink", doc.original), ("read", doc.proposed)):
        coords = boxes(layer)
        if layer.picture and len(coords) != data["cells"]:
            raise ValueError("Check the picture positions")
        data[name + "_boxes"] = coords
    return data


def intake(spec):
    value = service.field(spec)
    drawings = spec.get("drawings", [])
    if not isinstance(drawings, list) or len(drawings) > 8:
        raise ValueError("Choose one to eight inline marks")
    if drawings:
        if not isinstance(value, str):
            raise ValueError("Attach drawings to typed text")
        images = []
        for x in drawings:
            im = service.field(x)
            if not isinstance(im, Image.Image) or max(im.size) > 512:
                raise ValueError("Use drawing files up to 512 pixels on a side")
            images.append(im)
        return strip.with_drawings(value, images)
    return value


def handle(engine, args):
    if not isinstance(args, dict):
        raise ValueError("Expected a reading request")
    if args.get("mode") == "slice":
        raw = service.field(args.get("p"))
        if not isinstance(raw, bytes) or not raw.startswith(b"eqread01"):
            raise ValueError("Select from a paired stream")
        return dict(slice=view(strip.interval(raw, args.get("start"), args.get("end"))))
    mode = args.get("mode")
    query = intake(args["q"]) if "q" in args else None
    result = engine.submit(
        intake(args.get("p")),
        mode,
        query,
        layout=args.get("layout", "rows"),
        temporary=args.get("temporary", False),
    )
    return dict(
        source=view(result.source),
        question=view(result.question),
        answer=None if result.reply is result.source else view(result.reply),
        citation=view(getattr(result, "citation", None)),
        trace=result.report,
    )


class Interface(service.Page):
    def send(self, typ, raw):
        self.headers_for(typ, len(raw))
        self.wfile.write(raw)

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self.send_error(403)
        if self.path == "/":
            info = json.dumps(
                dict(
                    modes=desk.MODES,
                    layouts=desk.LAYOUTS,
                    temporary=bool(active.SHARED),
                )
            )
            page = (
                (UI / "index.html")
                .read_text(encoding="utf-8")
                .replace("%%REQUEST%%", self.server.key)
                .replace("%%OPTIONS%%", escape(info, quote=True))
            )
            self.send("text/html; charset=utf-8", page.encode())
        elif self.path == "/studio.js":
            self.send("text/javascript; charset=utf-8", (UI / "studio.js").read_bytes())
        elif self.path == "/studio.css":
            self.send("text/css; charset=utf-8", (UI / "studio.css").read_bytes())
        elif self.path == "/tour.png":
            self.send("image/png", EXAMPLE.read_bytes())
        else:
            return self.send_error(404)

    def do_POST(self):
        if (
            self.path != "/read"
            or self.headers.get("Host") != self.server.host
            or self.headers.get("Origin") != self.server.url
            or self.headers.get("Content-Type") != "application/json"
            or self.headers.get("X-EquiSymbol") != self.server.key
        ):
            return self.send_error(403)
        size = self.headers.get("Content-Length", "")
        if not size.isdecimal() or len(size) > 9 or not 0 < int(size) < 3 * service.CAP:
            return self.send_error(413)
        body = self.rfile.read(int(size))
        if not self.server.lock.acquire(False):
            return self.send_error(409)
        try:
            try:
                payload = handle(self.server.desk, json.loads(body))
                raw = json.dumps(
                    payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ).encode()
            except (
                ValueError,
                TypeError,
                IndexError,
                KeyError,
                OverflowError,
                RecursionError,
            ) as exc:
                raw = json.dumps(
                    dict(error=str(exc)[:250] or "Check the input files")
                ).encode()
            except (RuntimeError, OSError):
                raw = json.dumps(
                    dict(
                        error="The local model could not finish. Check the installation and restart."
                    )
                ).encode()
            self.send("application/json; charset=utf-8", raw)
        except (OSError, TimeoutError):
            return
        finally:
            self.server.lock.release()


@contextmanager
def foreground(engine, port=0):
    with service.Local(engine, port) as server:
        server.RequestHandlerClass = Interface
        worker = Thread(target=server.serve_forever, args=(0.12,))
        worker.start()
        try:
            yield server
        finally:
            server.shutdown()
            worker.join()
            with server.lock:
                pass


def serve(engine, port=0, launch=True):
    with foreground(engine, port) as server:
        url = server.url + "/"
        print("EquiSymbol · Glyph Studio   " + url, flush=True)
        print("Press Ctrl+C to release the model.", flush=True)
        if launch:
            try:
                subprocess.Popen(
                    ["xdg-open", url],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                print("Open the address in a browser on this computer.", flush=True)
        while True:
            signal.pause()
