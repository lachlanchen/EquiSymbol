"""Inspect runs of original glyphs and branch a translation by reopening ink."""

from contextvars import ContextVar
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
import os
import re
import subprocess

from equisymbol.coherent_reading.reader import Reader
from equisymbol.ink_translation import service
from equisymbol.ink_translation.desk import Desk as Original
from equisymbol.following_ink import desk as prior
from .runtime import Engine

HERE = Path(__file__).resolve().parent
_REPLACE = ContextVar("visual_run", default=None)
FORM = re.compile(
    r"([0-9]{1,5})[.]([0-9a-f]{1,6}(?:-[0-9a-f]{1,6}){0,15})[.]([0-9a-f]{64})"
)


def enter(header, ink):
    m = FORM.fullmatch(header)
    if not m:
        raise ValueError("Invalid replacement")
    word = "".join(chr(int(s, 16)) for s in m[2].split("-"))
    image = ink.packet(ink.chinese(word))
    return int(m[1]), image, m[3]


class Desk(Original):
    def submit(
        self,
        page,
        operation,
        question=None,
        *,
        multiple=True,
        replace=None,
        progress=None,
    ):
        header = _REPLACE.get()
        if header is not None:
            if (
                not isinstance(page, bytes)
                or not page.startswith(b"eqread01")
                or replace is not None
            ):
                raise ValueError("Choose a run in the original written draft")
            replace = enter(header, self.writer.ink)
        if replace is not None and operation != "translate":
            raise ValueError("Edit a translation")
        res = super().submit(
            page,
            operation,
            question,
            multiple=multiple,
            replace=replace,
            progress=progress,
        )
        if replace is not None:
            res.report["intervened_at"] = replace[0]
        rec = res.reply.record if res.reply else {}
        if operation == "answer" and rec.get("accepted") is not None:
            res.report.update(
                supported=bool(rec["accepted"]),
                threshold=rec["support_cut"],
                support=rec["support"],
            )
        res.report["camera_update"] = getattr(self.reader, "patch", None)
        return res


def assemble():
    base = prior.assemble()
    end = (prior.HERE / "inspect.js").read_bytes() + b"\nlanguage();\n"
    if not base.endswith(end):
        raise ValueError("Review application extension")
    return (
        base[: -len(end)].replace(b"X-Written-Mark", b"X-Ink-Run")
        + (HERE / "runs.js").read_bytes()
        + b"\nlanguage();\n"
    )


class Page(service.Page):
    def do_GET(self):
        if (
            self.path not in ("/app.css", "/app.js")
            or self.headers.get("Host") != self.server.host
        ):
            return super().do_GET()
        key = self.path[1:]
        data = self.server.script if key == "app.js" else self.server.style
        self.headers_for(service.PUBLIC[key], len(data))
        self.wfile.write(data)

    def do_POST(self):
        token = _REPLACE.set(self.headers.get("X-Ink-Run"))
        try:
            return super().do_POST()
        finally:
            _REPLACE.reset(token)


class Local(service.Local):
    def __init__(self, desk, port=0):
        self.script = assemble()
        self.style = b"\n".join(
            p.read_bytes() for p in (service.WEB / "app.css", HERE / "runs.css")
        )
        super().__init__(desk, port)
        self.RequestHandlerClass = Page


@contextmanager
def foreground(desk, port=0):
    with Local(desk, port) as server:
        worker = Thread(target=server.serve_forever, args=(0.15,))
        worker.start()
        try:
            yield server
        finally:
            server.shutdown()
            worker.join()
            # Do not close the optical reader during an unfinished request.
            with server.lock:
                pass


def serve(desk, port=0, launch=True):
    with foreground(desk, port) as server:
        url = server.url + "/"
        print("EquiSymbol · Read & Write   " + url, flush=True)
        print("Press Ctrl+C to close the reader.", flush=True)
        if launch:
            try:
                with open(os.devnull, "wb") as sink:
                    subprocess.Popen(["xdg-open", url], stdout=sink, stderr=sink)
            except OSError:
                print("Open the address in a local browser.", flush=True)
        import signal

        while True:
            signal.pause()


@contextmanager
def session(*, device="cuda"):
    writer = Engine.load(device=device)
    with Reader() as reader:
        yield Desk(reader, writer)
