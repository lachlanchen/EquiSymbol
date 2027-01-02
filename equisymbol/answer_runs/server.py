"""An authenticated loopback interface for the shared bilingual writer."""

from contextvars import ContextVar
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import subprocess
from threading import Thread

from equisymbol.phrase_ink import desk as base
from equisymbol.ink_translation import service

HERE = Path(__file__).resolve().parent
REQUEST = ContextVar("reader_choice")


class Bridge:
    def __init__(self, desk):
        self.desk = desk
        self.writer = desk.writer

    def submit(self, *args, **kwargs):
        option = REQUEST.get()
        value = self.desk.submit(*args, **kwargs, reader=option["reader"])
        option["citation"] = service.view(getattr(value, "citation", None))
        return value


class Page(base.Page):
    def do_POST(self):
        token = REQUEST.set(dict(reader=self.headers.get("X-Quote-Reader")))
        try:
            return super().do_POST()
        finally:
            REQUEST.reset(token)

    def push(self, **data):
        if data["event"] == "result":
            data["citation"] = REQUEST.get()["citation"]
        super().push(**data)


def script():
    text = base.assemble().decode()
    for old, new in (
        ("function draw(result) {", "function drawDraft(result) {"),
        (
            '"X-EquiSymbol":',
            '...(task === "answer" ? {"X-Quote-Reader":readerChoice.value} : {}),\n        "X-EquiSymbol":',
        ),
        ("function choose() {", "function chooseBase() {"),
    ):
        if text.count(old) != 1:
            raise ValueError("Review the common reader interface")
        text = text.replace(old, new)
    if not text.endswith("\nlanguage();\n"):
        raise ValueError("Missing language switch")
    return (
        text.removesuffix("language();\n")
        + (HERE / "evidence.js").read_text()
        + "\nchangeMode('answer');\nlanguage();\n"
    ).encode()


class Local(base.Local):
    def __init__(self, desk, port=0):
        code = script()
        style = (HERE / "evidence.css").read_bytes()
        super().__init__(Bridge(desk), port)
        self.script = code
        self.style += b"\n" + style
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
            with server.lock:
                pass


def serve(desk, port=0, launch=True):
    with foreground(desk, port) as server:
        url = server.url + "/"
        print("EquiSymbol · Read & Write   " + url, flush=True)
        print("Press Ctrl+C to close the local reader.", flush=True)
        if launch:
            try:
                with open(os.devnull, "wb") as sink:
                    subprocess.Popen(["xdg-open", url], stdout=sink, stderr=sink)
            except OSError:
                print("Open the address in a browser on this computer.", flush=True)
        while True:
            signal.pause()
