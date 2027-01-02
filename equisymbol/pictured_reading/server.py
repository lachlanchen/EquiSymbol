"""Handle a single page in memory, keeping original geometry outside the prompt."""

from contextlib import contextmanager
from contextvars import ContextVar
from io import BytesIO
from pathlib import Path
from threading import Thread
import signal
import subprocess

from equisymbol.answer_runs import server as parent
from equisymbol.ink_translation import service
from .desk import picture
from .release import EXPAND, DEFAULT

HERE = Path(__file__).resolve().parent
OPTIONS = ContextVar("picture_view")


def preview(image):
    output = BytesIO()
    image = image.convert("RGB")
    image.thumbnail((1800, 1800))
    image.save(output, format="PNG")
    return service.encode(output.getvalue())


class Bridge(parent.Bridge):
    def submit(self, page, *args, **kwargs):
        options = OPTIONS.get()
        result = super().submit(
            page,
            *args,
            **kwargs,
            layout=options["layout"],
            alphabet=options["alphabet"],
        )
        if result.report["picture"] is not None:
            options["photo"] = preview(picture(page))
        return result


class Page(parent.Page):
    def do_POST(self):
        token = OPTIONS.set(
            dict(
                layout=self.headers.get("X-Layout", "rows"),
                alphabet=self.headers.get("X-Alphabet"),
            )
        )
        try:
            return super().do_POST()
        finally:
            OPTIONS.reset(token)

    def push(self, **data):
        if data["event"] == "result":
            data["photograph"] = OPTIONS.get().get("photo")
        super().push(**data)


def script():
    js = parent.script().decode()
    changes = (
        (
            '"X-EquiSymbol":',
            '"X-Layout": layoutChoice.value,\n        ...(task==="answer" && readerChoice.value==="page" ? {"X-Alphabet": scriptChoice.value} : {}),\n        "X-EquiSymbol":',
        ),
        ("function draw(result) {", "function drawStrip(result) {"),
        (
            "const [i, j] = choices[current];",
            "const [i, j] = choices[current];\n        markIndex(current);",
        ),
        (
            "changeMode('answer');\nlanguage();\n",
            "const allowScript="
            + str(EXPAND).lower()
            + ", defaultScript="
            + repr(DEFAULT)
            + ";\n"
            + (HERE / "map.js").read_text()
            + "\nchangeMode('answer');\nlanguage();\n",
        ),
    )
    for old, new in changes:
        if js.count(old) != 1:
            raise ValueError("The page reader interface changed")
        js = js.replace(old, new)
    return js.encode()


class Local(parent.Local):
    def __init__(self, desk, port=0):
        code = script()
        css = (HERE / "map.css").read_bytes()
        super().__init__(desk, port)
        self.script = code
        self.style += b"\n" + css
        self.desk = Bridge(desk)
        self.RequestHandlerClass = Page


@contextmanager
def foreground(desk, port=0):
    with Local(desk, port) as app:
        worker = Thread(target=app.serve_forever, args=(0.15,))
        worker.start()
        try:
            yield app
        finally:
            app.shutdown()
            worker.join()
            with app.lock:
                pass


def serve(desk, port=0, launch=True):
    with foreground(desk, port) as app:
        url = app.url + "/"
        print("EquiSymbol · Read & Write   " + url, flush=True)
        print("Press Ctrl+C to close the local reader.", flush=True)
        if launch:
            try:
                subprocess.Popen(
                    ["xdg-open", url],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                print("Open the address on this computer.", flush=True)
        while True:
            signal.pause()
