"""Add the letter camera to the existing single-user local application."""

from contextlib import contextmanager
from pathlib import Path
import signal
import subprocess
from threading import Thread

from equisymbol.pictured_reading import server as main

HERE = Path(__file__).resolve().parent


def script(base):
    code = base.decode()
    end = "changeMode('answer');\nlanguage();\n"
    if not code.endswith(end):
        raise ValueError("Check the shared application entry")
    for initial, updated in (
        ("function choose() {", "function ordinarySettings() {"),
        (
            'task==="answer" && readerChoice.value==="page" ?',
            'task==="answer" && readerChoice.value==="page" && layoutChoice.value!=="letters" ?',
        ),
    ):
        if code.count(initial) != 1:
            raise ValueError("Check the shared camera settings")
        code = code.replace(initial, updated)
    return (
        code.removesuffix(end) + (HERE / "options.js").read_text() + "\n" + end
    ).encode()


class Local(main.Local):
    def __init__(self, desk, port=0):
        super().__init__(desk, port)
        try:
            self.script = script(self.script)
        except Exception:
            self.server_close()
            raise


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
                print("Open this address on the training computer.", flush=True)
        while True:
            signal.pause()
