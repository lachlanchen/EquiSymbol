"""Local application with a choice between a quotation and a single drawing."""

from contextlib import contextmanager
from pathlib import Path
from threading import Thread
import signal
import subprocess

from equisymbol.studio_ink import server
from . import release


class Interface(server.Interface):
    def send(self, typ, raw):
        if typ.startswith("text/javascript"):
            here = Path(__file__).resolve().parent
            folder = here.parent / "glyph_studio"
            raw = b"\n;\n".join(
                (
                    raw,
                    (folder / "inline.js").read_bytes(),
                    (folder / "marks.js").read_bytes(),
                    (here / "paragraph.js")
                    .read_bytes()
                    .replace(
                        b"SET_DEFAULT", b"true" if release.RECOMMENDED else b"false"
                    ),
                )
            )
        return super().send(typ, raw)


@contextmanager
def foreground(engine, port=0):
    with server.service.Local(engine, port) as http:
        http.RequestHandlerClass = Interface
        worker = Thread(target=http.serve_forever, args=(0.1,))
        worker.start()
        try:
            yield http
        finally:
            http.shutdown()
            worker.join()
            with http.lock:
                pass


def serve(engine, port=0, launch=True):
    with foreground(engine, port) as http:
        url = http.url + "/"
        print("EquiSymbol · Glyph Studio    " + url, flush=True)
        print("Press Ctrl+C to close the model.", flush=True)
        if launch:
            try:
                subprocess.Popen(
                    ["xdg-open", url],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                print("Open the address in the workstation browser.", flush=True)
        while True:
            signal.pause()
