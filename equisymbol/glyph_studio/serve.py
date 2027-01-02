"""Serve the same loopback application with optional local mark selection."""

from contextlib import contextmanager
from pathlib import Path
import signal
import subprocess
from threading import Thread

from equisymbol.studio_ink import server


class Interface(server.Interface):
    def send(self, typ, raw):
        if typ.startswith("text/javascript"):
            raw += b"\n;\n" + Path(__file__).with_name("inline.js").read_bytes()
            if self.server.desk.digest:
                raw += b"\n;\n" + Path(__file__).with_name("marks.js").read_bytes()
        return super().send(typ, raw)


@contextmanager
def foreground(app, port=0):
    with server.service.Local(app, port) as http:
        http.RequestHandlerClass = Interface
        thread = Thread(target=http.serve_forever, args=(0.1,))
        thread.start()
        try:
            yield http
        finally:
            http.shutdown()
            thread.join()
            with http.lock:
                pass


def serve(app, port=0, launch=True):
    with foreground(app, port) as client:
        url = client.url + "/"
        print("EquiSymbol · Glyph Studio    " + url, flush=True)
        print("Press Ctrl+C to release the model.", flush=True)
        if launch:
            try:
                subprocess.Popen(
                    ["xdg-open", url],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                print("Open this address on the workstation.", flush=True)
        while True:
            signal.pause()
