"""The original local studio, with notices for the common state."""

from contextlib import contextmanager
from threading import Thread
import signal
import subprocess

from equisymbol.studio_ink import server


def banner(kept):
    text = (
        "Single writer · Four tasks share one update. 单一模型 · 四项任务共用一组权重。"
    )
    if not kept:
        text += " Research only. Check answers against the source. 部分任务未达标，请核对原文。"
    return ('<p id="edition" role="note">' + text + "</p>").encode()


class Interface(server.Interface):
    def send(self, typ, raw):
        if typ.startswith("text/html"):
            if raw.count(b"<main>") != 1:
                raise RuntimeError("Unknown application layout")
            raw = raw.replace(b"<main>", banner(self.server.kept) + b"<main>")
        elif typ.startswith("text/css"):
            raw += b"\n#edition{padding:0.75em 4vw;margin:0;color:#593807;background:#fff0cc;font-size:0.94rem;line-height:1.45}"
        return super().send(typ, raw)


@contextmanager
def foreground(engine, kept, port=0):
    with server.service.Local(engine, port) as http:
        http.kept = kept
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


def serve(engine, kept, port=0, launch=True):
    with foreground(engine, kept, port) as http:
        url = http.url + "/"
        print("EquiSymbol · Single writer    " + url, flush=True)
        print("Press Ctrl+C to close the model.", flush=True)
        if launch:
            try:
                subprocess.Popen(
                    ["xdg-open", url],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                print("Open the address in a local browser.", flush=True)
        while True:
            signal.pause()
