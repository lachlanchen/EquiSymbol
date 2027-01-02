"""Share the local service, checked client and two layers of each answer."""

from contextlib import contextmanager
from pathlib import Path
from threading import Thread
from hashlib import sha256
import json
from tools.ready_studio import page

HERE = Path(__file__).resolve().parent


def client(raw, features, paragraph_panel=None):
    """Mount the registered actions without altering how files or requests travel."""
    if (
        sha256(raw).hexdigest()
        == "2a6eb3c86028bd63a3eeb37e266e2575a7c7b6fa1cd684e4b774a553e8a8b0b7"
    ):
        # Match the isolated install. Leave the shared form untouched.
        raw = (
            raw[: raw.index(b'$("sample").onclick = async () => {')]
            + raw[raw.index(b"async function post(payload)") :]
        )
    original = page.script(raw)
    fields = HERE.parent
    additions = [
        original,
        (fields / "glyph_studio/inline.js").read_bytes(),
        (fields / "glyph_studio/marks.js").read_bytes(),
    ]
    if features.mixed and paragraph_panel is not None:
        additions.append(paragraph_panel.read_bytes())
    elif features.mixed:
        source = (fields / "mixed_quotes/paragraph.js").read_bytes()
        if source.count(b"SET_DEFAULT") != 1:
            raise RuntimeError("Unknown paragraph client")
        # Keep standard print accessible without changing the original defaults.
        prefix, sep, _ = source.partition(b"  function apply() {")
        if not sep or b"new MutationObserver(show)" not in prefix:
            raise RuntimeError("Missing paragraph interactions")
        additions.append(
            prefix.replace(b"SET_DEFAULT", b"true") + b"  tips();show();\n})();"
        )
    tabs = (HERE / "extra.js").read_bytes()
    if tabs.count(b"ACTIVE_OPTIONS") != 1:
        raise RuntimeError("Unknown client profile")
    additions.append(
        tabs.replace(b"ACTIVE_OPTIONS", json.dumps(features.flags()).encode())
    )
    return b"\n;\n".join(additions)


@contextmanager
def serve(engine, port=0):
    from equisymbol.studio_ink import server

    class Page(server.Interface):
        def do_GET(self):
            if self.path == "/tour.png":
                self.send_error(404)
                return
            return super().do_GET()

        def send(self, typ, raw):
            if typ.startswith("text/javascript"):
                raw = client(raw, engine.enabled, engine.paragraph_panel)
            elif typ.startswith("text/html"):
                raw = raw.replace(
                    b'        <button id="sample" class="plain" data-t="sample"></button>\n',
                    b"",
                )
            elif typ.startswith("text/css"):
                raw = (
                    page.augment(typ, raw)
                    + b"""
.writingDetail{padding:14px 0;overflow-wrap:anywhere;}
.writingDetail summary{cursor:pointer;margin-top:10px;}
.writingDetail li{padding:6px 0;line-height:1.55;}
.writingDetail code{white-space:pre-wrap;overflow-wrap:anywhere;}
#tabs{flex-wrap:wrap}
"""
                )
            return super().send(typ, raw)

    with server.service.Local(engine, port) as http:
        http.RequestHandlerClass = Page
        worker = Thread(target=http.serve_forever, args=(0.1,))
        worker.start()
        try:
            yield http
        finally:
            http.shutdown()
            worker.join()
            with http.lock:
                pass
