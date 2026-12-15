"""Verify the exact local app arguments and retained model without binding a port."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

from radial import stream_library_desk as ui
from .emit_stream_inline import cpu, receipt


HOME = Path(".local/stream-v1/ilm/studio/")
ENDPOINTS = ("/", "/excerpt", "/library", "/library.css", "/library.js")


def main():
    start = perf_counter()
    cg = cpu()
    expected = sys.argv.pop(1)
    ui.install()
    base = ui.current.base
    seen = []
    args = sha256(json.dumps(sys.argv[1:]).encode()).hexdigest()

    class Check:
        def __init__(self, app, port):
            assert port == 8180 and isinstance(app, ui.Extended)
            assert app.status()["fingerprint"] == expected
            self.server_address = ("127.0.0.1", port)
            pages = {k: sha256(base.UI[k][1].read_bytes()).hexdigest() for k in ENDPOINTS}
            assert "/excerpt" in pages
            seen.append(dict(address=self.server_address, pages=pages))
            out = []
            app.handle(
                dict(op="workbench", method="prepare", question=dict(parts=[dict(text="水")])),
                out.append,
            )
            assert len(out) == 1 and out[0]["question"]["letters"] == ["水"]
            app.bench.pipe.pages.close()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def serve_forever(self):
            return None

    base.Loopback = Check
    base.main()
    assert len(seen) == 1
    data = dict(
        existing=expected,
        argv=args,
        loaded=seen,
        code=sha256(Path(ui.__file__).read_bytes()).hexdigest(),
        cost=receipt(cg, start),
    )
    p = HOME / "expected.json"
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(sha256(p.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
