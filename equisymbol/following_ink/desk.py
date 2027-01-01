"""One foreground local desk for reading, quoting, writing and reusing real ink."""

from base64 import b64decode
from contextvars import ContextVar
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import sys

from equisymbol.ink_translation import service
from equisymbol.ink_translation.desk import Desk as Original
from equisymbol.paired_stream import PairedStrip
from radial.stream_folio import png


# Worker threads process one authenticated loopback request at a time.
_CHOICE = ContextVar("replacement", default=None)
HERE = Path(__file__).resolve().parent
FORM = re.compile(r"([0-9]{1,5})[.]([0-9a-f]{1,6})[.]([0-9a-f]{64})")


def revision(header, ink):
    match = FORM.fullmatch(header)
    if not match:
        raise ValueError("Invalid replacement")
    target = int(match[1])
    symbol = chr(int(match[2], 16))
    mark = ink.destination.get(symbol)
    if mark is None or mark < 2:
        raise ValueError("Use a single glyph in this writer’s alphabet")
    selected = []
    rolling = sha256()

    def submit(i, v):
        before = ink.address(v)
        rolling.update(before.to_bytes(2, "little"))
        if i == target:
            if rolling.hexdigest() != match[3]:
                raise ValueError(
                    "The writer changed before the selected mark. Read the page again."
                )
            if mark == before:
                raise ValueError("Select a different mark")
            selected.append(i)
            return ink.mark(mark)
        return v

    return submit, selected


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
        header = _CHOICE.get()
        picked = None
        if header is not None:
            if (
                operation != "translate"
                or replace is not None
                or not isinstance(page, bytes)
                or not page.startswith(b"eqread01")
            ):
                raise ValueError("Select a mark in the written stream")
            replace, picked = revision(header, self.writer.ink)
        res = super().submit(
            page,
            operation,
            question,
            multiple=multiple,
            replace=replace,
            progress=progress,
        )
        if picked is not None:
            if len(picked) != 1 or res.report["translation"]["edited"] != 1:
                raise ValueError("No writable glyph at this position")
            res.report["intervened_at"] = picked[0]
        if operation == "translate":
            rolling = sha256()
            for row in res.report["translation"]["provenance"]:
                rolling.update(row["proposed"].to_bytes(2, "little"))
                row["prefix"] = rolling.hexdigest()
        rec = res.reply.record if res.reply else {}
        if operation == "answer" and rec.get("accepted") is not None:
            res.report["supported"] = bool(rec["accepted"])
            res.report["threshold"] = rec["support_cut"]
            res.report["support"] = rec["support"]
        res.report["camera_update"] = getattr(self.reader, "patch", None)
        return res


def assemble():
    """Extend the same bilingual controls used by the smaller writer."""
    src = (service.WEB / "app.js").read_text()
    changes = [
        ("function draw(result) {", "function drawBase(result) {"),
        ("async function run() {", "async function run(event, edit = null) {"),
        (
            'headers: {\n        "Content-Type":',
            "headers: {\n        ...(edit ? {'X-Written-Mark':edit.header} : {}),\n        \"Content-Type\":",
        ),
        ("p: p.build(),", "p: edit ? {kind:'file', value:edit.packet} : p.build(),"),
    ]
    for key, value in changes:
        if src.count(key) != 1:
            raise ValueError("Update the ink desk interface")
        src = src.replace(key, value)
    # The first call to language() belongs here, after the additional labels.
    src, ok = (
        src.rstrip().removesuffix("language();"),
        src.rstrip().endswith("language();"),
    )
    if not ok:
        raise ValueError("Unexpected script version")
    return (src + "\n" + (HERE / "inspect.js").read_text() + "\nlanguage();\n").encode()


class Page(service.Page):
    def do_GET(self):
        if (
            self.path not in ("/app.js", "/app.css")
            or self.headers.get("Host") != self.server.host
        ):
            return super().do_GET()
        if self.path == "/app.js":
            typ = service.PUBLIC["app.js"]
            raw = self.server.script
        else:
            typ = service.PUBLIC["app.css"]
            raw = (
                (service.WEB / "app.css").read_bytes()
                + b"\n"
                + (HERE / "inspect.css").read_bytes()
            )
        self.headers_for(typ, len(raw))
        self.wfile.write(raw)

    def do_POST(self):
        token = _CHOICE.set(self.headers.get("X-Written-Mark"))
        try:
            return super().do_POST()
        finally:
            _CHOICE.reset(token)

    def push(self, **data):
        if data["event"] == "result" and "translation" in data["trace"]:
            # Show the original cutouts, even when two have identical recognized names.
            raw = PairedStrip.loads(b64decode(data["source"]["packet"], validate=True))
            trace = data["trace"]["translation"]["provenance"]
            source = sorted(
                set(
                    i
                    for record in trace
                    for i, _ in sorted(record["source"], key=lambda z: -z[1])[:4]
                )
            )
            data["matched"] = {
                str(i): service.encode(png(raw.original.cells[i].original()))
                for i in source
            }
        super().push(**data)


class Local(service.Local):
    def __init__(self, desk, port=0):
        self.script = assemble()
        super().__init__(desk, port)
        self.RequestHandlerClass = Page


def serve(desk, port=0, launch=True):
    with Local(desk, port) as server:
        address = server.url + "/"
        print("EquiSymbol · Read & Write   " + address, flush=True)
        print("Use Ctrl+C to close this reader.", flush=True)
        if launch:
            try:
                with open(os.devnull, "wb") as sink:
                    subprocess.Popen(["xdg-open", address], stdout=sink, stderr=sink)
            except OSError:
                print("Open the local address above.", file=sys.stderr)
        try:
            server.serve_forever(0.3)
        except KeyboardInterrupt:
            pass
