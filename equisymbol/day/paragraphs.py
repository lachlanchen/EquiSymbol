"""Native workstation reader with reversible typesetting and a shared model menu."""

from __future__ import annotations

from argparse import ArgumentParser
import asyncio
from hashlib import sha256
import sys
from time import perf_counter

from aiohttp import web

from . import follow, questions, quotation, server, visual, workbook as w
from .desk import BadInput, check
from .. import paragraph_png as printing

COURSE = quotation.HOME / ".local/stream-v1/notice-lessons/small"
NOTICE_PIN = "bc288f40ed25c3dda905670822016611c472d051a103954312a184e1a1308646"


def repack(raw: bytes, limit: int):
    from radial.ilm.tokens import lexicon
    from ..visible_reply import Carrier

    run = printing.load(raw, limit=limit)
    blob = Carrier.make(lexicon(), run).payload
    return dict(kind="pixels", data=w.encode(blob)), len(run)


def reopen(row):
    """Recover submitted sheets. Ordinary pictures keep their original route."""
    received = {}
    request = dict(row)
    for key, limit in (("page", 4096), ("question", 256)):
        item = request.get(key)
        if not isinstance(item, dict) or item.get("kind") != "pixels":
            continue
        try:
            raw = w.field(item)
            if printing.indexed(raw):
                request[key], received[key] = repack(raw, limit)
        except (ValueError, OSError, SyntaxError) as err:
            raise BadInput("digest") from err
    return request, received


def attach(reply):
    """All visible samples come from the answer packet. Leave the proof intact."""
    from radial.ilm.tokens import lexicon
    from ..visible_reply import Carrier

    entry = reply["strips"].get("answer")
    if not entry or entry["marks"] > printing.LIMIT:
        return
    encoded = reply["blobs"][entry["packet"]]
    if len(encoded) > 4 * ((printing.MAXIMUM + 2) // 3):
        return
    blob = w.field(dict(kind="pixels", data=encoded))
    run = Carrier.receive(lexicon(), blob).ink
    paragraphs = {}
    for columns in reversed(printing.CHOICES):
        try:
            sheet = printing.dump(run, columns)
        except ValueError:
            # The original EQG and proof sheet are still available.
            continue
        if len(sheet) > 2 << 20:
            continue
        ident = w.digest(sheet)
        paragraphs[str(columns)] = ident
        reply["blobs"].setdefault(ident, w.encode(sheet))
    if paragraphs:
        reply["paragraphs"] = paragraphs


class Desk(quotation.Desk, follow.Desk):
    """Both optional readers use cooperative dispatch and the same single cache."""

    def __init__(self, *, first="unified", course=COURSE):
        self.first = first
        super().__init__(course, NOTICE_PIN)
        self.notices = course is not None and (course / "fit.json").is_file()
        if (
            self.notices
            and sha256((course / "fit.json").read_bytes()).hexdigest() != NOTICE_PIN
        ):
            raise ValueError("The quotation course has changed.")
        if first not in self.about()["lens"]["readers"]:
            raise ValueError("The selected reader is unavailable on this computer.")

    def about(self):
        doc = super().about()
        lens = doc["lens"]
        choices = lens["readers"]
        if self.notices:
            choices[quotation.KEY].update(
                title="English · Privacy notices", title_zh="英文 · 隐私声明"
            )
        else:
            choices.pop(quotation.KEY)
        first = ["unified", "values", follow.KEY, quotation.KEY, "history"]
        lens["readers"] = {**{k: choices[k] for k in first if k in choices}, **choices}
        lens["default"] = self.first
        lens["paragraphs"] = 1
        return doc

    def answer(self, row, pulse=None, cancel=None):
        if not isinstance(row, dict) or row.get("mode") != "lens":
            return super().answer(row, pulse, cancel)
        if row.get("reader") == quotation.KEY and not self.notices:
            raise BadInput("request")
        check(cancel)
        start = perf_counter()
        request, received = reopen(row)
        before = perf_counter()
        result = super().answer(request, pulse, cancel)
        after = perf_counter()
        check(cancel)
        if result.get("native"):
            attach(result)
            result["reopened"] = received
            result["paragraph_s"] = perf_counter() - after + before - start
        check(cancel)
        return result


def typeset(js):
    """Add a compact view at the display boundary of the existing reader."""
    js = questions.splice(
        js, "  boot();", (visual.HERE / "paragraphs.js").read_text() + "\n  boot();"
    )
    js = questions.splice(
        js,
        '    el("ink").hidden = !s;',
        '    el("ink").hidden = !s;\n    paragraph.show(r,img);',
    )
    js = questions.splice(
        js,
        '    el("finding").textContent = findSelection(r);',
        '    paragraph.describe(r);\n    el("finding").textContent = findSelection(r);',
    )
    return questions.splice(
        js,
        "  function clearResult() {",
        "  function clearResult() {\n    paragraph.clear();",
    )


def application(desk, port):
    app = questions.application(desk, port)
    source, _, sheet = questions.assets()
    assets = {
        "/lens.js": typeset(source),
        "/lens.css": sheet + "\n" + (visual.HERE / "paragraphs.css").read_text(),
    }

    @web.middleware
    async def paragraph(req, handler):
        response = await handler(req)
        if response.status != 200 or req.path not in assets:
            return response
        return web.Response(
            text=assets[req.path],
            headers=server.HEAD,
            content_type=response.content_type,
            charset="utf-8",
        )

    app.middlewares.insert(1, paragraph)
    return app


async def serve(desk, port, show):
    app = application(desk, port)
    runner = web.AppRunner(
        app, access_log=None, auto_decompress=False, shutdown_timeout=15
    )
    await runner.setup()
    try:
        await web.TCPSite(runner, visual.HOST, port).start()
        print("EquiSymbol · Visual reader. Press Ctrl+C to close.", flush=True)
        visual.boot.show(port, show)
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--port", type=int, default=visual.PORT)
    p.add_argument(
        "--start",
        choices=("unified", "linked", "quotation", "values", "history"),
        default="unified",
    )
    args = p.parse_args()
    if not 1024 <= args.port <= 65535:
        p.error("Choose a port between 1024 and 65535.")
    try:
        asyncio.run(serve(Desk(first=args.start), args.port, not args.no_browser))
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
