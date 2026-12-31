"""Read two English passages in order, asking just one question."""

from __future__ import annotations

import argparse
import asyncio
import gc
import sys
from time import perf_counter

from aiohttp import web

from . import paragraphs, questions, server, visual, workbook as w
from .desk import BadInput, check
from .unified_answers import Unified
from .workbook_models import HOME
from ..carried_question import extend
from ..linked_question import marks

KEY = "across"
PIN = "b3abdeda34dc9c8fd9cb15b5cd3d7edd4cf0719e3286fb2ff1a738fce8182297"
INDEX = HOME / "carried-answer/carry.json"
PROOF = "9d32504a961544f6d914b563c1af960738d6a93b7d4e0f572d4d882a4701e5fd"
OPTION = dict(
    title="English · One question across two pages",
    title_zh="英文 · 一个问题，两页原文",
    can_decline=True,
    previous=False,
    pin=PIN,
    verification=PROOF,
    research=True,
    purpose="Start with the passage that names a person, place or work. The reader puts its first reply before your question and looks at page 2. A wrong name can lead to a wrong final answer.",
    purpose_zh="第一页应能读出相关的人、地点或作品名。模型会把第一次回答的字形放在原问题前面，再读第二页。请核对两次回答，第一步出错可能影响结论。",
)


def inputs(row):
    if (
        set(row) != {"mode", "reader", "page", "second", "question", "previous"}
        or row["reader"] != KEY
    ):
        raise BadInput("request")
    initial = dict(row, reader="unified")
    second = initial.pop("second")
    initial, pages = paragraphs.reopen(initial)
    received, seen = paragraphs.reopen(dict(page=second))
    one, q, _ = w.inputs(initial)
    two = w.read_field(received["page"], "page")
    return one, q, two, pages, seen


def field(record, k):
    name = record["strips"][k]["packet"]
    raw = w.field(dict(kind="pixels", data=record["blobs"][name]))
    if w.digest(raw) != name:
        raise ArithmeticError("Changed ink")
    return raw


def link(record):
    """Use the ink packets recorded for the first reading, even for a pictured question."""
    if "answer" not in record["strips"]:
        return "declined", None
    raw = field(record, "answer")
    q = marks(field(record, "question"))
    if len(marks(raw, limit=4096)) + 1 + len(q) > 256:
        return "full", None
    return "sent", extend(raw, q)


def read(engine, page, question, reused, cancel):
    before = perf_counter()
    out = w.Record()
    channel, paper = page
    kind, ask = question
    result = engine.respond(paper, ask, out, cancel)
    check(cancel)
    r = dict(
        native=True,
        reader=KEY,
        release=PIN,
        input=channel,
        question_input=kind,
        offered_previous=False,
        strips=out.strips,
        blobs=out.blobs,
        reopened=reused,
        restore_s=0.0,
        **result,
    )
    paragraphs.attach(r)
    r["seconds"] = r["warm_s"] = perf_counter() - before
    check(cancel)
    return r


def read_both(engine, fields, cancel=None):
    one, q, two, pages, seen = fields
    first = read(engine, one, q, pages, cancel)
    reason, passed = link(first)
    if passed is None:
        first["handoff"] = dict(status=reason, steps=1)
        return first
    check(cancel)
    second = read(engine, two, ("glyphs", passed.packet), seen, cancel)
    if field(second, "question") != passed.packet:
        raise ArithmeticError("The second reader received a different question.")
    second.update(
        earlier=first,
        handoff=dict(
            status=reason,
            steps=2,
            start=passed.start,
            stop=passed.stop,
            length=passed.length,
            strip=first["strips"]["answer"]["packet"],
            question=first["strips"]["question"]["packet"],
            submitted=w.digest(passed.packet),
        ),
    )
    return second


class Desk(paragraphs.Desk):
    def __init__(self, *, first=KEY):
        super().__init__(first=first)

    def about(self):
        doc = super().about()
        lens = doc["lens"]
        lens["readers"] = {KEY: OPTION.copy(), **lens["readers"]}
        return doc

    def load(self, key):
        if key != KEY:
            return super().load(key)
        if self.key == KEY and self.engine is not None:
            return False
        self.key = self.engine = None
        gc.collect()
        self.engine = Unified(INDEX, PIN)
        self.key = KEY
        return True

    def answer(self, row, pulse=None, cancel=None):
        if (
            not isinstance(row, dict)
            or row.get("mode") != "lens"
            or row.get("reader") != KEY
        ):
            return super().answer(row, pulse, cancel)
        import torch

        with self.lock, torch.inference_mode():
            start = perf_counter()
            check(cancel)
            fields = inputs(row)
            if self.key != KEY and pulse:
                pulse("restore")
            before = perf_counter()
            cold = self.load(KEY)
            ready = perf_counter()
            check(cancel)
            if pulse:
                pulse("read")
            r = read_both(self.engine, fields, cancel)
            r.update(
                restore_s=ready - before if cold else 0.0,
                warm_s=perf_counter() - ready,
                seconds=perf_counter() - start,
            )
            return r


def assets(js):
    """Compose the existing page pad and checker with the optional second passage."""
    slots = [
        (
            '    const isPage = id === "paper";',
            '    const isPage = id === "paper" || id === "second-source";',
        ),
        (
            '      const label = isPage ? t("page") : t("question");',
            '      const label = !isPage ? t("question") : id === "second-source" '
            '? L("Page 2", "第二页") : d && model() === "across" '
            '? L("Page 1", "第一页") : t("page");',
        ),
        (
            '  el("model").onchange = () => {',
            '  el("model").onchange = () => {\n    page.translate();',
        ),
        (
            "    displayMode(ready, running);",
            "    displayMode(ready, running);\n    across.sync(ready,running);",
        ),
        (
            "    for (const x of [page, questionBox]) x.translate();",
            "    for (const x of [page, questionBox, across.second]) x.translate();",
        ),
        (
            "    page.set(null, false);",
            "    page.set(null, false);\n    across.second.set(null, false);",
        ),
        (
            "  function clearResult() {",
            "  function clearResult() {\n    across.clear();",
        ),
        ("    answer = r;", "    answer = r;\n    across.present(r);"),
        (
            '    } else if (page.pending()) return warn("renderFirst");',
            '    } else if (!across.prepare(data)) return;\n    else if (page.pending()) return warn("renderFirst");',
        ),
        (
            "      await validate(seen, key);",
            "      await validate(seen, key);\n      await across.verify(seen,key);",
        ),
        (
            '      if (key !== "history" && page.src()?.pdf)',
            '      if (key !== "history" && key !== "across" && page.src()?.pdf)',
        ),
        ("  boot();", (visual.HERE / "across.js").read_text() + "\n  boot();"),
    ]
    for old, new in slots:
        js = questions.splice(js, old, new)
    return js


def application(desk, port):
    app = paragraphs.application(desk, port)
    js = assets(paragraphs.typeset(questions.assets()[0]))
    css = (visual.HERE / "across.css").read_text()

    @web.middleware
    async def pages(req, handler):
        res = await handler(req)
        if res.status != 200 or req.path not in ("/lens.css", "/lens.js"):
            return res
        return web.Response(
            text=js if req.path == "/lens.js" else res.text + "\n" + css,
            content_type=res.content_type,
            headers=server.HEAD,
            charset="utf-8",
        )

    app.middlewares.insert(1, pages)
    return app


async def serve(port, first, show):
    app = application(Desk(first=first), port)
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
    if sys.argv[1:2] == ["ask"]:
        from .across_run import run

        return run(sys.argv[2:])
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use ilm-across ask --help to save both readings without opening a window.",
    )
    p.add_argument("--port", type=int, default=visual.PORT)
    p.add_argument(
        "--start",
        choices=(KEY, "unified", "values", "quotation", "linked", "history"),
        default=KEY,
    )
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    if not 1024 <= args.port <= 65535:
        p.error("Choose a port between 1024 and 65535.")
    try:
        asyncio.run(serve(args.port, args.start, not args.no_browser))
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
