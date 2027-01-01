"""EquiSymbol. Read a picture into marks, check a reading or ask a new question."""

from __future__ import annotations

import argparse
import asyncio
from base64 import b64decode
import gc
from io import BytesIO
import sys
from time import perf_counter

from aiohttp import web
from PIL import Image
from . import (
    across,
    aligned,
    glance,
    paragraphs,
    questions,
    server,
    visual,
    workbook as w,
)
from .desk import BadInput, check
from .. import glass_stream

KEY = "transcribe"
SENSOR = "camera-only"
SPEC = dict(
    title="Read into glyphs",
    title_zh="只读字形",
    previous=False,
    pin=glance.CERTIFICATE,
    purpose="Read a horizontal column of Chinese or English. Compare the captured shapes with the proposed reading. Mistakes in names and numbers are common.",
    purpose_zh="可读单栏横排中文或英文。对照原图和识别出的字形，人名和数字尤其容易读错。",
)


def camera():
    """Restore only the three visual components. No passage model is needed here."""
    from . import reader, styles, surrounding
    from .. import handwriting_page, local_glance

    step = glance.strength((reader.HOME / "local-glance/strength.json").read_bytes())
    first = handwriting_page.camera(styles.CAMERA)
    dense = surrounding.predictor(
        reader.HOME / "two-sided-ink/dense.safetensors",
        first.register_ids.index(-1, local_glance.EXT),
    )
    glass = local_glance.Glass.load(
        reader.HOME / "handwriting/character/export/reader.json", glance.BRUSH, first
    )
    return local_glance.Camera(first, dense, glass, step)


def keep_packet(record, kind, field, pair):
    """Preserve a verified wire image, even when the encoder uses different compression."""
    if kind not in ("glyphs", "paired"):
        return
    raw = w.field(field)
    from ..paired_stream import parts
    from ..visible_reply import Carrier
    from radial.ilm.tokens import lexicon

    if kind == "paired":
        layers = parts(raw)
    elif isinstance(raw, bytes) and raw.startswith(b"eqglyph\x01"):
        layers = (raw, raw)
    else:
        return
    replaced = set()
    for key, layer, ink in zip(
        ("page", "answer"), layers, (pair.observed, pair.proposed), strict=True
    ):
        meta = record.strips[key]
        digest = w.digest(layer)
        if digest == meta["packet"]:
            continue
        checked = Carrier.receive(lexicon(), layer)
        if checked.ink != ink:
            raise ArithmeticError("The supplied glyphs have changed")
        if checked.corrections:
            # Leave the fresh, corrected packet in place.
            continue
        if not checked.unidentified:
            meta["addresses"] = list(checked.addresses)
        replaced.add(meta["packet"])
        meta["packet"] = digest
        record.blobs[digest] = w.encode(layer)
    for digest in replaced - {item["packet"] for item in record.strips.values()}:
        del record.blobs[digest]


def label_matches(reply):
    def planes():
        for k, v in reply["strips"].items():
            raw = b64decode(reply["blobs"][v["png"]], validate=True)
            if w.digest(raw) != v["png"]:
                raise ArithmeticError("Inconsistent display bytes")
            with Image.open(BytesIO(raw)) as im:
                if im.format != "PNG" or im.width * im.height > 32_000_000:
                    return
                yield k, (im, v["boxes"])

    before = perf_counter()
    result = glass_stream.concordance(planes())
    reply["same_shape"] = result if result.keys() == reply["strips"].keys() else {}
    reply["shape_s"] = perf_counter() - before


class Desk(across.Desk, glance.Desk):
    """One model cache. One history-free request. All readers export the same packets."""

    def __init__(self, *, first="unified"):
        super().__init__(first=first)

    def about(self):
        doc = super().about()
        lens = doc["lens"]
        all_specs = {**lens["readers"], KEY: SPEC.copy()}
        key_order = (
            "unified",
            KEY,
            "across",
            "linked",
            "glance",
            "history",
            "quotation",
            "values",
        )
        lens["readers"] = {
            **{k: all_specs[k] for k in key_order if k in all_specs},
            **all_specs,
        }
        lens["physical"] = 1
        return doc

    def open_eye(self):
        if self.key == glance.KEY:
            return self.engine.sensor
        if self.key != SENSOR:
            self.key = self.engine = None
            gc.collect()
            self.engine = camera()
            self.key = SENSOR
        return self.engine

    def receive(self, row, pulse=None, cancel=None):
        import torch

        if set(row) != {"mode", "reader", "page"}:
            raise BadInput("request")
        with self.lock, torch.inference_mode():
            t = perf_counter()
            check(cancel)
            row, opened = paragraphs.reopen(row)
            kind, original = w.read_field(row["page"], "page", paired=True)
            checked = perf_counter()
            cold = kind == "image" and self.key not in (SENSOR, glance.KEY)
            if cold:
                if pulse:
                    pulse("restore")
                self.open_eye()
            loaded = perf_counter()
            check(cancel)
            if pulse:
                pulse("read")
            pair = glass_stream.read(kind, original, self.open_eye)
            check(cancel)
            log = w.Record()
            log.add("page", pair.observed, field=pair.photo)
            log.add("answer", pair.proposed)
            keep_packet(log, kind, row["page"], pair)
            changed = pair.changed
            when = perf_counter()
            reply = dict(
                native=True,
                reader=KEY,
                release=SPEC["pin"],
                input=kind,
                question_input="none",
                action=KEY,
                offered_previous=False,
                used_previous=False,
                changed=changed,
                locations=[],
                windows=0,
                strips=log.strips,
                blobs=log.blobs,
                restore_s=loaded - checked if cold else 0.0,
                warm_s=when - loaded,
                reopened=opened,
                seconds=when - t,
                camera_used=kind == "image",
                inserted=[]
                if pair.photo is None
                else list(map(int, pair.photo.inserted)),
            )
            paragraphs.attach(reply)
            reply["paragraph_s"] = perf_counter() - when
            return reply

    def answer(self, row, pulse=None, cancel=None):
        if not isinstance(row, dict) or row.get("mode") != "lens":
            return super().answer(row, pulse, cancel)
        if row.get("reader") == KEY:
            result = self.receive(row, pulse, cancel)
        elif aligned.supplied(row):
            result = aligned.answer(self, row, pulse, cancel)
        else:
            result = super().answer(row, pulse, cancel)
        check(cancel)
        if result.get("earlier"):
            label_matches(result["earlier"])
        label_matches(result)
        check(cancel)
        return result


def script():
    """Compose the app from the previously measured screen and document reader."""
    js = across.assets(paragraphs.typeset(questions.assets()[0]))
    for key, new in (
        ("  boot();", (visual.HERE / "marks.js").read_text() + "\n  boot();"),
        (
            "  const t = (k) =>",
            '  words.transcribe = ["Glyph stream","字形流"];\n  words.none = ["No question","没有问题"];\n  words.needPage=["Add a passage first.","请先输入原文。"];\n  const t = (k) =>',
        ),
        (
            "    across.sync(ready,running);",
            "    across.sync(ready,running);\n    marks.sync(ready,running);",
        ),
        (
            '    if (model() === "history") {',
            '    marks.ask();\n    if (model() === "history") {',
        ),
        (
            "  function pairOf(r, key) {",
            '  function pairOf(r, key) {\n    if (r?.reader==="transcribe") return marks.pair(r,key);',
        ),
        (
            'r?.reader !== "printed"',
            '!(r?.reader==="printed" || (["values","unified"].includes(r?.reader) && (r?.input==="paired" || r?.question_input==="paired")))',
        ),
        ('"Read differently", "识别有变化"', '"Changed shape", "字形有变化"'),
        ('"Different readings on "', '"Different pixels on "'),
        (
            '" 个字形的读法有变化。请对比两种视图。"',
            '" 处字形的像素有变化。请对比原始图样与模型读法。"',
        ),
        ("    across.clear();", "    across.clear();\n    marks.clear();"),
        (
            "    if (move) focusMark();",
            "    marks.inspect(ctx,view);\n    if (move) focusMark();",
        ),
        (
            "    if (!loc.length)",
            '    if (r.reader==="transcribe") parts.push(marks.description(r));\n    else if (!loc.length)',
        ),
        (
            "    const item = reuse();\n    item.picture = imageURL(item.thumb);\n    resetPrior();",
            "    const item = reuse();\n    marks.ask();\n    item.picture = imageURL(item.thumb);\n    resetPrior();",
        ),
        (
            "    else if (!data.page.data.trim() || !data.question.data.trim())",
            '    else if (key==="transcribe") {\n      if (!data.page.data.trim()) return warn("needPage");\n      delete data.question;\n      delete data.previous;\n    }\n    else if (!data.page.data.trim() || !data.question.data.trim())',
        ),
        (
            "        : !r.strips.question)",
            '        : key==="transcribe" ? (!!r.strips.question || r.action!==key || r.strips.page.marks!==r.strips.answer.marks) : !r.strips.question)',
        ),
        (
            '    el("usepage").hidden = el("usequestion").hidden = !s;',
            '    el("usepage").hidden = !s;\n    el("usequestion").hidden = !s || s.marks>256;',
        ),
    ):
        js = questions.splice(js, key, new)
    return js


def assets():
    js = script()
    leaf = (visual.HERE / "leaf.js").read_text()
    # Saved single-input signatures never imply that there was a question.
    leaf = questions.splice(
        leaf,
        ': L("Answer and evidence", "回答与依据");',
        ': action==="transcribe" ? L("A page and its marks","原页与字形") : L("Answer and evidence", "回答与依据");',
    )
    leaf = questions.splice(
        leaf, "Includes the page and question.", "Includes the material you supplied."
    )
    leaf = questions.splice(leaf, "本文件内含原页和问题", "本文件内含所用材料")
    return {"/lens.js": js, "/leaf.js": leaf}


def application(desk, port):
    app = across.application(desk, port)
    values = assets()
    css = (visual.HERE / "marks.css").read_text()

    @web.middleware
    async def controls(req, handler):
        res = await handler(req)
        if res.status != 200 or req.path not in {*values, "/lens.css"}:
            return res
        return web.Response(
            text=values.get(req.path, res.text + "\n" + css),
            headers=server.HEAD,
            content_type=res.content_type,
            charset="utf-8",
        )

    app.middlewares.insert(1, controls)
    return app


async def serve(port, first, open_browser):
    runner = web.AppRunner(
        application(Desk(first=first), port),
        access_log=None,
        auto_decompress=False,
        shutdown_timeout=15,
    )
    await runner.setup()
    try:
        await web.TCPSite(runner, visual.HOST, port).start()
        print("EquiSymbol · Visual reader. Press Ctrl+C to close.", flush=True)
        visual.boot.show(port, open_browser)
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["glyphs"]:
        from .read_cells import convert

        return convert(args[1:])
    p = argparse.ArgumentParser(
        description=__doc__, epilog="Use equisymbol glyphs --help to read into files."
    )
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--port", type=int, default=visual.PORT)
    p.add_argument(
        "--check",
        action="store_true",
        help="Inspect the local reader list without starting a server.",
    )
    p.add_argument(
        "--start",
        default="unified",
        choices=(
            "unified",
            KEY,
            "across",
            "linked",
            "glance",
            "quotation",
            "history",
            "values",
            "printed",
        ),
    )
    a = p.parse_args(args)
    if not 1024 <= a.port <= 65535:
        p.error("Choose a port between 1024 and 65535.")
    try:
        if a.check:
            desk = Desk(first=a.start)
            application(desk, a.port)
            print("Available local actions", ", ".join(desk.about()["lens"]["readers"]))
        else:
            asyncio.run(serve(a.port, a.start, not a.no_browser))
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError) as err:
        print(err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
