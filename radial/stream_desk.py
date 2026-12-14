"""Local visual workbench. Requests contain all user state and leave no server-side history."""

from __future__ import annotations
import argparse
from base64 import b64encode, b64decode
from dataclasses import asdict, replace
import hashlib
from http.server import ThreadingHTTPServer
from pathlib import Path
import time
from urllib.parse import urlsplit

import cv2
import orjson
from PIL import UnidentifiedImageError
import torch

from .stream_book_camera import Plate
from .stream_codec import READ
from .stream_engine import HERE
from .stream_drawing import Memory
from .stream_exchange import loads, dumps
from .stream_folio import Folio, Glyph, png
from .stream_illustrator import Illustrator
from .stream_studio import Studio, StudioHandler, pack_page, MAX_BODY, unpack_value, SITE
from .stream_tape import Tape
from .stream_unified import Model
from .stream_vision import image_from

PIN = "91abe75244f636ac4a00fb33b2d82d43582efc7c8e2e7c288cec99d8adbf7ddc"
DEFAULT = HERE / "evidence/stream-v1/desk/model.json"
FOLDER = Path(__file__).parent / "desk"
UI = {
    "/": ("text/html; charset=utf-8", FOLDER / "index.html"),
    "/desk.css": ("text/css; charset=utf-8", FOLDER / "desk.css"),
    "/desk.js": ("text/javascript; charset=utf-8", FOLDER / "desk.js"),
    "/dictionary": ("text/html; charset=utf-8", FOLDER / "dictionary.html"),
    "/dictionary.js": ("text/javascript; charset=utf-8", FOLDER / "dictionary.js"),
    "/dictionary.css": ("text/css; charset=utf-8", FOLDER / "dictionary.css"),
    "/write": ("text/html; charset=utf-8", FOLDER / "write.html"),
    "/write.js": ("text/javascript; charset=utf-8", FOLDER / "write.js"),
    "/write.css": ("text/css; charset=utf-8", FOLDER / "write.css"),
    "/canvas": ("text/html; charset=utf-8", FOLDER / "canvas.html"),
    "/canvas.js": ("text/javascript; charset=utf-8", FOLDER / "canvas.js"),
    "/canvas.css": ("text/css; charset=utf-8", FOLDER / "canvas.css"),
    "/read": ("text/html; charset=utf-8", FOLDER / "reading.html"),
    "/reading.js": ("text/javascript; charset=utf-8", FOLDER / "reading.js"),
    "/reading.css": ("text/css; charset=utf-8", FOLDER / "reading.css"),
    "/pages": ("text/html; charset=utf-8", FOLDER / "pages.html"),
    "/pages.css": ("text/css; charset=utf-8", FOLDER / "pages.css"),
    "/pages.js": ("text/javascript; charset=utf-8", FOLDER / "pages.js"),
    "/tools": ("text/html; charset=utf-8", SITE / "index.html"),
}
PRIVATE_SAMPLES = (
    "1575168096098a1363f27e229fa3ef00230fc1ac0e027800077d161a76838168",
    "30117722a5677850119ae20710f86c1ec47b74bf6f5b9360a4ea39ff647a4ef7",
)
MAX_AREA = 16_000_000
OUT = 13_500_000


def b64(data):
    return b64encode(data).decode("ascii")


def decode(raw):
    if not isinstance(raw, str) or len(raw) > MAX_BODY:
        raise ValueError("Malformed binary value")
    return b64decode(raw, validate=True)


def require_int(v, lo, hi):
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValueError(f"Expected an integer between {lo} and {hi}")
    return v


def bounded(f):
    if len(f) > 16368 or sum(g.width * g.height for g in f.cells) > MAX_AREA:
        raise ValueError("Split the image or glyph stream")
    return f


def packet(joint, visual, *, detail=True, features=None):
    """A replayable file plus a small visual preview. Only exact spellings yield text."""
    f = bounded(visual)
    capture = None
    if features is not None:
        capture = features.convey(f)
        f = capture.restored
    tape = joint.encode(f)
    read = joint.read(tape)
    payload = dumps(tape)
    original = read.cells
    if original.strip_labels() != f.strip_labels():
        raise RuntimeError("Lost a glyph")
    if len(payload) > OUT:
        raise ValueError("Use a smaller scan or the Python API")
    rows = []
    budget = 0
    shown = 0
    for cell, metadata in zip(original.cells, f.cells, strict=True):
        new = cell.text is None
        item = dict(text=cell.text)
        if detail:
            item.update(
                box=metadata.box,
                suggested=metadata.suggested,
                method=metadata.method,
                line=metadata.line,
                score=metadata.confidence,
            )
        if new:
            budget += cell.width * cell.height
            if budget <= 1_000_000 and shown < 512:
                shown += 1
                item.update(src=b64(png(cell.original())))
            elif shown < 128:
                shown += 1
                item.update(src=b64(png(cell.visual(60))), thumbnail=True)
            item.update(size=[cell.width, cell.height], digest=cell.digest)
        rows.append(item)
    n = min(384, len(f))
    # Preview the output from the recovered pixels, without retyping it in a browser font.
    strip = original.take(range(n)).canvas(columns=16, side=44) if n else None
    result = dict(
        items=rows,
        cells=len(f),
        known=len(f) - len(read.objects),
        objects=read.objects,
        unique=len(tape.bank),
        addresses=read.addresses,
        word_bytes=joint.code.stride,
        fingerprint=original.fingerprint,
        text=original.project(),
        eqg=b64(payload),
        sampled=n,
        preview=b64(png(strip)) if n else None,
    )
    if capture is not None:
        from .stream_desk_features import expose
        expose(result, capture)
    return result


def projected(lens, original, *, pure=False, all_letters=False):
    info = lens.inspect(original)
    if pure or all_letters:
        printed = lens.eyes.display(lens.joint, info.visual, pure=pure, all_letters=all_letters)
        info = lens.inspect(bounded(printed))
    return info


def read_outline(lens, raw):
    """Use the exact alphabet only on its own printed cells."""
    from .stream_folio import NotFolio

    if isinstance(raw, str):
        if all(c in lens.joint.alphabet.spelling.tiles.table for c in raw):
            return raw, None
        # Bound the number of enlarged cells before allocating the projection.
        if (
            1024 * len(raw) + 3072 * sum(c not in lens.joint.alphabet.spelling.tiles.table for c in raw)
            > MAX_AREA
        ):
            return raw, None
    elif isinstance(raw, bytes) and raw.startswith(b"\x89PNG"):
        try:
            raw = bounded(Folio.read(raw))
        except NotFolio:
            from .stream_unframed import detect

            row = detect(lens.eyes, raw)
            if row is None:
                return raw, None
            raw = row.folio
    elif not isinstance(raw, (Tape, Folio)):
        return raw, None
    f = projected(lens, raw)
    if not f.projection.hits:
        return raw, None
    return bounded(f.reading), f


def attach_readings(wire, view):
    wire["outlines"] = {
        "reading": view.reading.project(),
        "cells": len(view.projection.hits),
        "unambiguous": sum(1 for _, v in view.projection.hits if len(v) == 1),
        "candidates": view.projection.hits,
        "letters": view.lexical.surface_hash,
    }
    return wire


def mark(agent, value):
    if isinstance(value, dict) and set(value) == {"eqg"}:
        return loads(decode(value["eqg"]), agent.joint, pixels=MAX_AREA)
    if isinstance(value, dict) and set(value) == {"glyph"}:
        img = image_from(decode(value["glyph"]))
        if img.width * img.height > MAX_AREA:
            raise ValueError("Large glyph")
        return Folio((Glyph.from_image(img),))
    if not isinstance(value, dict) or set(value) not in ({"text"}, {"image"}):
        raise ValueError("Expected text, scan or a portable glyph stream")
    result = unpack_value(value)
    if isinstance(result, str) and len(result) > 16368:
        raise ValueError("Use less than 16,369 characters")
    return result


def alter(agent, obj):
    """Accept positions and real content only. Never accept proposed character labels."""
    current = mark(agent, obj["input"])
    if not isinstance(current, Tape):
        raise ValueError("Supply the actual mixed file to edit it")
    f = agent.joint.read(current).cells
    op = obj["op"]
    i = require_int(obj.get("index"), 0, len(f) if op == "insert" else len(f) - 1)
    ids = list(range(len(f)))
    if op == "remove":
        ids.pop(i)
    elif op == "repeat":
        ids.insert(i, i)
    elif op == "swap":
        j = require_int(obj.get("second"), 0, len(f) - 1)
        ids[i], ids[j] = ids[j], ids[i]
    elif op in ("insert", "replace"):
        extra = agent.camera(mark(agent, obj["addition"])).folio
        if not extra:
            raise ValueError("Missing new glyph")
        return bounded(Folio((*f.cells[:i], *extra.cells, *f.cells[i + (op == "replace") :])))
    else:
        raise ValueError("Unknown intervention")
    return bounded(f.take(ids))


def tick(channel, send, native):
    """An incremental readback from the real address stream. Discard incomplete
    UTF-8 only for the transient preview. The final wire carries every byte."""
    raw = bytearray()
    visiting = False
    count = 0

    def notify(step):
        nonlocal visiting, count
        value = step.token if native else step.action
        count += 1
        if value < len(channel.alphabet.words):
            raw.extend(channel.alphabet.words[value])
        elif native and value == READ:
            visiting = True
            raw.clear()
        if count % 3 == 1 or value >= len(channel.alphabet.words):
            send(
                dict(
                    event="piece",
                    length=count,
                    text=raw.decode("utf8", errors="ignore"),
                    lookup=visiting,
                )
            )
        if visiting and value >= len(channel.alphabet.words) and value != READ:
            visiting = False
            raw.clear()

    return notify


def replace_column(bound, cells):
    """Freeze the optical keys of a real photographed column and change only its visual values.

    Both the lookup and the lossless output dereference the changed bank. No user
    image inherits a location, a spelling or evidence credit from the original.
    """
    old = bound.memory
    if old is None or len(cells) != len(old.source):
        raise ValueError("Keep the number of glyphs in the photograph")
    new = Memory(cells.strip_labels(), old.indices, old.raw[2:, 2:], order=old.order)
    if not torch.equal(new.raw, old.raw):
        raise RuntimeError("Unexpected change in the optical keys")
    return replace(bound, memory=new)


def picture_trace(answer, edited):
    record = answer.receipt()
    if edited is None:
        return record
    original = answer.page.folio
    record["intervention"] = dict(
        keys_from=original.fingerprint,
        values_from=edited.fingerprint,
        changed=[
            i
            for i, (o, e) in enumerate(zip(original.cells, edited.cells, strict=True))
            if o.digest != e.digest
        ],
    )
    for entry in record["evidence"]:
        j = entry["index"]
        if entry["pixels"] != edited.cells[j].digest:
            raise RuntimeError("Output outside the edited bank")
        if j in record["intervention"]["changed"]:
            entry["box"] = None
            entry["origin"] = "edit"
    return record


def mixed(answerer, q, value, options, joint, send, *, reference=False, features=None):
    """Use the real visual logits and expose the physical outcomes, including repeats."""
    from .stream_mixed_writer import Offset

    options_edit = options.get("bias")
    if options_edit is not None and (
        not isinstance(options_edit, dict) or set(options_edit) != {"occurrence", "nats", "step"}
    ):
        raise ValueError("Expected one occurrence, a log weight change and a step")
    edit = Offset(**options_edit) if options_edit else None
    limit = 256 if reference else require_int(options.get("limit", 64), 1, 512)
    if edit and edit.step is not None and edit.step >= limit:
        raise ValueError("The edited step is beyond this budget")

    def stream(step, cell):
        if cell is not None:
            send(
                dict(
                    event="illustration",
                    length=step.index + 1,
                    digest=cell.digest,
                    gate=step.probability_image,
                )
            )

    if reference:
        from .stream_reference import report as audit

        if value is not None:
            raise ValueError("This reader uses the consulted page, not an edited chart")
        extra = {}
        if options.get("drawings") is not None:
            from .stream_subject_desk import Reader as Specific, Drawings

            from .stream_guided_desk import Reader as Guided

            if not isinstance(answerer, (Specific, Guided)):
                raise ValueError("Select an illustrated editor with a drawing layer")
            extra["drawings"] = Drawings.parse(answerer.agent, options["drawings"])
        answer = answerer.answer(q, edit=edit, notify=stream, **extra)
        info = audit(answer, detail=True)
        written = answer.answer
        if edit:
            info["intervention"] = dict(
                bias=options_edit,
                affected_steps=[
                    r.index for r in written.steps if edit.step is None or edit.step == r.index
                ],
            )
        page = answer.visit.page
        drawings = getattr(answer, "drawings", None)
        return dict(
            **({"article": packet(joint, drawings, features=features)} if drawings else {}),
            generator=info["generator"],
            raw=written.result.raw,
            reading=answer.projection,
            choice=options["route"],
            status=written.result.stop,
            thumbs=[b64(png(g.visual(52))) for g in written.bank.cells],
            output=packet(joint, answer.visual, features=features),
            citations=pack_page(answerer.agent.model.shelf, page) if page is not None else None,
            trace=info,
        )

    extra = {}
    if options.get("route") == "glyph-chat":
        can_read = options.get("references", True)
        if not isinstance(can_read, bool):
            raise ValueError("Invalid library switch")
        extra["can_read"] = can_read
    ans = answerer.answer(q, override=value, limit=limit, edit=edit, notify=stream, **extra)
    report = ans.receipt(full=True)
    report.update(valid_utf8=ans.result.valid_utf8)
    if edit or value is not None:
        report["intervention"] = dict(
            bias=options_edit,
            drawn_from=value.fingerprint if value is not None else None,
            affected_steps=[]
            if not edit
            else [r.index for r in ans.steps if edit.step is None or edit.step == r.index],
        )
    companion = {}
    if options.get("route") == "glyph-chat":
        page = ans.visit.page if ans.visit else None
        companion["citations"] = pack_page(answerer.agent.model.shelf, page) if page else None
        if ans.route == "library":
            # This is precisely what the writer read. Reopen it as the
            # next source, including every caption and original picture.
            companion["article"] = packet(joint, ans.article, features=features)
        report["writer_parameters"] = answerer.sizes
    return dict(
        **companion,
        generator=report["generator"],
        raw=ans.result.raw,
        reading=ans.projection,
        choice=options["route"],
        status=ans.result.stop,
        thumbs=[b64(png(g.visual(52))) for g in ans.source.cells],
        output=packet(joint, ans.visual, features=features),
        trace=report,
    )


class Desk(Studio):
    def __init__(
        self,
        agent,
        card,
        *,
        books=True,
        plates=False,
        context=None,
        inscriptions=None,
        atlas=None,
        pages=None,
        outlines=None,
        keep_ink=None,
        writers=None,
        sight=None,
        extensions=None,
        features=None,
    ):
        super().__init__(agent.model, card)
        self.agent = agent
        self.pens = {k: Illustrator.attach(agent, head=k) for k in ("full", "search")} if books else {}
        self.samples = {}
        self.context = context
        self.inscriptions = inscriptions
        self.outlines = outlines
        self.keep_ink = keep_ink
        self.atlas = atlas
        self.pages = pages
        self.manuscript = None
        self.page_features = None
        self.search = None
        self.signs = None
        self.choices = {}
        self.passage = None
        self.dictionary = None
        self.leaves = {}
        self.writers = writers or {}
        self.sight = sight
        self.features = features
        self.extensions = extensions or {}
        self.optical_decoders = dict.fromkeys(self.extensions.get("visible_marks", ()))
        if self.extensions:
            self.signature = hashlib.sha256(
                orjson.dumps([self.signature, self.extensions], option=orjson.OPT_SORT_KEYS)
            ).hexdigest()
        if plates:
            for n, sha in enumerate(PRIVATE_SAMPLES):
                file = HERE / ".local/stream-v1/book-plates/inputs" / (sha + ".png")
                raw = file.read_bytes()
                if hashlib.sha256(raw).hexdigest() != sha:
                    raise ValueError("Changed local plate")
                self.samples[f"/plates/{n+1}"] = raw

    def status(self):
        stock = super().status()
        agent = self.agent
        # Quantized weights are buffers, so counting parameters on their
        # torch wrapper alone would understate the logical model size.
        stock["language"] = self.card.get("components", {}).get("language", stock["language"])
        stock["desk"] = dict(
            books=bool(self.pens),
            samples=list(self.samples),
            context=self.context is not None,
            atlas=self.atlas is not None,
            pages=self.pages is not None,
            outlines=self.outlines is not None,
            keep_ink=self.keep_ink.threshold if self.keep_ink else None,
            writers=list(self.writers),
            sight=self.sight is not None,
            features=self.features is not None,
            extensions=self.extensions,
            basis=agent.basis,
            partner=None
            if agent.partner is None or not getattr(agent.partner, "visual_parameters", 1)
            else dict(
                model="Qwen3-VL-2B-Instruct",
                parameters=sum(p.numel() for p in agent.partner.net.parameters()),
            ),
            selectors={
                name: sum(p.numel() for p in pen.pointer.net.parameters())
                for name, pen in self.pens.items()
            },
            ink=182583 if self.pens else 0,
            vocabulary=agent.joint.vocab,
        )
        return stock

    def inspect_stream(self, query, edited=None):
        c = query.seen
        a = packet(self.agent.joint, c.folio if edited is None else edited)
        if edited is not None:
            a["intervention"] = dict(original=c.folio.fingerprint)
        a.update(
            estimate=c.view.text,
            kind=c.kind,
            book=c.audit() if isinstance(c, Plate) else None,
            wire=query.carriers[0],
            sign=asdict(c.view.sign) if getattr(c.view, "sign", None) else None,
        )
        if edited is None and self.pages is not None:
            from .stream_facsimile import untouched

            with self.agent.guard:
                plate = self.pages.diagram(self.agent.joint, c, packet)
                if plate is not None:
                    a["facsimile"] = plate
                first = untouched(self.agent.joint, c, packet)
                if first is not None:
                    a["source_ink"] = first
        # Context ranks have no path back into the model's request or the
        # picture data. They are an optional reading of an incomplete text.
        if (
            self.inscriptions is not None
            and 0 < a["unique"] <= 32
            and a["known"]
            and a["cells"] <= 2048
            and not isinstance(c, Plate)
            and edited is None
            and a["text"].count("\n") + a["text"].count("\r") < 1024
        ):
            from .stream_sign_readings import read_signs

            guesses = read_signs(self.inscriptions, self.agent.joint, c.folio)
            for g in guesses:
                if g["answers"]:
                    words = "".join(z["letter"] for z in g["answers"])
                    layer = self.agent.joint.alphabet.spelling.render(words.encode("utf8"))
                    g["choices"] = packet(self.agent.joint, layer, detail=False)["eqg"]
            a["inscriptions"] = [g for g in guesses if g["answers"]]
        return a

    def complete(self, response, name):
        page = response.visit.page if response.visit else None
        return dict(
            generator=response.generator,
            raw=response.output.text,
            status=response.output.stop,
            reading=response.projection,
            choice=name,
            output=packet(self.agent.joint, response.visual, features=self.features),
            citations=pack_page(self.model.shelf, page) if page is not None else None,
            trace=response.receipt(trace=True),
        )

    def generate(self, q, obj, send, edited=None):
        a = self.agent
        route = obj.get("route", "native")
        if obj.get("visible") is not None:
            from .stream_visible_desk import run

            return run(self, q, obj, send)
        if route in self.writers:
            return mixed(
                self.writers[route], q, edited, obj, a.joint, send, reference=route == "reference", features=self.features
            )
        if route in self.pens:
            if q.question is None:
                raise ValueError("Ask a question about the page")
            reader = self.pens[route]
            p = reader.bind(q.seen) if isinstance(q.seen, Plate) else None
            if p is None or p.memory is None:
                raise ValueError("No supported form column on this page")
            if edited is not None:
                p = replace_column(p, edited)
            r = p.ask(q.question.folio)
            return dict(
                generator="EquiSymbol · " + route,
                raw=None,
                reading=r.projection,
                status=r.status,
                trace=picture_trace(r, edited),
                choice=route,
                output=packet(a.joint, r.visual, features=self.features),
            )
        if route == "context" and self.context is not None:
            reader, weights = self.context
            result = reader.read(q.seen.folio, weights)
            return dict(
                generator="EquiSymbol · context",
                raw=result.proposed,
                reading=result.proposed,
                status="hypothesis",
                choice=route,
                output=packet(a.joint, result.visual, features=self.features),
                trace=dict(
                    index=result.index,
                    chosen=result.character,
                    weights=weights,
                    alternatives=result.alternatives,
                    factors=asdict(result.factors),
                    search_bound=result.factors.certificate()
                    if hasattr(result.factors, "certificate")
                    else None,
                ),
            )
        limit = require_int(obj.get("limit", 128), 1, 512)
        can_read = obj.get("references", True)
        temp = obj.get("temperature", 0.0)
        if not isinstance(can_read, bool) or type(temp) not in (int, float) or not 0 <= temp <= 1.2:
            raise ValueError("Invalid decoding settings")
        if route == "native":
            notify = tick(a.channel, send, True)
            r = a.native(q, limit=limit, can_read=can_read, notify=notify, temperature=temp)
        elif (route in ("assisted", "partner") and a.partner is not None
              and getattr(a.partner, "visual_parameters", 1)):
            notify = tick(a.partner.channel, send, False)
            r = a.assisted(
                q,
                stock=route == "partner",
                limit=limit,
                can_read=can_read,
                notify=notify,
                temperature=temp,
            )
        else:
            raise ValueError("Unavailable reader")
        return self.complete(r, route)

    def handle(self, obj, send):
        if 'author' in obj:
            from .stream_quotation_choice import serve

            return serve(self, obj, send)
        t = time.perf_counter()
        work = obj["op"]
        a = self.agent
        if work == "written":
            from .stream_written_desk import handle as written

            with self.agent.guard:
                send(written(self, obj))
            return
        if work == "canvas":
            from .stream_canvas_desk import handle as canvas

            with self.agent.guard:
                send(canvas(self, obj))
            return
        if work == "reading-layer":
            from .stream_reading_desk import run as read_layer

            return read_layer(self, obj, send)
        if work in ("open-ink-sheet", "make-ink-sheet"):
            from .stream_ink_sheet import sheet, unpack

            if work == "open-ink-sheet":
                # The browser never receives markup from an imported file.
                stream = bounded(unpack(decode(obj["page"])))
                send(dict(event="surface", data=packet(a.joint, stream)))
            else:
                stream = bounded(a.joint.read(loads(decode(obj["eqg"]), a.joint)).cells)
                send(dict(event="ink-sheet", visual=stream.fingerprint,
                          page=sheet(stream).decode("utf-8")))
            return
        if work == "dictionary":
            from .stream_dictionary_desk import request

            send(request(self, obj))
            return
        if work == "example-bank":
            from .stream_drawing_desk import examples

            send(examples(self, obj))
            return
        if work in ("take-sign", "find-sign"):
            from .stream_search_desk import request

            send(request(self, obj))
            return
        if work in ("layout", "leaf", "peek-leaf", "ink-paper"):
            from .stream_page_desk import request

            send(request(self, obj))
            return
        if work == "volume":
            from .stream_book_input import browse

            send(
                browse(
                    a.joint,
                    decode(obj["epub"]),
                    term=obj.get("term", ""),
                    pictures=obj.get("pictures"),
                    start=obj.get("start", 0),
                )
            )
            return
        if work in ("spellings", "unpack"):
            # Only an explicit .eqh import can supply prior choices.
            if self.outlines is None:
                raise ValueError("Install the matching font inventory first")
            from .stream_aliases import export, restore

            if work == "spellings":
                inp = mark(a, obj["input"])
                if not isinstance(inp, Tape):
                    raise ValueError("Choose a visual stream")
                original = a.joint.read(inp).cells
                if sum(max(4096, g.width * g.height) for g in original.cells) > MAX_AREA:
                    raise ValueError("Use a shorter frame")
                item = export(self.outlines, original)
                payload = item.archive()
                if len(payload) > OUT:
                    raise ValueError("Use the Python interface for large files")
                send(dict(event="rank", info=item.stats(), eqh=b64(payload)))
            else:
                item = restore(self.outlines, decode(obj["eqh"]))
                bounded(item.original)
                bounded(item.displayed.visual)
                raw, marked = item.displayed.archive(), dumps(item.lexical)
                if max(len(raw), len(marked)) > OUT:
                    raise ValueError("Use the Python interface for large files")
                send(dict(event="rank", info=item.stats(), eqg=b64(raw), spelling=b64(marked)))
            return
        if work == "outlines":
            if self.outlines is None:
                raise ValueError("No outline inventory attached")
            source = mark(a, obj["input"])
            mode = obj.get("view", "expanded")
            if not isinstance(source, Tape) or mode not in ("isolated", "expanded", "reading"):
                raise ValueError("Supply the original glyph file and select a view")
            stream = a.joint.read(source).cells
            if mode != "reading":
                if sum(max(4096, g.height * g.width) for g in stream.cells) > MAX_AREA:
                    raise ValueError("Use a shorter stream for the isolated view")
                stream = self.outlines.eyes.display(
                    a.joint, stream, pure=mode == "isolated", all_letters=mode == "isolated"
                )
            view = projected(self.outlines, bounded(stream))
            rendered = view.reading if mode == "reading" else view.visual
            send(dict(event="surface", data=attach_readings(packet(a.joint, rendered), view)))
            return
        if work == "file":
            tape = mark(a, obj["input"])
            if not isinstance(tape, Tape):
                raise ValueError("Mixed file required")
            folio = a.joint.read(tape).cells
            pages = list(map(b64, folio.pages(columns=16)))
            if sum(map(len, pages)) > 2 * MAX_BODY:
                raise ValueError("Export large files with the Python API")
            send(dict(event="pages", pages=pages))
            return
        if work == "pictures":
            tape = mark(a, obj["input"])
            if not isinstance(tape, Tape):
                raise ValueError("Mixed file required")
            surface = a.joint.read(tape).cells
            cells = tuple(i for i, g in enumerate(surface.cells) if g.text is None)
            if not cells:
                raise ValueError("No image positions")
            send(dict(event="surface", data=packet(a.joint, surface.take(cells))))
            return
        if work == "feature":
            from .stream_desk_features import observation
            if set(obj) - {"op","bundle","eqv","digest","character"}:
                raise ValueError("Use one visual feature packet")
            source, report = observation(self.features, decode(obj["eqv"]),
                digest=obj.get("digest"), intervention="character" in obj, value=obj.get("character"))
            # Never convert the suggested reading to input text on behalf of a file.
            send(dict(event="feature", feature=report, value=packet(a.joint,source)))
            return
        if work == "cell":
            tape = mark(a, obj["input"])
            if not isinstance(tape, Tape):
                raise ValueError("Mixed file required")
            folio = a.joint.read(tape).cells
            i = require_int(obj.get("index"), 0, len(folio) - 1)
            cell = folio.cells[i]
            feature = None
            if self.features is not None or "eqv" in obj:
                from .stream_desk_features import at, observation
                raw = decode(obj["eqv"]) if "eqv" in obj else at(self.features, cell)
                if raw is not None:
                    _, feature = observation(self.features, raw, digest=cell.digest)
            send(
                dict(
                    event="cell",
                    feature=feature,
                    index=i,
                    data=b64(png(cell.original())),
                    sha=cell.digest,
                    value=packet(a.joint, folio.take([i])),
                )
            )
            return
        if work in ("insert", "replace", "repeat", "remove", "swap"):
            edited = alter(a, obj)
            send(dict(event="surface", data=packet(a.joint, edited)))
            return
        if work not in ("inspect", "generate"):
            raise ValueError("Unknown operation")
        if obj.get("route") == "passage":
            from .stream_interval_desk import run
            return run(self, obj, send)
        if obj.get("drawings") is not None and (
            work != "generate" or obj.get("route") != "reference" or
            self.signs is not None or obj.get("visible") is not None
        ):
            raise ValueError("Select a reader with an editable entry")
        raw = mark(a, obj["input"])
        source_original = raw
        other = mark(a, obj["question"]) if obj.get("question") is not None else None
        readback = None
        apply_ink = obj.get("project_outlines", self.outlines is not None)
        if not isinstance(apply_ink, bool) or (apply_ink and self.outlines is None):
            raise ValueError("Invalid font projection")
        if apply_ink:
            raw, readback = read_outline(self.outlines, raw)
            if other is not None:
                other, _ = read_outline(self.outlines, other)
        policy = obj.get(
            "capture",
            "auto"
            if self.sight is not None
            and (
                obj.get("route") in self.writers
                or ("script" in self.extensions and obj.get("route") in ("native", "assisted"))
            )
            else "raw",
        )
        exposure = None
        if policy == "raw":
            q = a.see(raw, other, history=obj.get("history", []))
        elif policy in ("auto", "print") and self.sight is not None and obj.get("route") != "partner":
            exposure = self.sight.see(
                raw, other, history=obj.get("history", []), project=policy == "print"
            )
            q = exposure.query
        else:
            raise ValueError("Unavailable camera mode")
        decisions = ()
        conserve = obj.get("keep_ink", self.keep_ink is not None)
        if not isinstance(conserve, bool) or (conserve and self.keep_ink is None):
            raise ValueError("Unavailable sign policy")
        if conserve:
            q, decisions = self.keep_ink.apply(q)
        edited = None
        if obj.get("values") is not None:
            if not isinstance(q.seen, Plate) or (
                work == "generate"
                and obj.get("route") not in self.pens
                and obj.get("route") not in self.writers
            ):
                raise ValueError("Use the chart reader with the original photograph")
            override = mark(a, obj["values"])
            if not isinstance(override, Tape):
                raise ValueError("Mixed file required")
            edited = a.joint.read(override).cells
            if len(edited) != len(q.seen.folio):
                raise ValueError("Incorrect size for this column")
        intercept = question_layer = None
        if self.features is not None:
            with a.guard:
                q, intercept, question_layer = self.features.request(q)
                if edited is not None:
                    intercept = self.features.convey(edited)
                    edited = intercept.restored
        if self.signs is not None and self.signs.readers:
            from .stream_drawing_desk import consult, open_surface, compose

            link = consult(self, obj, source_original, q)
            if link is not None:
                info = open_surface(self, link[1])
                s = time.perf_counter()
                send(dict(event="surface", data=info, capture=s - t))
                if work == "generate":
                    if obj.get("visible") is not None:
                        from .stream_visible_desk import drawing_reply

                        result = drawing_reply(self, link, q, obj, send)
                    else:
                        result = compose(self, link, q, obj, send)
                    z = time.perf_counter()
                    send(dict(event="result", **result, capture=s - t, seconds=z - s, total=z - t))
                return
        info = self.inspect_stream(q, edited)
        if decisions:
            info["sign_policy"] = [asdict(e) for e in decisions]
        if readback is not None:
            info.update(attach_readings(packet(a.joint, readback.visual), readback))
        if intercept is not None:
            from .stream_desk_features import expose
            if intercept.restored.fingerprint != info["fingerprint"]:
                # The outline reader may have resolved the original pictures into a different spelling.
                info["encoded_features"]=intercept.receipt()
                intercept=self.features.convey(readback.visual)
            expose(info, intercept)
            if question_layer is not None:
                info["question_features"]=question_layer.receipt()
        if exposure is not None:
            info["sight"] = exposure.audit()
            if exposure.lines[0] is not None:
                info["untouched"] = packet(a.joint, exposure.original.seen.folio)["eqg"]
        s = time.perf_counter()
        send(dict(event="surface", data=info, capture=s - t))
        if work == "generate":
            result = self.generate(q, obj, send, edited)
            if apply_ink and result["output"].get("items"):
                out = result["output"]
                allowed = a.joint.alphabet.spelling.tiles.table
                if any(r["text"] is not None and r["text"] not in allowed for r in out["items"]):
                    initial = a.joint.read(loads(decode(out["eqg"]), a.joint)).cells
                    ink = self.outlines.eyes.display(a.joint, initial)
                    if ink.fingerprint != initial.fingerprint:
                        shown = projected(self.outlines, ink)
                        result["canonical_output"] = out["fingerprint"]
                        result["output"] = attach_readings(packet(a.joint, ink, features=self.features), shown)
            z = time.perf_counter()
            send(dict(event="result", **result, capture=s - t, seconds=z - s, total=z - t))


class Handler(StudioHandler):
    def do_GET(self):
        p = urlsplit(self.path).path
        if not self.allowed():
            return self.response({"error": "Loopback only"}, 403)
        if p == "/ink":
            # This one signed page contains no scripts, dynamic content or external resources.
            payload = (HERE / "evidence/stream-v1/visible-law/sheets/ink-only.html").read_bytes()
            if hashlib.sha256(payload).hexdigest() != "4eb8159b28507cfc9fed69b3dbac6c3c021df183c9f9b0c06f94d88b779a6605":
                return self.response({"error": "Changed example"}, 409)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; img-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
            return
        if p in UI:
            mime, file = UI[p]
            payload = file.read_bytes()
        elif p in self.server.app.leaves:
            payload = self.server.app.leaves[p]
            mime = "image/png"
        elif p in self.server.app.samples:
            payload = self.server.app.samples[p]
            mime = "image/png"
        else:
            return super().do_GET()
        self.headers_for(mime, 200, len(payload))
        self.wfile.write(payload)

    def do_POST(self):
        if self.path != "/api/glyph":
            return super().do_POST()
        if not self.allowed():
            return self.response({"error": "Loopback only"}, 403)
        if self.headers.get_content_type() != "application/json" or self.headers.get(
            "Transfer-Encoding"
        ):
            return self.response({"error": "Expected JSON"}, 415)
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = 0
        if not 1 <= n <= MAX_BODY:
            return self.response({"error": "Use a smaller input"}, 413)
        app = self.server.app
        if not app.busy.acquire(blocking=False):
            return self.response({"error": "The model is busy"}, 409)
        try:
            self.connection.settimeout(60)
            self.headers_for("application/x-ndjson; charset=utf-8")
            obj = orjson.loads(self.rfile.read(n))
            if not isinstance(obj, dict):
                raise ValueError("Invalid request")
            if obj.get("bundle", app.signature) != app.signature:
                raise ValueError("Model changed. Reload this tab.")
            app.handle(obj, self.event)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except Exception as exc:
            msg = (
                str(exc)[:200]
                if isinstance(exc, (ValueError, UnidentifiedImageError))
                else "Model operation failed"
            )
            self.event(dict(event="error", error=msg))
        finally:
            app.busy.release()


class Loopback(ThreadingHTTPServer):
    def __init__(self, app, port):
        self.app = app
        super().__init__(("127.0.0.1", port), Handler)


def main():
    cli = argparse.ArgumentParser(description="Local EquiSymbol glyph desk")
    cli.add_argument("--port", type=int, default=8180)
    cli.add_argument("--card", type=Path, default=DEFAULT)
    cli.add_argument("--sha", default=PIN)
    cli.add_argument("--local-plates", action="store_true")
    cli.add_argument(
        "--outlines",
        action="store_true",
        help="Render and read exact fonts outside the compact alphabet",
    )
    cli.add_argument("--without-books", action="store_true")
    cli.add_argument("--dictionary", metavar="SHA", help="Experimental whole-page English heading reader")
    cli.add_argument(
        "--historical-pages",
        action="store_true",
        help="Automatically inspect vertical print, tablets and rubbings",
    )
    cli.add_argument("--partner", choices=["cuda", "cpu"])
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--feature-glyphs", action="store_true", help="Intercept reversible learned glyph activations on both channels")
    cli.add_argument("--glyph-reader", nargs=2, metavar=("FILE", "SHA"), help="Use a specific verified dense or packed handwriting profile for the visual channel")
    cli.add_argument("--reading-room", help="Serving only. SHA of the extended source manifest")
    cli.add_argument("--fast-field", action="store_true", help="Compile the equivalent local glyph projection for a verified reader")
    cli.add_argument("--basis", choices=["direct", "int8"], default="direct")
    cli.add_argument("--consult-editor", help="Offer the reader that chooses an editor after one lookup")
    cli.add_argument("--locate-subject", help="Offer one literal lookup from the question. Supply the evaluation digest")
    cli.add_argument("--compare-excerpts", help="Also offer the alternate source quotation reader")
    illustrated = cli.add_mutually_exclusive_group()
    illustrated.add_argument("--illustrated", help="Selected illustrated writer SHA")
    illustrated.add_argument("--excerpts", help="Terminal source quotation writer SHA")
    cli.add_argument("--mixed", help="Native picture word release SHA")
    cli.add_argument(
        "--affinity", action="store_true", help="Compare visual surfaces with the handwriting encoder"
    )
    cli.add_argument("--match-glyphs", action="store_true", help="Use the causal two-encoder comparison in the mixed writer")
    cli.add_argument("--find-glyphs", action="store_true", help="Locate repeated signs and allow empty returns on vertical pages")
    cli.add_argument("--stroke-vote", metavar="SHA", help="Offer stroke votes in the visual quotation reader")
    cli.add_argument("--quote", action="append", nargs=2, metavar=("READER","FIT"),
                     help="Offer an image, native, partner, glyphs or complete reader on the original cells")
    cli.add_argument("--reading-layer", help="Digest of the development choice for reading typed and photographed glyphs")
    cli.add_argument("--page-readings", help="SHA-256 of the independent Hán-Nôm reading check for /pages")
    cli.add_argument("--page-glyphs", action="store_true", help="Offer original neighboring pictures on vertical manuscript pages")
    cli.add_argument("--mixed-partner", help="Partner picture word release SHA")
    cli.add_argument("--glyph-chat", nargs=2, metavar=("WRITER","SHA"),
                     help="Enable an illustrated chat adapter with its terminal fit digest")
    cli.add_argument("--passage", nargs=2, metavar=("READER", "SHA"),
                     help="Select original rectangles from an attached passage")
    cli.add_argument("--visible-marks", action="store_true", help="Show the glyphs before code readback")
    index_model = cli.add_mutually_exclusive_group()
    cli.add_argument("--keep-unlisted", metavar="SHA", help="Attach the tested missing-sign decision to the local example reader")
    index_model.add_argument("--ink-index", metavar="SHA", help="Attach the visual article and example index")
    index_model.add_argument("--ink-examples-only", metavar="SHA", help="Attach a local vocabulary only")
    print_model = cli.add_mutually_exclusive_group()
    print_model.add_argument("--script", help="Fit SHA of the page-level automatic print detector")
    print_model.add_argument(
        "--inline", nargs="?", const="print", help="Printed page detector or a contrast release SHA"
    )
    cli.add_argument(
        "--keep-ink", action="store_true", help="Retain doubtful isolated sign readings as images"
    )
    cli.add_argument(
        "--inscriptions",
        action="store_true",
        help="Separate rankings for unlabelled signs in early Chinese",
    )
    cli.add_argument("--context", help="Contextual recognition fit SHA from this backbone")
    cli.add_argument("--locator", nargs=2, metavar=("FILE", "SHA"), help="Optional tablet sign detector")
    p = cli.parse_args()
    if not (1024 <= p.port <= 65535 and 1 <= p.threads <= 8):
        cli.error("Use a non-privileged port and 1 to 8 CPU threads")
    torch.set_num_threads(p.threads)
    cv2.setNumThreads(1)
    if p.historical_pages and (p.without_books or p.locator):
        cli.error("Historical pages share the book camera and already include a tablet detector")
    if p.affinity and not p.mixed:
        cli.error("Supply the --mixed release with --affinity")
    if p.match_glyphs and (p.affinity or not p.mixed):
        cli.error("Use --match-glyphs with --mixed and omit --affinity")
    if p.page_readings and not p.page_glyphs:
        cli.error("Use --page-readings with --page-glyphs")
    if p.find_glyphs and not p.page_glyphs:
        cli.error("Use --find-glyphs with --page-glyphs")
    if p.page_glyphs and not p.match_glyphs:
        cli.error("Use --page-glyphs with --mixed and --match-glyphs")
    opts = {"device": p.partner} if p.partner else None
    a, card = Model.load(
        p.card, expected=p.sha, basis=p.basis, books=not p.without_books, partner=opts, locator=p.locator
    )
    try:
        writers = {}
        extensions = {"ink_sheet": 1}
        features = None
        if p.fast_field and not p.glyph_reader:
            cli.error("--fast-field requires --glyph-reader")
        if p.glyph_reader:
            from .stream_portable_ink import load as load_profile
            features = load_profile(*p.glyph_reader, fast=p.fast_field)
            if p.fast_field:
                from .stream_fast_field import compiled

                extensions["fast_field"] = compiled()[1]
            extensions["features"] = p.glyph_reader[1]
        elif p.feature_glyphs:
            from .stream_desk_features import load as load_features, IDENTITY as feature_id
            features=load_features(HERE)
            extensions["features"]=feature_id
        pages = None
        if p.historical_pages:
            from .stream_facsimile import Pages

            pages = Pages.attach(a)
            extensions["pages"] = pages.bindings
        outlines = None
        if p.outlines:
            from .stream_visible import Visible, PIN as OUTLINES

            outlines = Visible.load(a.joint)
            extensions["outlines"] = OUTLINES
        keep_ink = None
        if p.keep_ink:
            from .stream_uncoded import KeepInk, PIN as SIGN_CUT

            keep_ink = KeepInk.attach(a, card)
            extensions["keep_ink"] = SIGN_CUT
        sight = None
        context = None
        if p.mixed:
            if p.match_glyphs:
                from .stream_routed_writer import RoutedWriter as Writer, ROUTER, STEM

                extensions.update(match_glyphs=ROUTER, handwriting_stem=STEM)
            elif p.basis == "int8":
                from .stream_compact_words import PackedAffinity, PackedWords

                Writer = PackedAffinity if p.affinity else PackedWords
            elif p.affinity:
                from .stream_affinity import AffinityWriter as Writer
            else:
                from .stream_mixed_writer import Writer
            writers["mixed"] = Writer.attach(a, card, p.mixed)
            extensions["mixed"] = p.mixed
            if p.affinity:
                from .stream_affinity import FIT_PIN

                extensions["affinity"] = FIT_PIN
        if p.compare_excerpts:
            if not p.illustrated or p.basis != "direct":
                cli.error("Use --compare-excerpts with the full precision illustrated reader")
            extensions["compare_excerpts"] = p.compare_excerpts
        if p.consult_editor:
            if not p.illustrated or p.basis != "direct":
                cli.error("Use --consult-editor with the full precision illustrated reader")
            extensions["consult_editor"] = p.consult_editor
        if p.locate_subject:
            if not p.illustrated or p.basis != "direct":
                cli.error("Use --locate-subject with the full precision illustrated reader")
            extensions["locate_subject"] = p.locate_subject
        if p.illustrated or p.excerpts:
            if p.excerpts:
                if p.basis != "direct":
                    cli.error("The source quotation writer requires the direct model")
                from .stream_excerpt_reader import attach as attach_illustrator

                writers["reference"] = attach_illustrator(a, card, p.excerpts)
                extensions["excerpts"] = p.excerpts
            else:
                if p.basis == "int8":
                    from .stream_compact_reference import CompactIllustrator as Author
                else:
                    from .stream_illustrated_writer import Illustrator as Author
                writers["reference"] = Author.attach(a, card, p.illustrated)
            if p.basis == "direct":
                from .stream_desk_precision import Checked

                writers["reference"].module = Checked(writers["reference"].module)
            extensions["reference"] = p.illustrated or p.excerpts
        if p.mixed_partner:
            from .stream_assisted_words import Writer as PartnerWriter

            writers["mixed-partner"] = PartnerWriter.attach(a, p.mixed_partner)
            extensions["mixed-partner"] = p.mixed_partner
        if p.glyph_chat:
            from .stream_dialogue_room import Room
            arm, pin = p.glyph_chat
            chat = Room.attach(a, arm, pin, device=p.partner or "cuda")
            writers["glyph-chat"] = chat
            extensions["glyph_chat"] = dict(arm=arm, weights=pin, parameters=chat.sizes,
                                            text_only=not bool(a.partner.visual_parameters))
        if p.visible_marks:
            modes = ["reference"] if "reference" in writers and p.basis == "direct" else []
            if p.glyph_chat and p.glyph_chat[0] in ("direct", "small"):
                modes.append("glyph-chat")
            if not modes:
                cli.error("Use --illustrated or --excerpts with full precision or --glyph-chat direct/small")
            extensions["visible_marks"] = modes
        inscriptions = None
        if p.inscriptions:
            from .stream_sign_readings import RecurrentSign, PIN as bronze_pin, WEIGHTS

            inscriptions = RecurrentSign.load(WEIGHTS, bronze_pin)
            extensions["inscriptions"] = bronze_pin
        if p.script:
            from .stream_script_switch import Switch
            from .stream_sight import Sight

            sight = Sight(a, Switch.attach(a, root=HERE, expected=p.script))
            extensions["script"] = p.script
        elif p.inline:
            from .stream_sight import Sight, SEAL

            sight = Sight.attach(a, contrast=None if p.inline == "print" else p.inline)
            extensions["inline"] = SEAL if p.inline == "print" else p.inline
        if p.locator:
            extensions["locator"] = p.locator[1]
        if p.context:
            from .stream_contextual import Context
            from .stream_sight import checked

            eye = a.model.camera.reader.sign.checked.detector
            if a.basis != "direct":
                raise ValueError("Context calibration requires the full precision model")
            if p.sha == PIN:
                c = checked(HERE / "evidence/stream-v1/contextual/fit.json", p.context)
                context = (
                    Context(a.model.language, eye.encoder, eye.letters, a.joint),
                    tuple(c["weights"]["full"]),
                )
            elif (
                p.sha == "e9a54e35e12f22ba3a0f013723ceebbde2fe7056f86559a15031a203b50de608"
                and p.context == "dda986012476578e420f40516f17a438133a8c9435f97b2eeffb52f0e0aa5fb8"
            ):
                from .stream_bound_context import BoundedContext, COEFFICIENTS

                c = checked(HERE / "evidence/stream-v1/contextual/assistant/wide/result.json", p.context)
                if not c["qualified"]:
                    raise ValueError("Wider contextual search failed validation")
                context = (
                    BoundedContext(a.model.language, eye.encoder, eye.letters, a.joint),
                    COEFFICIENTS,
                )
            else:
                raise ValueError("Use the context reader with its original checkpoint")
            extensions["context"] = p.context
        page_model, leaves = None, {}
        if p.page_glyphs:
            from .stream_page_desk import attach as attach_page

            page_model, leaves, extensions["page_glyphs"] = attach_page(writers["mixed"], demo=p.local_plates)
        readings = None
        if p.page_readings:
            from .stream_nom_projection import Projection

            readings = Projection.load(p.page_readings)
            extensions["page_readings"] = dict(check=p.page_readings, rows=len(readings.alphabet), selective=readings.selective)
        search = None
        if p.find_glyphs:
            from .stream_search_desk import attach as attach_search

            search, extensions["find_glyphs"] = attach_search(page_model, outlines)
        link = None
        if p.keep_unlisted and not (p.ink_index or p.ink_examples_only):
            cli.error("--keep-unlisted requires an example reader")
        if p.ink_index or p.ink_examples_only:
            from .stream_drawing_desk import Link

            link = Link.attach(
                a, writers, p.ink_index or p.ink_examples_only, examples_only=bool(p.ink_examples_only), refusal=p.keep_unlisted
            )
            extensions["ink_index"] = link.about()
        if p.reading_room:
            from .stream_reading_room import ReadingRoom
            a.model.shelf=ReadingRoom.extend(a.model.shelf,HERE,p.reading_room)
            extensions["reading_room"]=p.reading_room
        dictionary = None
        if p.dictionary:
            from .stream_dictionary_desk import attach as attach_dictionary

            dictionary, extensions["dictionary"] = attach_dictionary(p.dictionary)
        passage = None
        if p.passage:
            from .stream_interval_desk import attach as attach_passage
            passage, extensions["passage"] = attach_passage(a, card, *p.passage)
        interpretation = None
        if p.reading_layer:
            from .stream_reading_desk import attach as attach_layer

            interpretation, extensions["reading_layer"] = attach_layer(a, passage, outlines, p.reading_layer)
        source_readers = {}
        sensors = {}
        if p.stroke_vote and not p.quote:
            cli.error("Use --stroke-vote with a quotation reader")
        if p.quote:
            from .stream_quote_desk import attach as attach_quotes
            if interpretation is None:
                cli.error("Use --quote together with --reading-layer")
            source_readers, extensions["quote"] = attach_quotes(a, card, p.quote)
            if p.stroke_vote:
                from .stream_script_extension import Sensor

                cache = {}
                for arm, pointer in source_readers.items():
                    if arm in ("glyphs", "complete"):
                        continue
                    device = str(pointer.eye.device)
                    if device not in cache:
                        cache[device] = Sensor.load(p.stroke_vote, device=device)
                    sensor = cache[device]
                    if extensions["quote"][arm]["fit"] != sensor.receipt["classifiers"].get(arm):
                        cli.error("The installed stroke reader and passage reader do not match")
                    sensors[arm] = sensor
                    extensions["quote"][arm]["stroke_vote"] = sensor.receipt
        app = Desk(
            a,
            card,
            books=not p.without_books,
            plates=p.local_plates,
            pages=pages,
            outlines=outlines,
            keep_ink=keep_ink,
            writers=writers,
            extensions=extensions,
            features=features,
            sight=sight,
            context=context,
            inscriptions=inscriptions,
        )
        app.manuscript, app.leaves = page_model, leaves
        app.page_readings = readings
        app.search = search
        app.signs = link
        app.passage = passage
        app.interpretation = interpretation
        app.source_readers = source_readers
        app.stroke_sensors = sensors
        app.dictionary = dictionary
        if page_model is not None:
            from .stream_page_memory import Reuse

            app.page_features = Reuse(page_model)
        if p.compare_excerpts:
            from .stream_quotation_choice import install

            install(app, p.compare_excerpts)
        illustrated_member = None
        if p.consult_editor:
            from .stream_guided_desk import install as install_guided

            illustrated_member = install_guided(app, p.consult_editor)
        if p.locate_subject:
            from .stream_subject_desk import install as install_locator

            install_locator(app, p.locate_subject, illustrated=illustrated_member)
        with Loopback(app, p.port) as server:
            print("ready", server.server_address, app.status()["fingerprint"], flush=True)
            server.serve_forever()
    finally:
        a.close()


if __name__ == "__main__":
    main()
