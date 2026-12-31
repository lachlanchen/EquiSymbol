"""Stateless page reading. Pages, previous questions and answers travel as ink."""

from __future__ import annotations

import gc
from time import perf_counter
import threading

from .desk import BadInput, check
from ..immediate import field, encode
from ..page_packets import Folio, packet, value, digest, notice
from ..follow_page import RELEASES
from .workbook_models import EXTRA
from . import workbook_models
from . import drawings, bilingual


READERS = {
    "cited": dict(
        title="English · Passage",
        pin=RELEASES["cited"],
        previous=True,
        title_zh="英文 · 段落",
        purpose="Read a passage and ask a follow-up. Check the suggested evidence.",
        purpose_zh="阅读段落并追问。请核对模型标出的依据。",
    ),
    "printed": dict(
        title="English · Screenshots",
        pin=RELEASES["printed"],
        previous=True,
        title_zh="英文 · 截图",
        purpose="Read a single column of horizontal print. Check the captured marks.",
        purpose_zh="识别单栏横排文字。请核对原图和读入的字形。",
    ),
    **bilingual.register(),
    **EXTRA,
    **drawings.registered(),
}


if getattr(workbook_models, "FOCUS", None):
    READERS["english"] = dict(
        title="English · Conversation",
        title_zh="英文 · 连续提问",
        pin=RELEASES["english"],
        previous=True,
        bookmark=True,
        **workbook_models.FOCUS,
        purpose="Ask several questions about one passage. Inspect where the reader looked last.",
        purpose_zh="对同一段原文连续提问，查看模型上一次关注的位置。",
    )


def restore(name):
    if name == "bilingual" and name in READERS:
        return bilingual.restore()
    if name == "history" and name in READERS:
        return drawings.restore()
    if name in EXTRA:
        from .workbook_models import restore_extra

        return restore_extra(name)
    from .. import follow_page

    engine = follow_page.load(name)
    if name in ("cited", "english"):
        if getattr(workbook_models, "REUSE", False):
            from ..mark_sheet import Reader

            return Reader(engine)
    return engine


def inputs(row):
    if (
        not isinstance(row, dict)
        or set(row) != {"mode", "reader", "page", "question", "previous"}
        or row["mode"] != "lens"
        or not isinstance(row["reader"], str)
        or row["reader"] not in READERS
    ):
        raise BadInput("request")
    previous = row["previous"]
    if previous is not None:
        if not READERS[row["reader"]]["previous"]:
            raise BadInput("previous")
        if isinstance(previous, dict) and previous.get("kind") == "bookmark":
            if row["reader"] != "english" or set(previous) != {"kind", "data"}:
                raise BadInput("previous")
            from .. import visual_memory as memory

            try:
                previous = memory.restore(
                    previous["data"], memory.source(row["page"]), RELEASES["english"]
                )
            except (
                ValueError,
                KeyError,
                OSError,
                ArithmeticError,
                IndexError,
                TypeError,
                AttributeError,
            ) as e:
                raise BadInput("bookmarkError") from e
        else:
            kind, previous = read_field(previous, "previous")
            if kind != "glyphs":
                raise BadInput("previous")
    return (
        read_field(row["page"], "page", paired=row["reader"] == "printed"),
        read_field(row["question"], "question", paired=row["reader"] == "printed"),
        previous,
    )


def read_field(data, key, *, paired=False):
    limit = {"page": 4096, "question": 256, "previous": 256}[key]
    try:
        payload = field(data)
        if isinstance(payload, bytes) and payload.startswith(b"eqread01"):
            if not paired:
                raise ValueError("Use the Screenshots reader for paired glyphs")
            from ..paired_stream import PairedStrip

            return "paired", PairedStrip.loads(payload, limit=limit).observation()
        channel, raw = value(payload, limit)
        if channel == "tokens" and len(raw.text) > limit:
            raise ValueError
    except (ValueError, OSError, UnicodeError, IndexError, OverflowError, TypeError):
        raise BadInput(key) from None
    return channel, raw


class Record:
    """Ink is authoritative. A spelling or native ID stream exists only if the
    complete sequence can be read back from the same physical cells."""

    def __init__(self):
        self.blobs = {}
        self.strips = {}

    def add(self, key, strip, *, field=None):
        if key in self.strips:
            raise ArithmeticError("Repeated field")
        files = {}
        boxes = field.region(0, len(strip)) if field is not None else None
        meta = packet(
            key,
            files,
            strip,
            photo=field.original if boxes is not None else None,
            boxes=boxes,
        )
        for ext, attr in ((".eqg", "packet"), (".png", "png")):
            ident = meta[attr]
            raw = files[key + ext]
            if ident != digest(raw):
                raise ArithmeticError("Packet digest mismatch")
            if ident not in self.blobs:
                self.blobs[ident] = encode(raw)
        if key == "answer":
            try:
                ruler, _ = notice.framed(strip)
            except ValueError:
                # An oversize or nonrectangular drawing may not fit the PNG
                # rulers. EQG remains exact for variable size cells.
                pass
            else:
                meta["framed"] = digest(ruler)
                self.blobs[meta["framed"]] = encode(ruler)
        self.strips[key] = meta
        return meta

    def capture(self, view, size):
        field = view.original
        n = len(field)
        if not (1 <= n <= 4096 and 1 <= size <= 256):
            raise BadInput("size")
        original = field.stream(0, n)
        working = field.stream(0, n, proposed=True)
        self.add("page", original, field=field)
        self.add("question", Folio(view.question.cells[-size:]))
        changed = [
            i
            for i, (x, y) in enumerate(zip(original.cells, working.cells, strict=True))
            if x != y
        ]
        if changed:
            self.add("view", working)
        return changed

    def span(self, view, start, stop, kind, *, operand=None, source=None):
        start, stop = int(start), int(stop)
        if not 0 <= start < stop <= len(view.original):
            raise ArithmeticError("Evidence outside the page")
        if source is not None and view.original.stream(start, stop) != source:
            raise ArithmeticError("The quoted ink is not from this page")
        return dict(start=start, stop=stop, kind=kind, operand=operand)


def observe_question(engine, raw):
    """Preserve the physical question when the native reader uses its own eye."""
    from ..turn_reader import photograph, Page

    if not photograph(raw):
        return raw, None
    image = Page(engine.system, raw)
    if image.n > 256:
        raise BadInput("question")
    original = image.observe(engine.gap).original
    return original.stream(0, image.n, proposed=True), original


def strip_answer(
    name, engine, paper, ask, previous, record, cancel, *, page=None, compact=False
):
    session = engine.open(paper)
    if name != "english" and previous is not None:
        session.ask(previous)
        check(cancel)
    if name == "printed":
        capture = None
    else:
        ask, capture = observe_question(engine, ask)
    more = {}
    if name == "english":
        from .. import visual_memory as memory

        step, trace = memory.follow(session, ask, previous, compact=compact)
        more = dict(
            memory=trace, bookmark=memory.capture(step, page, RELEASES["english"])
        )
    else:
        step = session.ask(ask)
    check(cancel)
    return strip_result(name, engine, session, step, capture, record, **more)


def strip_result(name, engine, session, step, capture, record, **more):
    from .. import visual_memory as memory

    read = getattr(session, "last_picture", None) or capture
    if read is not None:
        if len(read) != step.question:
            raise ArithmeticError("The question changed length")
        record.add("capture", read.stream(0, len(read)), field=read)
    view = step.observation
    current = step.output
    raw, answer = current.packets()
    resp = record.add("answer", current.visible)
    if resp["packet"] != digest(answer.payload):
        raise ArithmeticError("Wrong visible return")
    changed = record.capture(view, step.question)
    locations = []
    if current.word is None:
        action = "quote"
        locations.append(
            record.span(
                view, current.left, current.right, "quote", source=current.source
            )
        )
        if (
            current.boxes is not None
            and record.strips["page"]["boxes"][current.left : current.right]
            != current.boxes
        ):
            raise ArithmeticError("Wrong physical coordinates")
        if raw.payload != answer.payload:
            record.add("original", current.source)
    else:
        if (
            current.left is not None
            or current.right is not None
            or current.boxes is not None
        ):
            raise ArithmeticError("A learned answer cannot claim a location")
        action = (
            "declined"
            if (hasattr(engine, "declined") and engine.declined(step))
            or (name == "english" and current.word == memory.UNKNOWN)
            else "learned"
        )
    if name in ("printed", "cited"):
        from ..marked_support import select

        place = select(step.probability)
        locations.append(record.span(view, place.start, place.stop, "support"))
    return dict(
        action=action,
        used_previous=bool(step.previous),
        locations=locations,
        changed=changed,
        windows=len(view.windows),
        mass=float(current.probability),
        **more,
    )


def calculation(engine, paper, ask, record, cancel):
    from ..turn_reader import Page
    from ..paragraph_reader import read_question, content
    from ..number_places import decimal

    eye = engine.eye
    scene = Page(eye.system, content(paper))
    ask, capture = observe_question(eye, ask)
    query = read_question(eye, ask)
    view = scene.observe(query)
    check(cancel)
    out, points, _ = engine.inspect(view)
    meta = record.add("answer", out.ink)
    if meta["packet"] != digest(out.packet().payload):
        raise ArithmeticError("Calculation packet drift")
    changed = record.capture(view, len(query))
    if capture is not None:
        record.add("capture", capture.stream(0, len(capture)), field=capture)
    where = []
    for j, item in enumerate(out.operands):
        quoted = item.units is None
        key = "quote" if quoted else "operand"
        where.append(
            record.span(
                view,
                item.start,
                item.stop,
                key,
                source=item.source,
                operand=None if quoted else decimal(item.units),
            )
        )
        if item.source != item.proposed:
            record.add("original" if quoted else f"operand{j+1}", item.source)
    return dict(
        action=out.operation,
        used_previous=False,
        locations=where,
        changed=changed,
        windows=len(view.windows),
        candidates=len(points),
        mass=float(out.decision.mass),
    )


def cut(row):
    """Return a contiguous subsequence in physical reading order. No prediction."""
    if set(row) != {"mode", "packet", "start", "stop"}:
        raise BadInput("request")
    raw = field(row["packet"])
    if not isinstance(raw, bytes) or not raw.startswith(b"eqglyph\x01"):
        raise BadInput("input")
    from ..page_packets import Carrier, lexicon

    source = Carrier.receive(lexicon(), raw)
    start, stop = row["start"], row["stop"]
    if (
        source.corrections
        or not isinstance(start, int)
        or isinstance(start, bool)
        or not isinstance(stop, int)
        or isinstance(stop, bool)
        or not 0 <= start < stop <= len(source.ink) <= 4096
    ):
        raise BadInput("input")
    f = Record()
    span = f.add("clip", Folio(source.ink.cells[start:stop]))
    return dict(
        start=start, stop=stop, from_packet=digest(raw), strip=span, blobs=f.blobs
    )


def raster(row):
    """Page selection shares the single request queue with the other PDF tools."""
    from ..glyphs import PDFPage
    from ..immediate import LIMIT

    if set(row) != {"mode", "document", "number"}:
        raise BadInput("pdf")
    raw = field(row["document"])
    if not isinstance(raw, bytes):
        raise BadInput("pdf")
    try:
        image, info = PDFPage(raw, row["number"]).raster()
    except (ValueError, RuntimeError, OSError, IndexError, OverflowError) as exc:
        raise BadInput("pdf") from exc
    if len(image) > LIMIT:
        raise BadInput("size")
    return dict(image=encode(image), info=info)


class Desk:
    """One in-memory model cache. A fresh conversation per request, no server history."""

    def __init__(self, other=None):
        self.other = other
        self.size = other.size if other else "off"
        self.revision = other.revision if other else None
        self.lock = other.lock if other else threading.Lock()
        self.core = other.core if other else None
        self.engine = None
        self.key = None

    def about(self):
        return {
            **(self.other.about() if self.other else {"writer": "off"}),
            "lens": {"version": 1, "readers": READERS, "default": "cited"},
        }

    def load(self, key):
        if key == self.key and self.engine is not None:
            return False
        self.engine = None
        self.key = None
        gc.collect()
        self.engine = restore(key)
        self.key = key
        return True

    def answer(self, row, pulse=None, cancel=None):
        if isinstance(row, dict) and row.get("mode") == "raster":
            with self.lock:
                check(cancel)
                return raster(row)
        if isinstance(row, dict) and row.get("mode") == "cut":
            with self.lock:
                check(cancel)
                return cut(row)
        if (
            isinstance(row, dict)
            and row.get("mode") != "lens"
            and self.other is not None
        ):
            return self.other.answer(row, pulse, cancel)
        with self.lock:
            start = perf_counter()
            check(cancel)
            if (
                isinstance(row, dict)
                and row.get("reader") == "history"
                and "history" in READERS
            ):
                return drawings.history_answer(self, row, pulse, cancel)
            (fmt, paper), (channel, q), previous = inputs(row)
            key = row["reader"]
            if self.key != key and pulse:
                pulse("restore")
            import torch

            with torch.inference_mode():
                lap = perf_counter()
                cold = self.load(key)
                ready = perf_counter()
                check(cancel)
                if pulse:
                    pulse("read")
                out = Record()
                if key in EXTRA and READERS[key].get("can_decline"):
                    result = self.engine.respond(paper, q, out, cancel)
                elif key == "bilingual":
                    result = bilingual.answer(self.engine, paper, q, out, cancel)
                elif READERS[key].get("calculator"):
                    result = calculation(self.engine, paper, q, out, cancel)
                else:
                    extra = {}
                    if key == "english":
                        from .. import visual_memory as memory

                        extra = dict(
                            page=memory.source(row["page"]),
                            compact=READERS[key]["compact"],
                        )
                    result = strip_answer(
                        key, self.engine, paper, q, previous, out, cancel, **extra
                    )
                check(cancel)
                now = perf_counter()
            return dict(
                native=True,
                reader=key,
                release=READERS[key]["pin"],
                input=fmt,
                question_input=channel,
                offered_previous=previous is not None,
                restore_s=ready - lap if cold else 0.0,
                warm_s=now - ready,
                seconds=now - start,
                strips=out.strips,
                blobs=out.blobs,
                **result,
            )
