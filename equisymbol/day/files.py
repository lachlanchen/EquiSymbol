"""One operation on one in-memory PDF. Page numbers on the wire start at one."""

from __future__ import annotations

from time import perf_counter

from .. import immediate as wire
from .. import page_arithmetic as calc
from .. import visible_pdf as pdf
from .desk import BadInput, check, display

MAX_PAGES = 256
KEYS = {
    "find": {"question"},
    "open": {"number"},
    "calculate": {"number", "question"},
}


def unpack(request):
    if not isinstance(request, dict) or not isinstance(request.get("action"), str):
        raise BadInput("operation")
    mode = request["action"]
    if mode not in KEYS or set(request) != KEYS[mode] | {"document", "action"}:
        raise BadInput("operation")
    raw = wire.field(request["document"])
    if not isinstance(raw, bytes) or not raw.startswith(b"%PDF-"):
        raise BadInput("pdf")
    page = request.get("number")
    if mode != "find" and (
        not isinstance(page, int) or isinstance(page, bool) or page < 1
    ):
        raise BadInput("page")
    query = wire.field(request["question"]) if mode != "open" else None
    if isinstance(query, str) and len(query) > (256 if mode == "find" else 1400):
        raise BadInput("length")
    return mode, raw, page, query


def inspect_pdf(raw, mode, page):
    import pymupdf as fitz

    with fitz.open(stream=raw, filetype="pdf") as doc:
        n = len(doc)
        if doc.needs_pass or n < 1:
            raise BadInput("pdf")
        if mode == "find" and n > MAX_PAGES:
            raise BadInput("search_size")
        if page is not None and page > n:
            raise BadInput("page")
    return n


def encode_image(image):
    blob = pdf.pixels(image)
    if len(blob) <= wire.LIMIT:
        return wire.encode(blob)
    # Avoid giving a silently different rendering to a downstream question.
    raise BadInput("raster")


def original(view):
    """Original unlabelled crops in physical order, plus separate positions."""
    from ..visible_reply import Carrier
    from radial.ilm.tokens import lexicon

    if not view.marks:
        return None
    try:
        packet = Carrier.make(lexicon(), view.stream())
    except (ValueError, KeyError, UnicodeError, OverflowError):
        return None
    if len(packet.payload) > wire.LIMIT:
        return None
    return dict(
        eqg=wire.encode(packet.payload),
        sha=pdf.key(packet.payload),
        boxes=[m.box for m in view.marks],
        lines=[m.line for m in view.marks],
    )


def rank(raw, query, progress):
    from .. import visible_book as book

    net = book.load()
    index = book.Index.build(raw, progress, limit=MAX_PAGES)
    options = index.ask(net, query) if index.addresses else {"match": []}
    hits = []
    for hit in options["match"][:5]:
        page = hit["page"]
        view, selection = index.locate(raw, hit)
        # A window is evidence for selecting a page, not a located answer.
        a, b = hit["start"], hit["end"]
        text = view.text[a:b]
        thumb = view.image.copy()
        thumb.thumbnail((144, 192))
        hits.append(
            dict(
                page=page,
                start=a,
                end=b,
                count=len(selection),
                window=hit["window"],
                excerpt=text,
                thumb=encode_image(thumb),
            )
        )
    return dict(summary=index.summary(), hits=hits)


def work(desk, request, pulse, cancel, *, arithmetic):
    start = perf_counter()
    check(cancel)
    mode, raw, page, query = unpack(request)
    n = inspect_pdf(raw, mode, page)
    receipt = dict(action=mode, pdf=pdf.key(raw), pages=n, number=page)

    def progress(i, n):
        check(cancel)
        pulse(dict(at=i, count=n))

    check(cancel)
    if mode == "find":
        receipt.update(rank(raw, query, progress))
    else:
        view = pdf.read(raw, page - 1)
        receipt.update(render=view.details())
        check(cancel)
        if mode == "open":
            receipt.update(image=encode_image(view.image), marks=original(view))
        else:
            if desk.size != "8b" or desk.core.companion is None:
                raise BadInput("writer")
            if arithmetic not in ("both", "expression"):
                raise BadInput("operation")
            packet = calc.question_packet(query)
            layer = calc.layer(view) if arithmetic == "both" else calc.Layer(None, 0)
            with desk.lock:
                check(cancel)
                reply = calc.invoke(
                    desk.core.companion, packet, view.image, layer.packet
                )
            check(cancel)
            report = calc.outcome(reply.text, reply.stop, view.digits())
            receipt.update(
                arm=arithmetic,
                writer=desk.size,
                revision=desk.revision,
                response=reply.record(),
                calculation=report,
                layer=layer.describe(),
                images=dict(answer=display(reply.answer)),
            )
    check(cancel)
    receipt["seconds"] = perf_counter() - start
    return receipt
