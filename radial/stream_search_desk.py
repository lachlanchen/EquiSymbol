"""Stateless per-page requests using the native occurrence readout."""

from __future__ import annotations

from time import perf_counter
from PIL import ImageOps
from .stream_page_desk import shape, select, Folio, loads, image_from
from .stream_folio import Glyph
from .stream_search import Finder, VALIDATED, OPERATING


def attach(shared, visible):
    eye = visible.eyes if visible is not None else None
    return Finder.load(shared=shared, eyes=eye), dict(verified=VALIDATED, calibration=OPERATING)


def request(desk, obj):
    from .stream_desk import decode, bounded, packet, require_int
    from .stream_desk_features import observation

    start = perf_counter()
    engine = desk.search
    if engine is None:
        raise ValueError("No search model")
    joint = desk.manuscript.joint

    def unpack(raw):
        return bounded(joint.read(loads(decode(raw), joint)).cells)

    page = shape(joint, unpack(obj["page"]))
    if obj["page_fingerprint"] != page.fingerprint:
        raise ValueError("The input page changed")
    if obj["op"] == "take-sign":
        glyph = select(page, require_int(obj["position"], 0, len(page) - 1))
        return packet(joint, Folio((glyph,)))
    if obj["op"] != "find-sign":
        raise ValueError("Unknown readout")
    pick = obj["cue"]
    if not isinstance(pick, dict) or len(pick) != 1:
        raise ValueError("Expected a single cue")
    key, value = next(iter(pick.items()))
    if key == "type":
        cue = value
        if not isinstance(value, str):
            raise ValueError("Type one glyph")
    elif key == "at":
        cue = select(page, value)
    elif key == "image":
        im = ImageOps.exif_transpose(image_from(decode(value)))
        if im.width * im.height > 1_000_000:
            raise ValueError("整页请用另页选字 · Use a second page for a large scan")
        cue = Glyph.from_image(im)
    elif key == "eqv":
        if desk.features is None:
            raise ValueError("Optical state unavailable")
        cue = observation(desk.features, decode(value))[0].cells[0]
    elif key in ("glyph", "question"):
        tape = unpack(value)
        hints = [g for g in tape.cells if key == "glyph" or joint.known(g) is None]
        if len(hints) != 1:
            raise ValueError("Provide exactly one visual cue")
        cue = hints[0]
    else:
        raise ValueError("Unknown input modality")
    cached = "memory" in obj
    raw = decode(obj["memory"]) if cached else None
    with desk.manuscript.base.guard:
        t = perf_counter()
        ready = engine.prepare(page, reuse=desk.page_features, wire=raw)
        reply = engine(ready, cue)
        dt = perf_counter() - t
    result = packet(joint, reply.answer, detail=False)
    return dict(
        event="find-sign",
        page=reply.page,
        cue=packet(joint, Folio((reply.query,)), detail=False),
        reused=cached,
        positions=reply.positions,
        output=result,
        trace=reply.trace(),
        model_seconds=dt,
        seconds=perf_counter() - start,
    )
