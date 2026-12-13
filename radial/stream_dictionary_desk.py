"""One view of a dictionary page. Input contains no page number, answer or crop box."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

from .stream_dictionary import Reader, DECISION, verify
from .stream_entry_pixels import upright
from .stream_exchange import loads
from .stream_folio import png


def attach(pin):
    verify(DECISION, pin)
    info = json.loads(DECISION.read_bytes())
    arm = info["selected"]
    net = Reader.load(pin)
    return net, dict(
        decision=pin,
        mode=arm,
        fits={k: info["fits"][k] for k in ("locator", arm)},
        threshold=net.threshold,
        parameters=sum(p.numel() for m in (net.model, net.locator) for p in m.parameters()),
    )


def request(desk, body):
    from .stream_desk import decode, b64, OUT, MAX_AREA, bounded

    reader = desk.dictionary
    if reader is None:
        raise ValueError("The dictionary reader is unavailable")
    if set(body) - {"bundle", "op", "page", "query"}:
        raise ValueError("Only the whole page and the word are accepted")
    query = body.get("query")
    if not isinstance(query, dict) or len(query) != 1:
        raise ValueError("Supply one word")
    kind, value = next(iter(query.items()))
    if kind == "eqg":
        value = desk.agent.joint.read(loads(decode(value), desk.agent.joint, pixels=MAX_AREA)).cells
    elif kind == "image":
        value = upright(decode(value))
    elif kind != "text" or not isinstance(value, str):
        raise ValueError("Use text, an image, or an .eqg file")
    page = decode(body.get("page"))
    t = perf_counter()
    index = reader.index(page)
    reply = reader.ask(index, value)
    elapsed = perf_counter() - t
    rec = reply.details()
    rec.update(source=sha256(page).hexdigest(), size=index.source.size, proposals=len(index.candidates))
    data = dict(event="entry", record=rec, seconds=elapsed)
    if reply.region:
        region = reply.region
        bounded(region.cells)
        wire = region.exchange(desk.agent.joint)
        exact = region.image()
        if exact.tobytes() != index.source.crop(region.bounds).tobytes():
            raise ArithmeticError("Pixel assembly failed")
        original = png(exact)
        if len(wire) + len(original) + len(reply.heading_png) > 2 * OUT:
            raise ValueError("Use a smaller page or the Python API")
        rec.update(
            eqg=sha256(wire).hexdigest(),
            png=sha256(original).hexdigest(),
            heading_png=sha256(reply.heading_png).hexdigest(),
        )
        data.update(heading=b64(reply.heading_png), image=b64(original), eqg=b64(wire))
    return data
