"""Stateless interface to the trained page reader. The browser owns the editable stream."""

from __future__ import annotations

from time import perf_counter
from PIL import ImageOps

from .stream_page_writer import (
    LOCAL,
    HERE,
    HEAD,
    EYE,
    POLICY,
    PageWriter,
    Offset,
    Folio,
    V,
    image_from,
    insert,
    select,
    typed,
    pinned,
    loads,
    png,
    locations,
)

# Only the two inputs of the first held question. No outputs or reference positions.
EXAMPLES = {
    "/leaf/first": ("sheet.png", "59f84afc2991f322c6c0379b0b94abf9bf8427d89295d1e10cc793aa36b8ffcd"),
    "/leaf/detail": ("symbol.png", "415e372fe92d946a78fc06d4d6b76de42ae417d089709bcfdc2cf4b52144d691"),
}


def attach(base, *, demo=False, root=HERE):
    writer = PageWriter.from_routed(base, root=root)
    samples = {}
    if demo:
        folder = root / LOCAL / "context" / "workbench"
        samples = {
            name: pinned(folder / path, expected).read_bytes()
            for name, (path, expected) in EXAMPLES.items()
        }
    return writer, samples, dict(adapter=HEAD, detector=EYE, policy=POLICY, examples=bool(samples))


def shape(joint, folio):
    if not folio or len(folio) > 1024:
        raise ValueError("需要一页有字的图像 · Use a page with 1–1,024 signs")
    if any(joint.known(g) is not None for g in folio.cells):
        raise ValueError("请提供没有转写的字形 · Use untranscribed page pictures")
    return folio


def request(desk, obj):
    from .stream_desk import b64, decode, bounded, packet, require_int
    from .stream_desk_features import observation

    start = perf_counter()
    layer = desk.manuscript
    if layer is None:
        raise ValueError("Page reader unavailable")
    joint = layer.joint

    def tape(value):
        return bounded(joint.read(loads(decode(value), joint)).cells)

    def layout():
        if "page" in obj:
            original = shape(joint, tape(obj["page"]))
            rects = []
            size = None
        else:
            im = ImageOps.exif_transpose(image_from(decode(obj["image"])))
            size = im.size
            scan = layer.read(im)
            rects = locations(scan)
            original = shape(joint, scan.glyphs)
        page = packet(joint, original, detail=False)
        memo = None
        if (
            obj.get("prepare") is True
            and len(page["eqg"]) < 14_000_000
            and len(original) < layer.decoder.net.cfg.context
        ):
            memo = b64(desk.page_features.prepare(original))
        extra = {}
        projection = getattr(desk, "page_readings", None)
        if projection is not None:
            extra["readings"] = projection(original)
        return dict(
            **extra,
            event="layout",
            size=size,
            boxes=rects,
            page=page,
            memory=memo,
            seconds=perf_counter() - start,
        )

    if obj["op"] == "ink-paper":
        from .stream_nom_projection import html

        projection = getattr(desk, "page_readings", None)
        if projection is None:
            raise ValueError("No manuscript readings attached")
        page = shape(joint, tape(obj["page"]))
        if obj["source"] != page.fingerprint:
            raise ValueError("Page changed")
        record = projection(page)
        return dict(event="ink-paper", source=page.fingerprint, paper=b64(html(page, record, lang=obj["lang"])))
    if obj["op"] == "peek-leaf":
        folio = tape(obj["input"])
        if len(folio) > 4096 or sum(joint.known(g) is None for g in folio.cells) != 1:
            raise ValueError("请提供单个字形或嵌有一张图的提问 · Expected one pictured sign")
        # Only the query and the one authentic sign are returned.
        x = packet(joint, folio, detail=False)
        if not any(item.get("src") for item in x["items"]):
            raise ValueError("Picture exceeds the preview limit")
        return x
    if obj["op"] == "layout":
        if ("page" in obj) == ("image" in obj):
            raise ValueError("Use one complete page")
        return layout()
    if obj["op"] != "leaf":
        raise ValueError("Unknown action")
    page = shape(joint, tape(obj["page"]))
    if obj.get("page_fingerprint", page.fingerprint) != page.fingerprint:
        raise ValueError("Page changed. Reload the page first")
    pick = obj["cue"]
    if not isinstance(pick, dict) or len(pick) != 1:
        raise ValueError("Supply one picture")
    key, value = next(iter(pick.items()))
    if key == "question":
        query = tape(value)
    else:
        if key == "at":
            cue = select(page, value)
        elif key == "type":
            cue = typed(joint, value)
        elif key == "eqv":
            cue = observation(desk.features, decode(value))[0].cells[0]
        elif key == "image":
            cue = decode(value)
        elif key == "glyph":
            single = tape(value)
            if len(single) != 1:
                raise ValueError("Use a single glyph")
            cue = single.cells[0]
        else:
            raise ValueError("Unknown cue")
        query = insert(joint, obj["ask"], cue)
    edit = None
    if "shift" in obj:
        change = obj["shift"]
        if not isinstance(change, dict) or set(change) != {"position", "nats"}:
            raise ValueError("Specify the position and change")
        edit = Offset(require_int(change["position"], 0, len(page) - 1), change["nats"], step=0)
    t = perf_counter()
    cached = "memory" in obj
    if cached:
        response = desk.page_features(page, query, decode(obj["memory"]), edit=edit)
    else:
        response = layer(page, query, edit=edit)
    seconds = perf_counter() - t
    z = response.prompt[response.occurrences[-1]] - V
    mark = response.source.cells[z]
    a = response.receipt(full=True)
    a.update(raw=response.result.raw, text=response.result.projection)
    return dict(
        event="leaf",
        reused=cached,
        seconds=perf_counter() - start,
        model_seconds=seconds,
        page=page.fingerprint,
        question=packet(joint, query, detail=False),
        cue=packet(joint, Folio((mark,)), features=desk.features),
        positions=response.positions(),
        match=response.matches[-1],
        output=packet(joint, response.visual, features=desk.features),
        originals=[b64(png(response.source.cells[i].original())) for i in response.result.addresses],
        trace=a,
    )
