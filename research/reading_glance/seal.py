"""Authenticate every view, decision, source colour and complete reply."""

from collections import Counter
import sys
from zipfile import ZipFile
import numpy as np
from radial.stream_folio import Folio, png
from equisymbol.visual_dialogue import print_run, reading, reading_field, surface
from equisymbol.document_eye import pages, glance, companion
from research.document_eye import raw
from . import study as g
from .study import c


def replay(item, assets):
    assert (
        set(assets)
        == set(item["files"])
        == {"written.png", "written.eqg", "decisions.eqg"}
    )
    assert all(c.digest(v) == item["files"][k] for k, v in assets.items())
    reported = item["answer"]
    shapes = reading.opaque(assets["decisions.eqg"])
    pen = surface.Surface()
    position = 0
    for feedback, (boundary, count, ties) in zip(
        reported["feedback"], reported["boundaries"], strict=True
    ):
        assert not pen.closed and count >= 0 and ties > 0
        stroke = surface.Stroke(
            Folio(shapes.cells[position : position + count]), boundary, ties
        )
        address = pen.book.receive(stroke)
        assert address == feedback
        pen.path.append(stroke)
        pen.ids.append(address)
        pen.closed = address in pen.index.stops
        position += count
    assert (
        position == len(shapes)
        and 1 <= len(pen.path) <= item["limit"] == companion.LIMIT
    )
    assert pen.closed or len(pen.path) == companion.LIMIT
    result = pen.finish()
    assert c.orjson.loads(c.orjson.dumps(result.record())) == reported
    assert result.displayed.payload == assets["written.eqg"]
    assert result.displayed.ink == reading.opaque(assets["written.eqg"])
    plate, boxes = print_run.proof(result.displayed.ink)
    assert [list(b) for b in boxes] == item["rectangles"] and png(plate) == assets[
        "written.png"
    ]
    return len(pen.path)


def verify_band(boxes, p, plan):
    w, h = plan.size
    a, b, r, d = boxes.T
    pad = (d - b) / 2
    total = 0
    used = np.zeros(len(a), bool)
    for band in plan.bands:
        x, y, u, v = band.clip((w, h))
        select = (
            (x <= np.maximum(0, a - pad))
            & (y <= np.maximum(0, b - pad))
            & (u >= np.minimum(w, r + pad))
            & (v >= np.minimum(h, d + pad))
        )
        assert not (used & select).any()
        used |= select
        value = np.minimum((d - b) * 64 / (band.pitch * 24), 1.0)
        assert (
            int(np.rint(p[select] * value[select] ** 2 * (2**20)).sum()) == band.units
        )
        total += band.cost
    assert total <= 7
    return int(used.sum())


def proof(pin, ledger, album):
    counts = Counter()
    with g.inputs(pin) as (item, units):

        def get(i):
            arr = item(i)
            pic = raw.decode(arr.pop("photo"))
            return dict(**arr, rgb=pic, stamp=pages.identity(pic), index=i)

        page = get(0)
        assert len(ledger) == len(units)
        for i, (case, response) in enumerate(zip(units, ledger, strict=True)):
            assert response["index"] == i and response["source"] == case["sha"]
            assert response["question"] == case["ink"] and tuple(
                response["order"]
            ) == g.order(i)
            assert set(response["arms"]) == set(g.ARMS)
            question = pages.matte(
                print_run.proof(
                    pages.printed(page["question"]), width=1024, margin=0, leading=4
                )[0]
            )
            other = get((i + 1) % len(units))
            for arm in g.ARMS:
                r = response["arms"][arm]
                assert r["writer"] == ("original" if arm == "original" else "ink")
                src = other if arm == "other_p" else page
                assert r["photo"] == src["index"] and r["question"] == pages.identity(
                    question
                )
                assert r["budget"] == (2560 if arm == "wide" else 896)
                if arm in ("guided", "density", "other_p", "other_q"):
                    membership = page["weight"][
                        {"other_q": "other_q", "other_p": "other_p"}.get(arm, "normal")
                    ].astype(float)
                    if arm == "density":
                        membership.fill(1.0)
                    model = glance.choose(src["rgb"].size, src["frames"], membership)
                    assert model.record() == r["bands"]
                    counts["sites_in_bands"] += verify_band(
                        src["frames"], membership, model
                    )
                    frame = model.render(src["rgb"])
                    assert r["view"] == pages.identity(frame)
                    counts["positive"] += bool(model.bands)
                    counts["planned"] += 1
                else:
                    assert r["bands"] is None and r["view"] == src["stamp"]
                    frame = src["rgb"]
                dims = [
                    list(reading_field.grid(frame.size, r["budget"])),
                    list(reading_field.grid(question.size, 384)),
                ]
                assert r["grids"] == dims and r["page_positions"] == int(
                    np.prod(dims[0])
                )
                assert r["question_positions"] == int(np.prod(dims[1]))
                assets = {name: album.read(f"{i}/{arm}/{name}") for name in r["files"]}
                counts["decisions"] += replay(r, assets)
                counts["calls"] += 1
            page = other
            if (i + 1) % 32 == 0:
                print("checked", i + 1, flush=True)
    assert (
        counts["calls"] == len(ledger) * 7
        and len(album.namelist()) == counts["calls"] * 3
    )
    return dict(counts)


def main(pin):
    tick, bound = g.start("seal", g.R / "seal.py", g.path("generate"))
    records = g.read("generate", pin)
    assert records["request"] == companion.REQUEST and tuple(records["order"]) == g.ARMS
    rows = list(c.consume(g.W / g.ANSWERS, records["files"][g.ANSWERS]))
    with ZipFile(g.private(records, g.INK)) as album:
        counts = proof(records["guide"], rows, album)
    g.publish(
        "seal",
        tick,
        bound,
        generation=pin,
        guide=records["guide"],
        files=records["files"],
        verified=True,
        checked=counts,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
