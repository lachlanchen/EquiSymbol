"""Run material scoring followed by the frozen centre detector. No box labels."""

from collections import Counter
from itertools import islice
from io import BytesIO
from time import perf_counter
import sys
from PIL import Image, ImageOps

from radial.stream_locator import route, order, detect, surface
from research.train_stream_material import PHOTO, RUBBING, PAGES, PIN, restore, signature
from research.stream_clay_material import PUBLIC, LOCAL, fresh
from research.stream_exam_kit import save_rows
from research.stream_rubbings import cpu, receipt, source, images, write, sha
from research.stream_tablets import pictures
from research.stream_pages import pages
from research.stream_series import groups
from research.prepare_stream_book_script import gallery

FREEZE = PUBLIC / "freeze.json"
ROWS = LOCAL / "routes.jsonl.gz"
PANELS = dict(tablet=30, typeset=180, ayto=33, strips=540, new=32, ancient=48, books=384, bone=410)


def cases(info):
    for key, im in pictures("test", PIN):
        yield "tablet", key, im
    for group in ("typeset", "original"):
        for row, im in pages("test", group):
            if group == "typeset" or row["book"] == "ayto":
                yield "typeset" if group == "typeset" else "ayto", row["png"], im
    for raw, row in groups("test"):
        yield "strips", row["png"], Image.open(BytesIO(raw)).convert("RGB")
    for key, im in fresh(PHOTO):
        yield "new", key, im
    for row, im in gallery(PAGES):
        yield "ancient" if row["positive"] else "books", row["sha"], im
    for row, im in islice(images(info, "dev"), 32, None):
        yield "bone", row["raw"], im


def bindings():
    return {
        str(p): sha(p)
        for p in [
            "research/" + key + ".py"
            for key in (
                "emit_stream_material",
                "prepare_stream_book_script",
                "stream_series",
                "stream_pages",
            )
        ]
    }


def run(pin):
    start = perf_counter()
    cg = cpu()
    if FREEZE.exists() or ROWS.exists():
        raise ValueError("Duplicate answers")
    gate, layer, fit = restore(pin)
    counts = Counter()

    def emit_all():
        for group, key, im in cases(source(RUBBING)):
            counts[group] += 1
            row = dict(group=group, key=key, image=signature(im), ordinal=counts[group] - 1)
            t = perf_counter()
            score = gate.score(im)
            cost = perf_counter() - t
            accepted = score >= gate.minimum
            n, confident = None, None
            decision = False
            if accepted:
                picture = ImageOps.exif_transpose(im).convert("RGB")
                spots = order(detect(layer.model, picture), layer.threshold)
                n = len(spots)
                confident = sum(s.score >= max(0.17, layer.threshold) for s in spots)
                decision = route(spots, layer.threshold)
                if decision:
                    f = surface(picture, spots)
                    assert len(f.cells) == n
            row.update(
                score=score,
                accepted=accepted,
                n=n,
                confident=confident,
                route=decision,
                gate_seconds=cost,
                seconds=perf_counter() - t,
            )
            yield row
            if counts[group] == PANELS[group]:
                print(group, counts[group], round(perf_counter() - start, 2), flush=True)

    data = save_rows(ROWS, emit_all())
    if counts != PANELS:
        raise ValueError("roster mismatch")
    write(
        FREEZE,
        dict(fit=pin, rows=data, counts=counts, bindings=bindings(), resources=receipt(cg, start)),
    )
    print(sha(FREEZE))


if __name__ == "__main__":
    run(*sys.argv[1:])
