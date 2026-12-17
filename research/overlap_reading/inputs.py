"""Measure every glyph and print the complete long documents before evaluation."""

from collections import Counter
from pathlib import Path
from time import perf_counter
import sys

from radial.ilm.paper import BookInput
from research.emit_stream_inline import cpu, receipt
from research.reading_confirmation import requests as q
from research.stream_legend import read, sha, write
from . import select as r, exposure

OUT = r.PUBLIC / "inputs.json"
LEDGER = r.PRIVATE / "requests.json"
BOUND = Path(".local/stream-v1/visual-phrases/bound/model.json")
MODEL = "93ca2c688c1c233b5423ff34fb0513e1e3acf10325d006782480fd47bc0a15fc"
METHODS = ("first", "raw", "local", "overlap")
VIEWS = ("glyph", *r.basis.VIEWS)


def binding(source, screen):
    assert __debug__ and sha(BOUND) == MODEL and sha(r.OUT) == source and sha(exposure.PUBLIC) == screen
    return dict(
        model=MODEL,
        policy=r.POLICY,
        passages=source,
        screen=screen,
        code=sha(__file__),
        selection=sha(r.__file__),
        exposure=sha(exposure.__file__),
        photographs=sha(q.__file__),
        renderer=sha(r.basis.__file__),
        primary=read(exposure.PUBLIC)["eligible"],
        views=list(VIEWS),
    )


def glyphs(press, text):
    return press.stream(text).blind().visual


def draw(docs):
    images, pages = q.paint(docs)
    press = BookInput("trained")
    for item, doc in zip(images, docs, strict=True):
        assert item["id"] == doc["id"]
        paragraph = glyphs(press, doc["passage"])
        qs = [glyphs(press, t) for t in doc["questions"]]
        assert len(paragraph) == len(doc["passage"])
        assert all(1 <= len(y) <= 256 for y in qs)
        item.update(
            glyph=paragraph.fingerprint,
            marks=len(paragraph),
            queries=[y.fingerprint for y in qs],
            lengths=list(map(len, qs)),
        )
    return images, pages


def inputs(pin, *, pixels=True):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Supply the complete long request hash")
    meta = read(OUT)
    b = meta["bindings"]
    assert b == binding(b["passages"], b["screen"])
    docs = exposure.verify(b["screen"], b["passages"])
    assert meta["pages"] == sha(LEDGER) and len(docs) == meta["documents"]
    ledger = read(LEDGER)
    pages = None
    if pixels:
        rendered, pages = draw(docs)
        assert ledger == rendered
    return docs, ledger, pages


def prepare(source, screen):
    start = perf_counter()
    root = cpu()
    if OUT.exists() or LEDGER.exists():
        raise FileExistsError("Preserve the printed pages")
    b = binding(source, screen)
    docs = exposure.verify(screen, source)
    photos, pages = draw(docs)
    counts = Counter(d["key"] for d in docs)
    assert len(pages) == len(docs) * 2
    write(LEDGER, photos)

    def size(sequence):
        return [min(sequence), max(sequence)]

    cost = receipt(root, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        OUT,
        dict(
            bindings=b,
            pages=sha(LEDGER),
            documents=len(docs),
            counts=counts,
            questions=len(docs) * 2,
            images=len(pages),
            image_bytes=sum(map(len, pages.values())),
            marks=size([d["marks"] for d in photos]),
            question_marks=size([m for d in photos for m in d["lengths"]]),
            width=size([w for d in photos for w, h in d["sizes"].values()]),
            height=size([h for d in photos for w, h in d["sizes"].values()]),
            cost=cost,
        ),
    )
    print("terminal", counts, sha(OUT), flush=True)


if __name__ == "__main__":
    prepare(*sys.argv[1:])
