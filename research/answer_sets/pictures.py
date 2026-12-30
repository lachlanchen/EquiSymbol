"""Freeze printable pages and questions without consulting response columns."""

from collections import Counter
from zipfile import ZipFile, ZipInfo
import numpy as np
from research.visual_reading import reserve as printing
from research.answer_transfer import printer
from . import sources, study as s
from .study import c

PAPER = "fields.zip"
INDEX = "printed.jsonl.gz"
VIEWS = ("clean", "typed", "jpeg", "question", "passage")
MEDIA = ("clean", "jpeg")


def media(x):
    if x not in VIEWS:
        raise ValueError(x)
    return "clean" if x in ("passage", "question") else x


def envelope(text, face, sites):
    # Half-open ownership of each original print location by its typeset
    # advance and line. The transfer diagnostic is kept out of prediction.
    out = []
    for line, words in enumerate(face.lines(text)):
        x = float(printer.MARGIN)
        y = printer.MARGIN + line * printer.GAP
        for ch in words:
            width = face.stamp(ch).advance
            out.append([x, y, x + width, y + printer.GAP])
            u, v = sites[len(out) - 1].center
            assert x - 1 <= u <= x + width and y <= v < y + printer.GAP
            x += width
    assert len(text) == len(out) == len(sites)
    return np.asarray(out, "<f8")


def paper(field, text, printer, save):
    image, sites = printer.print(text)
    record = {m: save(printing.encode(image, m)) for m in MEDIA}
    if field == "passage":
        record["advance"] = save(envelope(text, printer, sites).tobytes())
    return dict(**record, size=list(image.size), marks=len(text))


def snapshot(archive, record, mode):
    if mode == "typed":
        raise ValueError("Text requires the visual typesetter")
    k = record[mode]
    content = archive.read(k)
    if c.digest(content) != k:
        raise ValueError("Picture differs from its address")
    return content


def project(rectangles, printed):
    raw = np.asarray(rectangles, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 4:
        raise ValueError("Expected a sequence of boxes")
    x, y = ((raw[:, :2] + raw[:, 2:]) / 2).T
    a, b, r, d = np.asarray(printed).T[:, :, None]
    within = (a <= x) & (x < r) & (b <= y) & (y < d)
    assert (within.sum(0) <= 1).all()
    return np.flatnonzero(within.any(1)).tolist()


def pairs(ledger):
    index = {r["id"]: r for r in ledger}
    assert len(index) == len(ledger)
    for mode in VIEWS:
        for i, x in enumerate(ledger):
            q = index[x["question_donor"]] if mode == "question" else x
            p = index[x["passage_donor"]] if mode == "passage" else x
            assert q["collection"] == x["collection"] == p["collection"]
            yield (
                dict(
                    mode=mode,
                    ordinal=i,
                    id=x["id"],
                    group=x["group"],
                    question=q["id"],
                    passage=p["id"],
                ),
                p,
                q,
            )


def material(archive, p, q, mode):
    kind = media(mode)
    if kind == "typed":
        return p["passage"], q["question"]
    if p["p"] is None or q["q"] is None:
        return None
    return snapshot(archive, p["p"], kind), snapshot(archive, q["q"], kind)


def main(registered):
    t, b = s.begin(
        "pictures",
        s.R / "sources.py",
        s.R / "pictures.py",
        s.path("roster"),
        "research/visual_reading/reserve.py",
        "research/answer_transfer/printer.py",
    )
    item = s.read("roster", registered)
    faces = {k: printing.Print(k) for k in ("en", "zh")}
    b.update(c.pins([x.path for x in faces.values()]))
    data = list(s.rows(item, sources.QUESTIONS))
    assert len(data) == item["questions"] and all("refs" not in x for x in data)
    counts = Counter()
    cache = {}
    seen = set()

    def emit(f):
        with ZipFile(f, "w", allowZip64=True) as z:

            def save(blob):
                key = c.digest(blob)
                if key not in seen:
                    seen.add(key)
                    z.writestr(ZipInfo(key), blob)
                return key

            for i, x in enumerate(data):
                for field in ("passage", "question"):
                    text = x[field]
                    face = faces[x["language"]]
                    assert face.supports(text) == x["printable"][field]
                    value = None
                    if x["printable"][field]:
                        key = (field, x["language"], text)
                        if key not in cache:
                            cache[key] = paper(field, text, face, save)
                        value = cache[key]
                        counts[field] += 1
                    x[field[0]] = value
                if i % 250 == 0:
                    print("pages", i, len(seen), flush=True)
            assert len(z.infolist()) == len(seen)

    files = {PAPER: c.install(s.W / PAPER, emit), INDEX: c.rows(s.W / INDEX, data)}
    eligible = Counter()
    for rec, p, q in pairs(data):
        eligible[rec["mode"]] += int(
            rec["mode"] == "typed" or p["p"] is not None and q["q"] is not None
        )
    s.finish(
        "pictures",
        t,
        b,
        roster=registered,
        verified=True,
        questions=len(data),
        eligible=dict(eligible),
        fields=len(cache),
        pieces=len(seen),
        prints=dict(counts),
        files=files,
        bytes=sum((s.W / name).stat().st_size for name in files),
    )


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
