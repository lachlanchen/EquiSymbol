"""Reserve all remaining development columns for a prospective transcription check."""

from collections import Counter
import argparse
from pathlib import Path

import cv2
import fitz

from research.stream_plate_sources import (
    BOOKS,
    WINDOW,
    PRIVATE,
    PUBLIC,
    split,
    existing,
    source,
    acquire,
    draw,
    signature,
    encode,
    hashed,
    sha,
    read,
    write,
)
from research.stream_caption_pages import inputs
from research.annotate_stream_plates import file, reviewed, propose

D = PRIVATE / "stages" / "agreement"
P = PUBLIC / "stages" / "agreement"
INDEX = D / "pages.json"
MANIFEST = P / "sources.json"
PART = "further"
EARLIER = "036fa65cc30adf0066b2b3f316ab630bda6646e27fde5231fa49a8bd56e5f073"


def links():
    if sha(P.parent / "open" / "result.json") != EARLIER:
        raise ValueError("Preceding comparison changed")
    return {
        str(p): sha(p)
        for p in (
            P / "study.md",
            P.parent / "open" / "result.json",
            Path("research/stream_agreement_sources.py"),
            "research/stream_plate_sources.py",
            "research/annotate_stream_plates.py",
            "research/stream_caption_pages.py",
        )
    }


def reserve():
    if INDEX.exists() or MANIFEST.exists():
        raise FileExistsError(INDEX)
    known = {}
    older = existing("dev")
    for k in ("fit", "dev", "test", "new"):
        for r in inputs(k):
            known[r["raster"]] = r["id"]
    excluded = {r["id"] for r in inputs("dev")}
    pages = []
    digests = {}
    for book in BOOKS[:2]:
        path = source(book)
        digests[book] = sha(path)
        a, b, _ = WINDOW[book]
        with fitz.open(path) as doc:
            for i in range(a, b + 1):
                name = f"{book}/{i}"
                if name in excluded or split(i) != "dev":
                    continue
                image = draw(doc, i)
                s = signature(image)
                data = encode(image)
                key = hashed(data)
                earlier = older.get((book, i))
                if earlier:
                    assert earlier["png"] == key
                else:
                    f = PRIVATE / "inputs" / (key + ".png")
                    if f.exists():
                        assert sha(f) == key
                    else:
                        f.write_bytes(data)
                entry = dict(
                    id=name,
                    page=i,
                    part=PART,
                    ordinal=len(pages),
                    book=book,
                    png=key,
                    raster=s,
                    duplicate=known.get(s),
                    earlier=bool(earlier),
                    size=list(image.size),
                )
                assert acquire(entry).tobytes() == image.tobytes()
                pages.append(entry)
                known[s] = name
    assert len(pages) == 39 and len(set(q["id"] for q in pages)) == 39
    write(INDEX, {PART: pages})
    write(
        MANIFEST,
        dict(
            bindings=links(),
            index=sha(INDEX),
            pdf=digests,
            books=Counter(v["book"] for v in pages),
            raster_repeat=sum(bool(v["duplicate"]) for v in pages),
            previous_text_layout=sum(v["earlier"] for v in pages),
        ),
    )
    print("seal", sha(MANIFEST))


def enrolled(pin):
    if not pin or sha(MANIFEST) != pin:
        raise ValueError("Need source pin")
    manifest = read(MANIFEST)
    if sha(INDEX) != manifest["index"] or links() != manifest["bindings"]:
        raise ValueError("Source panel changed")
    return read(INDEX)[PART]


def annotate(pin):
    cv2.setNumThreads(1)
    sizes = Counter()
    for r in enrolled(pin):
        proposal = propose(r, acquire(r))
        if file(r).exists() or reviewed(r).exists():
            raise FileExistsError(file(r))
        write(file(r), proposal)
        sizes[len(proposal["hits"])] += 1
    print(dict(sizes))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase")
    a = p.parse_args()
    if a.phase == "reserve":
        reserve()
    else:
        annotate(a.phase)
