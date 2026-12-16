"""Check source families, answer ranges, print geometry and two reproducible formats."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import sys
from time import perf_counter

from PIL import Image
import numpy as np

from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt
from . import reserve as r

OUT = r.PUBLIC / "audit.json"
LEDGER = r.PRIVATE / "images.json"


def inspect(pin):
    t = perf_counter()
    root = cpu()
    if not __debug__ or OUT.exists() or LEDGER.exists():
        raise ValueError("Preserve evidence")
    x = r.inputs(pin)
    assert sha(r.Y) == read(r.OUT)["targets"]
    y = read(r.Y)
    prior = r.first.inputs(r.PREVIOUS)
    r.first.originals()
    documents = {}
    for k in r.NAMES:
        for d, p, q in r.first.records(k):
            documents.setdefault((k, p), []).append((d, {row["id"]: row for row in q}))
    norm = r.norm
    docs = {norm(d) for row in prior for d, _ in documents[(row["key"], row["passage"])]}
    old = [norm(row["passage"]) for row in prior]
    questions = {norm(q) for row in prior for q in row["questions"]}
    marks = {s[i : i + 47] for s in old for i in range(len(s) - 46)}
    result = {k: Counter() for k in r.NAMES}
    printer = {k: r.Print(k) for k in r.FONTS}
    images = []
    for row, tgt in zip(x, y, strict=True):
        k = row["key"]
        p = row["passage"]
        c = result[k]
        assert tgt["key"] == k and tgt["id"] == row["id"]
        matches = [
            (d, qs)
            for d, qs in documents[(k, p)]
            if set(tgt["ids"]) <= qs.keys() and norm(d) not in docs
        ]
        assert matches
        d, qs = matches[0]
        docs.add(norm(d))
        v = norm(p)
        if len(v) < 47:
            assert all(v not in h for h in old)
        else:
            slices = {v[i : i + 47] for i in range(len(v) - 46)}
            assert not marks.intersection(slices)
            marks.update(slices)
        old.append(v)
        cuts = []
        for qid, q, accepted in zip(tgt["ids"], row["questions"], tgt["targets"], strict=True):
            original = qs[qid]
            assert q == original["question"] and norm(q) not in questions
            questions.add(norm(q))
            words = {
                a["text"] for a in original["answers"] if a["text"].strip() and len(a["text"]) <= 96
            }
            found = sorted([j, j + len(w)] for w in words for j in range(len(p)) if p.startswith(w, j))
            assert found == accepted and found
            cuts.append(found)
            c["questions"] += 1
            c["answer_ranges"] += len(found)
            c["question_marks"] += len(q)
        assert all(b <= u or v <= a for a, b in cuts[0] for u, v in cuts[1])
        im, layout = printer[k[:2]].print(p)
        assert len(layout) == len(p)
        picture = np.full((im.height, im.width), 255, dtype=np.uint8)
        for loc, ch in zip(layout, p, strict=True):
            assert loc.visible != ch.isspace()
            h, w = loc.ink.shape
            region = picture[loc.y : loc.y + h, loc.x : loc.x + w]
            np.minimum(region, 255 - loc.ink, out=region)
        assert np.array_equal(picture, np.asarray(im))
        body = {}
        for view in r.VIEWS:
            a = r.encode(im, view)
            before = sha256(a).hexdigest()
            with Image.open(BytesIO(a)) as observed:
                assert observed.size == im.size and observed.mode == "L"
                assert observed.format == ("JPEG" if view == "jpeg" else "PNG")
                assert np.array_equal(np.asarray(observed), picture) == (view == "clean")
            assert r.encode(im, view) == a
            body[view] = before
            c[view + "_bytes"] += len(a)
        images.append(dict(id=row["id"], size=im.size, **body))
        c["documents"] += 1
        c["marks"] += len(p)
        c["visible"] += sum(not ch.isspace() for ch in p)
    assert len({entry[k] for entry in images for k in r.VIEWS}) == 2 * len(x)
    write(LEDGER, images)
    write(
        OUT,
        dict(
            selection=pin,
            code=sha(__file__),
            ledger=sha(LEDGER),
            enrollment=result,
            cost=receipt(root, t),
        ),
    )
    print("verified", len(y), sum(v["marks"] for v in result.values()), sha(OUT), flush=True)


if __name__ == "__main__":
    inspect(*sys.argv[1:])
