"""Train-side measurement selection. Keep the pictures and row addresses local."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
import os
import sys
import cv2
import numpy as np
from equisymbol.one_field import thumbnail, SIDE
from research.reading_transfer import corpus
from research.reading_confirmation import reserve as types
from research.document_reading import projection as docs
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write, read
from . import common as c

OUT = c.PUBLIC / "layout.json"
INK = c.PRIVATE / "layout.npy"
INDEX = c.PRIVATE / "layout.gz"
N = 2048
CODE = (
    "research/one_field/pictures.py",
    "research/reading_transfer/corpus.py",
    "research/reading_confirmation/reserve.py",
    "research/visual_reading/reserve.py",
    "research/answer_transfer/printer.py",
    "research/document_reading/projection.py",
    "research/document_reading/archives.py",
    "research/document_reading/geometry.py",
)


def identity(rule, source, letters):
    link = c.bind(rule, *CODE)
    if (sha(docs.OUT), sha(corpus.OUT)) != (source, letters):
        raise ValueError("Require both existing training sources")
    return dict(**link, document=source, print=letters, cv2=cv2.__version__)


def documents(source):
    docs.check(source, ("order.jsonl.gz",))
    roster = list(docs.order())
    banned = docs.held(x["document"] for x in roster)
    seen = set()
    pages = set()
    for i, (page, key, data, stamp) in enumerate(docs.training()):
        s = roster[i]
        if (page, key, stamp) != (s["page"], s["document"], s["encoded"]):
            raise ValueError("Source image order changed")
        if key in seen or key in banned or stamp in pages:
            continue
        seen.add(key)
        pages.add(stamp)
        yield dict(kind="scan", source=i, group=key, image=stamp), data
        if len(seen) == N:
            return
    raise RuntimeError("Insufficient distinct scan families")


def printed(letters):
    release = corpus.verified(letters)
    cases = load_rows(corpus.ROWS, release["private"][corpus.ROWS.name])
    faces = {(lang, view): types.printer(lang, view) for lang in ("en", "zh") for view in types.VIEWS}
    used = set()
    counts = Counter()
    langs = {"SQuAD": "en", "CMRC": "zh"}
    for i, z in enumerate(cases):
        lang = langs.get(z["corpus"])
        if not lang or counts[lang] >= N // 2:
            continue
        body = z["passage"]
        ident = sha256(body.encode()).hexdigest()
        if ident in used:
            continue
        j = counts[lang]
        face = types.VIEWS[j % 2]
        kind = ("clean", "jpeg")[(j // 2) % 2]
        font = faces[lang, face]
        if not font.supports(body):
            continue
        try:
            pix = font.print(body)[0]
        except ValueError as e:
            if str(e) != "Stamp too wide for the column":
                raise
            continue
        raw = types.old.encode(pix, kind)
        used.add(ident)
        counts[lang] += 1
        yield (
            dict(kind=lang, face=face, codec=kind, source=i, group=ident, image=sha256(raw).hexdigest()),
            raw,
        )
        if len(used) == N:
            assert counts == {"zh": N // 2, "en": N // 2}
            return
    raise RuntimeError("Insufficient distinct typeset pages")


def pack(streams):
    table = np.empty((2 * N, SIDE, SIDE), dtype="u1")
    rows = []
    for k, stream in enumerate(streams):
        for j, (row, raw) in enumerate(stream):
            assert (
                j < N and sha256(raw).hexdigest() == row["image"] and (row["kind"] == "scan") == (k == 1)
            )
            p = k * N + j
            table[p] = thumbnail(raw)
            rows.append(dict(**row, thumbnail=sha256(table[p]).hexdigest(), ordinal=p))
            if (j + 1) % 512 == 0:
                print("thumbnails", len(rows), flush=True)
        assert len(rows) == (k + 1) * N
    assert len(rows) == 2 * N
    return table, rows


def checked(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Require the training thumbnail digest")
    x = read(OUT)
    b = x["bindings"]
    assert b == identity(b["plan"], b["document"], b["print"])
    assert sha(INK) == x["ink"] and x["count"] == 4096
    ink = np.load(INK, allow_pickle=False)
    assert ink.shape == (2 * N, SIDE, SIDE) and ink.dtype == np.uint8
    unique = [set(), set()]
    for i, (row, obs) in enumerate(zip(load_rows(INDEX, x["rows"]), ink, strict=True)):
        assert row["ordinal"] == i and (row["kind"] == "scan") == bool(i // N)
        assert sha256(obs).hexdigest() == row["thumbnail"]
        unique[i // N].add(row["group"])
    assert [len(s) for s in unique] == [N, N]
    return ink


def main(rule, source, letters):
    os.umask(0o077)
    cg, t = c.setup([OUT, INDEX, INK], cpu=True)
    cv2.setNumThreads(1)
    b = identity(rule, source, letters)
    a, rows = pack((printed(letters), documents(source)))
    first = {r["thumbnail"] for r in rows[:N]}
    second = {r["thumbnail"] for r in rows[N:]}
    np.save(INK, a, allow_pickle=False)
    z = save_rows(INDEX, rows)
    counts = dict(Counter(r["kind"] for r in rows))
    formats = dict(Counter("/".join([r["kind"], r["face"], r["codec"]]) for r in rows[:N]))
    assert b == identity(rule, source, letters)
    write(
        OUT,
        dict(
            bindings=b,
            rows=z,
            ink=sha(INK),
            count=len(rows),
            breakdown=counts,
            formats=formats,
            distinct=[len(first), len(second)],
            crossing=len(first & second),
            cost=c.cpu_cost(cg, t),
        ),
    )
    assert np.array_equal(a, checked(sha(OUT)))
    print("terminal layout", counts, c.cpu_cost(cg, t), sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
