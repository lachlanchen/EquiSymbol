"""Compile training marks in the same physical order as the frozen Root data."""

from pathlib import Path
import hashlib
from tempfile import TemporaryDirectory
import sys

import numpy as np
from equisymbol.visible_reply import Carrier
from radial.ilm.paper import BookInput
from radial.stream_folio import Folio
from research.reading_windows import build
from research.turn_memory import census, course
from . import reserve, study as s
from .study import c, tm

RULE = "32df4295dfb4c614058ee3cfbcc1ae156e80514e4b396d88ce92bc11278ecd72"
DIRECTORY = "study"
ALPHABET = DIRECTORY + "/alphabet.eqg"


def bindings():
    return [
        s.R / "materials.py",
        s.R / "reserve.py",
        s.path("source"),
        c.check(s.A / "method.md", RULE),
        tm.path("census"),
        *course.files(),
    ]


def coqa_marks():
    doc = tm.read("census", course.LOCK)
    seen = set(" ")
    for r in tm.rows(doc, census.FIT):
        seen.update(census.ink(r["story"]))
        for q in r["questions"]:
            seen.update(census.ink(q["input_text"]))
    return seen


def palette(curriculum, tales, out):
    printer = BookInput("trained")
    symbols = printer.symbols
    eye = symbols.alphabet.spelling
    co = coqa_marks()

    def marks(r):
        return r["passage"] + r["question"]

    def union(xs):
        return set("".join(xs))

    all_marks = (
        co
        | union(marks(r) for r in tales)
        | union(t["answer"] for t in curriculum + tales)
    )
    catalog = {}
    dropped = set()
    for k in sorted(all_marks):
        try:
            g = eye.cell(k)
        except (ValueError, KeyError):
            dropped.add(k)
            continue
        if g.width != 32 or g.height != 32:
            dropped.add(k)
            continue
        catalog[k] = g
    assert set(catalog) >= co
    first = [r for r in curriculum if not dropped.intersection(r["answer"])]
    second = [r for r in tales if not dropped.intersection(marks(r) + r["answer"])]
    inputs = union(marks(r) for r in second)
    letters = sorted(
        co | inputs | union(t["answer"] for t in first + second),
        key=lambda k: bytes.fromhex(c.digest(catalog[k].rgba)),
    )
    assert len(letters) == len({catalog[k].rgba for k in letters}) <= 4093
    blind = Folio(tuple(catalog[k] for k in letters)).strip_labels()
    a = Carrier.make(symbols, blind)
    b = Carrier.receive(symbols, a.payload)
    assert not a.corrections and not b.corrections and b.ink == a.ink == blind
    assert not b.unidentified and "".join(b.characters) == "".join(letters)
    (out / "alphabet.eqg").write_bytes(a.payload)
    codes = {k: i + 1 for i, k in enumerate(letters)}
    for name, rows, source in (("coqa", first, co), ("tales", second, inputs)):
        dest = [0] + [codes[k] for k in sorted(source)]
        target = np.zeros((len(rows), s.MAXIMUM + 1), dtype="<i2")
        lengths = []
        addresses = []
        for j, r in enumerate(rows):
            val = r["answer"]
            target[j, : len(val)] = [codes[v] for v in val]
            lengths.append(len(val) + 1)
            addresses.append(r["index"] if name == "coqa" else j)
        np.savez(
            out / (name + ".npz"),
            source=np.array(dest, dtype="<i2"),
            targets=target,
            lengths=np.asarray(lengths, dtype="<i4"),
            ids=np.asarray(addresses, dtype="<i4"),
        )
    return (
        second,
        inputs,
        dict(
            letters=len(letters),
            coqa=len(first),
            stories=len(second),
            coqa_dropped=len(curriculum) - len(first),
            stories_dropped=len(tales) - len(second),
            unsupported=len(dropped),
            answer_marks=[
                sum(len(r["answer"]) + 1 for r in cohort) for cohort in (first, second)
            ],
            glyphs=c.digest(b"".join(g.rgba for g in b.ink.cells)),
            coqa_source=len(co),
            story_source=len(inputs),
        ),
    )


def verify_marks(source, info):
    rows = s.records(source, reserve.QA)
    d = tm.read("course", s.TRAIN)
    root = course.BAG / "words"

    def asset(p):
        return c.check(p, d["files"][str(p)])

    with np.load(asset(root / "index.npz"), allow_pickle=False) as data:
        pages = data["records"]
    bank = np.load(asset(course.BAG / "bank.npy"), allow_pickle=False)
    assert len(bank) == info["coqa_source"] + 1
    codes = np.memmap(asset(root / "marks"), dtype="<i2", mode="r").reshape(-1, 3)
    assert 0 < codes[:, 0].min() and codes[:, 0].max() == info["coqa_source"]
    h = hashlib.sha256()
    for r in rows:
        assert tuple(pages[r["index"], 3:5]) == (r["context"], r["page"])
        h.update(r["id"].encode())
    return h.hexdigest()


def main(pin):
    start = s.start("materials", *bindings())
    source = s.read("source", pin)
    training = list(s.records(source, reserve.FABLE))
    curriculum = list(s.records(source, reserve.QA))
    with TemporaryDirectory(dir=s.W) as tmp:
        out = Path(tmp) / DIRECTORY
        out.mkdir()
        tales, chars, info = palette(curriculum, training, out)
        assert info["stories"] >= 3000 and info["coqa"] >= 100000
        order = verify_marks(source, info)
        ids, inv, lex, address = build.table(chars, out)
        lut = build.geometry()
        np.save(out / "geometry.npy", lut)
        batch = [
            dict(
                question=x["question"],
                passage=x["passage"],
                language="en",
                collection="story",
                sites=[],
                absent=True,
            )
            for x in tales
        ]
        encoding = build.encode(batch, out / "words", ids, lex, address, lut)
        assert not (s.W / DIRECTORY).exists()
        out.rename(s.W / DIRECTORY)
    files = {
        str(p.relative_to(s.W)): c.sha(p)
        for p in sorted((s.W / DIRECTORY).rglob("*"))
        if p.is_file()
    }
    print(info, flush=True)
    s.finish(
        "materials",
        start,
        files=files,
        verified=True,
        palette=info,
        coqa=order,
        encoding=encoding,
        inventory=inv,
        source=pin,
        method=RULE,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
