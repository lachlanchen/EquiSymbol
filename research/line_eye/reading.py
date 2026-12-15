"""Continuous press check on validation documents, with all positions and fallback failures retained."""

from collections import Counter
from hashlib import sha256
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys

from fontTools.ttLib import TTFont
from PIL import ImageFont, features

from research import stream_crop_material as crop
from research.emit_stream_inline import cpu, receipt
from research.line_eye import material, train, sources as data
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write

NOTE = data.PUBLIC / "paragraphs.json"
RAW = data.LOCAL / "paragraphs.zip"
TEXT = data.LOCAL / "paragraphs.jsonl.gz"


def binding(pin):
    if not pin or pin != train.PLAN:
        raise ValueError("Need registered plan")
    assert data.bindings()["plan"] == data.DESIGN
    return dict(
        source=sha(__file__),
        press=material.settings()["source"],
        reg=pin,
        train=train.TRAIN,
        protocol=sha(data.PUBLIC / "protocol.md"),
        program=sha(crop.__file__),
        render=data.old.bindings()["script"],
        fonts=data.old.bindings()["fonts"],
        alphabet=sha(material.PLATE),
        pillow=features.version("pil"),
    )


def walk():
    old = None
    for row in crop.sample():
        if row["collection"] != old:
            old = row["collection"]
            corpus = crop.flow.Corpus(old, "fit")
        prefix = crop.document(corpus, row)
        text = " ".join(prefix[:512].split())
        assert text
        yield row, text


def prepare(pin):
    start = perf_counter()
    root = cpu()
    assert not any(p.exists() for p in (RAW, TEXT, NOTE))
    bound = binding(pin)
    assert pin == bound["protocol"]
    meta = material.verify(train.TRAIN)
    train_ids = {p["identity"] for p in meta["documents"]}
    assert len(train_ids) == 6656
    train_prefixes = set()
    held = []
    for row, text in walk():
        if row["validation"]:
            assert row["identity"] not in train_ids
            held.append((row, text))
        elif row["identity"] in train_ids:
            train_prefixes.add(material.canonical(text))
    assert len(held) == 312 and len(set(q["identity"] for q, _ in held)) == len(held)
    alphabet = set(material.support())
    rows = []
    labels = []
    for i, (row, text) in enumerate(held):
        key = sha256(text.encode()).hexdigest()
        rows.append(
            dict(
                index=i,
                source=row["identity"],
                group=row["collection"],
                address=row["address"],
                key=key,
                duplicate=material.canonical(text) in train_prefixes,
                count=len(text),
                spaces=text.count(" "),
                outside=sum(c not in alphabet for c in text),
                views={},
            )
        )
        labels.append(dict(index=i, key=key, text=text))
    assert set(Counter(row["group"] for row in rows).values()) == {24}
    digests = set()
    fonts = {}
    with ZipFile(RAW, "x") as z:
        for name, path in data.old.FONTS.items():
            face = ImageFont.truetype(path, 32, index=2)
            with TTFont(path, fontNumber=2) as f:
                covered = {i for i, n in f.getBestCmap().items() if f.getGlyphID(n)}
            fstats = Counter()
            for label, row in zip(labels, rows, strict=True):
                text = label["text"]
                png, n = data.old.print_page(text, face)
                key = sha256(png).hexdigest()
                if key not in digests:
                    z.writestr(ZipInfo(key + ".png"), png)
                    digests.add(key)
                missing = sum(ord(c) not in covered for c in text)
                fstats.update(
                    images=1, lines=n, cells=len(text), missing=missing, affected=int(missing > 0)
                )
                row["views"][name] = dict(png=key, missing=missing, lines=n)
            fonts[name] = dict(fstats)
            print("printed", name, fstats, flush=True)
    ref = save_rows(TEXT, labels)
    assert list(load_rows(TEXT, ref)) == labels
    cost = receipt(root, start)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"] and binding(pin) == bound
    write(
        NOTE,
        dict(
            bindings=bound,
            cases=rows,
            pixels=sha(RAW),
            references=ref,
            statistics=fonts,
            distinct=len(digests),
            outside=sum(r["outside"] for r in rows),
            duplicates=sum(r["duplicate"] for r in rows),
            cost=cost,
        ),
    )
    print("secured", sha(NOTE), cost, flush=True)


def pages(pin):
    if not pin or sha(NOTE) != pin:
        raise ValueError("Require paragraph receipt")
    info = read(NOTE)
    assert (
        binding(train.PLAN) == info["bindings"]
        and sha(RAW) == info["pixels"]
        and len(info["cases"]) == 312
    )
    with ZipFile(RAW) as z:
        for i, r in enumerate(info["cases"]):
            assert i == r["index"]
            for name in data.old.FONTS:
                a = r["views"][name]
                raw = z.read(a["png"] + ".png")
                assert sha256(raw).hexdigest() == a["png"]
                yield i, name, a["png"], raw


if __name__ == "__main__":
    prepare(*sys.argv[1:])
