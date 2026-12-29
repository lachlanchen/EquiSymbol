"""Long desk examples. Independent of the learning and release programs."""

import sys
import tarfile
from pathlib import Path

from research.paired_support.browser import TEXT, examples
from research.visual_reading.reserve import Print, encode

from .study import c

LIBRARY = Path("../ImagizedLanguageModel/data")
ENGLISH = LIBRARY / "raw/pg19-optical/train/10093.txt"
CHINESE = LIBRARY / "external/classical_modern_v1/archive.tar.gz"
PINS = {
    ENGLISH: "4c40165bc4a82c3062666811bb5461c83cae455ca0ac9310a34d5a42ce6f2415",
    CHINESE: "dd5c20960f224b6f8cb18a077e546f57f7509c0524d0ab70722d455bcb73c62c",
}
EXTRACTS = {
    "为政篇": "2c7710429f73c79335eab2aaa27a144ec9ebceba7984df3e39b8ce135c7c25b6",
    "乡党篇": "9ea0e4a7ec309ecf2779b791e8abe211c9da5993b74871fb5284fe260471e7f9",
}
SOURCE = Path("evidence/stream-v1/reading-windows/application-sources.json")


def books():
    c.verify(PINS)
    en = " ".join(ENGLISH.read_text(encoding="utf8").split())
    zh = []
    with tarfile.open(CHINESE, "r|gz") as book:
        for entry in book:
            if "/论语/" in entry.name and entry.name.endswith("/source.txt"):
                key = entry.name.split("/")[-2]
                span = book.extractfile(entry).read()
                assert c.digest(span) == EXTRACTS[key]
                zh.append(" ".join(span.decode("utf-8-sig").split()))
                if len(zh) == len(EXTRACTS):
                    break
    return {"en": en[2000:6000], "zh": " ".join(zh)}


def passages():
    texts = books()
    for id, lang, version, text, questions in examples():
        long = id in ("notebook", "reading")
        book = texts[lang][int(long) * 160 :]
        q, key = questions[0]
        if long:
            prefix = book[:1216] + " "
            suffix = ""
        else:
            j = 960 - len(q) - len(key) // 2
            offset = j - text.index(key) - 1
            prefix = book[:offset] + " "
            suffix = " " + book[offset : offset + 330]
        p = prefix + text + suffix
        assert 1100 <= len(p) <= 1800 and all(
            p.count(y) == 1 for q, y in questions if y
        )
        if not long:
            assert p.index(key) < 960 - len(q) < p.index(key) + len(key)
        yield id, lang, version, p, questions


def pixels(p, lang):
    page, _ = Print(lang).print(p)
    return {k: encode(page, k) for k in ("clean", "jpeg")}


def identities():
    catalog = []
    for name, lang, variant, p, items in passages():
        photo = pixels(p, lang)
        row = dict(
            name=name,
            language=lang,
            variant=variant,
            source=c.digest(p),
            marks=len(p),
            pixels={k: c.digest(v) for k, v in photo.items()},
            questions=[c.digest(q) for q, _ in items],
            targets=[
                None if y is None else [p.index(y), p.index(y) + len(y)]
                for _, y in items
            ],
            boundary=960 - len(items[0][0]),
        )
        catalog.append(row)
    assert len(catalog) == 8
    return dict(
        sources={str(k): v for k, v in PINS.items()},
        members=EXTRACTS,
        notices=TEXT,
        examples=catalog,
    )


if __name__ == "__main__":
    d = identities()
    if sys.argv[1:] == ["register"]:
        print(c.save(SOURCE, d))
    else:
        assert c.read(SOURCE) == d
        print(c.sha(SOURCE))
