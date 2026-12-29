"""Bind a private workstation shelf to the verified editions, without copying them."""

import os
import sys

from equisymbol.document_eye import books
from . import study as v
from .study import b, c, ed


TITLES = {
    "ayto": "Word Origins · John Ayto",
    "jin-root": "英语词根词典 · 金正基",
    "jin-affix": "英语词缀词典 · 金正基",
    "new-oriental": "新东方英语词根词典",
    "dou": "汉字字源 · 当代新说文解字",
    "evolution-2": "汉字演变五百例 · 第2版",
    "illustrated": "图解汉字起源",
    "evolution-supplement": "汉字演变五百例及续编",
    "thousand": "细说汉字 · 1000个汉字的起源与演变",
}
STAGE = "installed"


def sources(pin):
    score = b.read("book-result", pin)
    writer = b.read("book-write", score["writer"])
    release = writer["books"]
    original = b.read("books", release)
    assert tuple(TITLES) == ed.ALL
    spec = []
    for k in ed.ALL:
        path = ed.book(k).resolve(strict=True)
        assert books.checksum(path) == original["volumes"][k]["source"]
        b.file(original, k + ".eqbook")
        spec.append([k, TITLES[k], str(path)])
    return dict(format="EquiSymbol/Books/1", release=release, sources=spec)


def main(pin):
    t, linked = v.begin(
        STAGE,
        v.R / "install.py",
        b.S / "books.py",
        b.S / "library.py",
        b.path("book-write"),
        b.path("book-result"),
        b.path("books"),
    )
    os.umask(0o077)
    info = sources(pin)
    config = books.COLLECTION
    assert config.parent.samefile(b.W) and (config.parent.stat().st_mode & 0o077) == 0
    if not config.exists():
        c.save(config, info)
    assert not config.is_symlink() and c.read(config) == info
    chosen = books.personal()
    n = books.checked(chosen)
    assert n == 5657 and len(chosen) == 9
    assert all(x.pdf.samefile(ed.book(k)) for k, x in zip(ed.ALL, chosen, strict=True))
    v.publish(
        STAGE,
        t,
        linked,
        book_result=pin,
        books=info["release"],
        volumes=len(chosen),
        pages=n,
        bytes=sum(x.cache.stat().st_size for x in chosen),
        source_bytes=sum(x.pdf.stat().st_size for x in chosen),
        personal_manifest=c.sha(config),
        permissions=oct(config.stat().st_mode & 0o777),
        copies=0,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
