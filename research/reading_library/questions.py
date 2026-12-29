"""Bind the original review, local questions and reference keys separately."""

import sys
from . import editions as ed
from .study import c
from . import study as b

ORIGINAL = "fd4107c65ee1dcc3acdb7a03bd6c888ba4c55800078e85b505582d96a65d0332"
ASK = "book-questions.gz"
KEY = "book-references.gz"


def main(address_pin):
    tick, bound = ed.begin(
        "questions", b.path("editions"), b.R / "questions.py", b.S / "pages.py"
    )
    from equisymbol.document_eye import pages

    inventory = b.read("editions", address_pin)
    private = c.read(b.W / "addresses.private.json", ORIGINAL)
    order = [(k, p) for k in ed.ALL for p in inventory["books"][k]["sample"]]
    assert len(order) == 72 and [(v["edition"], v["page"]) for v in private] == order
    assert len(set(v["question"] for v in private)) == len(private)
    cues, labels = [], []
    for i, r in enumerate(private):
        q = r["question"]
        assert q and 1 <= len(q) <= 96 and all(r["answers"]) and len(r["answers"]) > 0
        pixels = b"".join(pages.bitmap(ch) for ch in q)
        cues.append(dict(i=i, edition=r["edition"], question=q, ink=c.digest(pixels)))
        labels.append(
            dict(i=i, edition=r["edition"], page=r["page"], answers=r["answers"])
        )
    tests = list(b.rows(inventory, ed.HEADINGS))
    physical = {}
    # The first stored header in each set was checked against the full original
    # page independently rendered with Poppler before this receipt.
    for i in range(0, 384, 128):
        r = tests[i]
        assert r["edition"] == ed.ENGLISH[i // 128]
        physical[r["edition"]] = dict(
            page=r["page"], head=c.digest(r["head"]), visible=True
        )
    files = {ASK: c.rows(b.W / ASK, cues), KEY: c.rows(b.W / KEY, labels)}
    assert list(c.consume(b.W / KEY, files[KEY])) == labels
    assert list(c.consume(b.W / ASK, files[ASK])) == cues
    b.publish(
        "questions",
        tick,
        bound,
        files=files,
        editions=address_pin,
        eligible=72,
        articles=9,
        english=32,
        chinese=40,
        max_length=max(len(row["question"]) for row in cues),
        physical=physical,
        authored=ORIGINAL,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
