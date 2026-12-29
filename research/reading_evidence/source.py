"""Only ranked page addresses and photographed queries enter the visual choice."""

from equisymbol.document_eye import library, paths
from research.reading_paths import questions, rank, write
from research.reading_shelf import native
from research.long_documents import rank as other
from . import study as u
from .study import p, d

SHARED = (
    u.R / "source.py",
    p.R / "questions.py",
    p.R / "rank.py",
    p.R / "write.py",
    p.R / "encode.py",
    p.path("questions"),
    p.path("rank"),
    p.b.path("books"),
    d.R / "rank.py",
    d.R / "native.py",
    d.R / "encode.py",
    d.path("rank"),
    d.path("native"),
    d.path("reservation"),
    d.path("vectors"),
    u.S / "evidence.py",
    u.S / "library.py",
    u.S / "pages.py",
    u.S / "paths.py",
    u.S / "volume_store.py",
    "research/reading_shelf/native.py",
    *write.COMPANION,
)


def intake(books_pin, pdf_pin):
    old = p.b.read("books", p.BOOKS)
    order = p.read("rank", books_pin)
    assert order["questions"] == u.BOOKS and order["modes"] == list(p.METHODS)
    book_q = p.rows(p.read("questions", u.BOOKS), questions.ASK)
    tags = p.rows(order, rank.VOTES)[968:1040]
    ranks = p.arrays(order, rank.DATA)["within"]
    pdf_order = d.read("rank", pdf_pin)
    assert pdf_order["reservation"] == u.PDFS
    _, owner, sources, records, docs = other.inputs(pdf_order["vectors"])
    assert (
        owner["reservation"] == u.PDFS
        and owner["reader"] == order["observer"] == old["reader"]
    )
    pdf_ranks = d.rows(pdf_order, other.RANKINGS)
    cases = []
    assert len(book_q) == len(tags) == 72
    for i, (q, t) in enumerate(zip(book_q, tags, strict=True)):
        b, i0 = divmod(i, 8)
        book = p.ALL[b]
        assert q["i"] == i and t["i"] == 456 + i and t["book"] == q["edition"] == book
        lo, hi = order["starts"][book]
        first = paths.order(ranks[456 + i, p.METHODS.index("picture"), : hi - lo]) + 1
        assert sorted(first) == list(range(1, hi - lo + 1))
        cases.append(
            dict(
                i=i,
                kind="books",
                group=b,
                row=i,
                text=q["question"],
                ink=t["ink"],
                top=first[:5].tolist(),
                other=b * 8 + (i0 + 1) % 8,
            )
        )
    assert len(pdf_ranks) == 112 and len(records) == len(docs) == 64
    for (item, q), r in zip(
        ((x, q) for x in records for q in x["questions"]), pdf_ranks, strict=True
    ):
        assert (
            item["group"] == r["group"]
            and r["row"] == q["row"]
            and q["ink"] == r["query"]
        )
        first = r["results"]["picture"]["order"]
        assert sorted(first) == list(range(1, item["count"] + 1))
        i = len(cases)
        cases.append(
            dict(
                i=i,
                kind="reports",
                group=r["group"],
                row=q["row"],
                text=q["text"],
                ink=q["ink"],
                top=first[:5],
                other=72 + (i - 72 + 1) % 112,
            )
        )
    assert len(cases) == 184 and all(
        c["ink"] != cases[c["other"]]["ink"] for c in cases
    )
    return cases, old, owner, records, docs


def volumes(eye, packets):
    cases, old, owner, records, docs = packets
    lib = native.restored(eye, old)
    for i, v in enumerate(lib.volumes):
        yield v, cases[i * 8 : i * 8 + 8]
    del lib
    for entry, doc in zip(records, docs, strict=True):
        vol = library.Volume.open(
            eye, d.document(entry), cache=d.file(owner, doc["name"])
        )
        assert vol.directory["restored"] and list(vol.identities) == doc["images"]
        yield vol, [x for x in cases[72:] if x["group"] == entry["group"]]
