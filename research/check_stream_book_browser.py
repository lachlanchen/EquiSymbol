"""Compare four real browser downloads with all illustrated paragraphs in the Chinese EPUB."""

from pathlib import Path
from base64 import b64decode
from io import BytesIO
import time
from zipfile import ZipFile
from PIL import Image
from research.stream_legend import sha, read, write
from research.stream_context_material import joint
from research.stream_inline_material import BOOK, SOURCE
from research.emit_stream_inline import cpu, receipt
from radial.stream_exchange import loads
from radial.stream_book_input import browse
from radial.stream_publication import Book

P = Path("evidence/stream-v1/inline/source")
D = Path(".local/stream-v1/studio")
CROSS = "ea00703dd4cb247a2c65150e77914250a6c7736bac8bf29a0ff0056e3d239b20"
QUESTIONS = [
    ("first", "", True, 0),
    ("next", "", True, 1),
    ("water", "水", True, 0),
    ("alltext", "水", False, 0),
]


def main():
    begin = time.perf_counter()
    cg = cpu()
    assert __debug__ and sha(P / "result.json") == CROSS and read(P / "result.json")["agreement"]
    assert sha(BOOK) == SOURCE
    j, _ = joint()
    content = BOOK.read_bytes()
    book = Book.epub(content)
    z = ZipFile(BOOK)
    drawings = [i for i, m in enumerate(book.entries) if m.sources]
    counts = 0
    total = 0
    distinct = set()
    for i in drawings:
        block = book.at(i, j.alphabet.spelling.tiles)
        v = j.read(block.tape(j))
        assert v.cells.project() == block.entry.text
        for cue, (idx, _) in zip(block.pictures, v.objects, strict=True):
            with Image.open(BytesIO(z.read(cue.file))) as art:
                assert art.convert("RGBA").tobytes() == v.cells.cells[idx].rgba and idx == cue.index
            distinct.add(cue.glyph)
            counts += 1
        total += len(v.cells)
    rows = []
    for rec, (name, term, pictures, start) in zip(read(D / "book-browse.json"), QUESTIONS, strict=True):
        r = browse(j, content, term=term, pictures=pictures, start=start)
        file = D / f"volume-{name}.eqg"
        data = file.read_bytes()
        assert data == b64decode(r["eqg"]) and rec["id"] == name
        decoded = j.read(loads(data, j))
        assert (
            decoded.cells.fingerprint == rec["state"]["sha256"]
            and list(decoded.addresses) == rec["state"]["addresses"]
        )
        assert len(decoded.objects) == len(r["sources"])
        assert rec["indicator"] == f"{start+1} / {r['matches']}"
        rows.append(
            dict(
                id=name,
                index=r["index"],
                download=sha(file),
                matches=r["matches"],
                pictures=len(decoded.objects),
                unique=len({k for _, k in decoded.objects}),
                positions=len(decoded.cells),
                bytes=len(data),
            )
        )
    out = P / "desktop.json"
    files = [
        "radial/stream_desk.py",
        "radial/stream_book_input.py",
        "radial/desk/index.html",
        "radial/desk/desk.css",
        "radial/desk/desk.js",
        "radial/stream_publication.py",
        "research/check_stream_book_browser.py",
    ]
    write(
        out,
        dict(
            bindings={p: sha(p) for p in files},
            evidence=CROSS,
            source=SOURCE,
            records=sha(D / "book-browse.json"),
            screenshot=sha(D / "desk-book.png"),
            actual=rows,
            blocks=len(drawings),
            occurrences=counts,
            distinct=len(distinct),
            positions=total,
            cost=receipt(cg, begin),
        ),
    )
    print("closed", sha(out), counts, len(drawings), len(distinct), total)


if __name__ == "__main__":
    main()
