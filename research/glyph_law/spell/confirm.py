"""Pass original emitted answer sheets, byte for byte, through the compact command."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import subprocess

from equisymbol import spell, printable
from equisymbol.continuation import History
from equisymbol.lessons import concatenate, print_answer, quote_answer
from radial.stream_folio import Glyph, Folio
from radial.stream_written_page import boundary
from research.glyph_law.spell import compile as maker, pack, score, verify
from research.stream_legend import sha, read, write


def proof(record, reference):
    if not record or not reference or sha(pack.OUT) != record:
        raise ValueError("Require encoded stream and assessment")
    c = read(pack.OUT)
    pack.require(c["source"])
    assert c["protocol"] == pack.SPEC and c["code"] == sha(pack.__file__)
    assert c["data"] == printable.PIN == sha(pack.BINARY)
    stats = maker.PUBLIC / "original.json"
    if sha(stats) != reference:
        raise ValueError("Original comparison changed")
    grades = read(stats)
    assert grades["audit"] == c["source"] and grades["code"] == sha(score.__file__)
    return grades


def verify_tables(book, ref):
    begin = perf_counter()
    alphabet = printable.alternatives()
    sizes = tuple(map(len, alphabet.values()))
    table = pack.BINARY.read_bytes()
    digits = printable.decode(sizes, table)
    assert printable.encode(sizes, digits) == table
    ink = spell._get("pen/paint.u8")
    n = 0
    for i in range(0, len(ink), 256):
        mark = ink[i : i + 256]
        a, b = book.stamp(mark), ref.stamp(mark)
        assert a.candidates == b.candidates and a.compatible == b.compatible and a.learned is None
        n += len(a.candidates)
    assert n == 37951 and len(ink) == 37729 * 256
    return dict(names=n, drawings=37729, compare_seconds=perf_counter() - begin)


def cli_one(tag, h, book, ref):
    a, b = book.read(h), ref.read(h)
    assert a.text() == b.text() and [r.candidates for r in a.cells] == [r.candidates for r in b.cells]
    expected = [r.compatible for r in a.cells]
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for k, raw in h.files().items():
            (folder / k).write_bytes(raw)
        first = perf_counter()
        log = subprocess.run(
            [sys.executable, "-m", "equisymbol.printable", tmp],
            check=True,
            capture_output=True,
            timeout=90,
        )
        elapsed = perf_counter() - first
        parsed = json.loads(log.stdout)
        assert parsed["text"] == a.text()
        assert [z["display"] for z in parsed["cells"]] == expected
        assert [tuple(z["possible"]) for z in parsed["cells"]] == [z.candidates for z in b.cells]
        assert History.load(folder) == h
    return dict(
        task=tag,
        ink=h.visual.fingerprint,
        digest=sha256(log.stdout).hexdigest(),
        cells=len(expected),
        unavailable=expected.count(None),
        wall_seconds=elapsed,
    )


def main(record, reference):
    begin = perf_counter()
    cg = maker.data.bounds(8, False)
    out = pack.ROOT / "result.json"
    if out.exists():
        raise FileExistsError(out)
    grades = proof(record, reference)
    origin = perf_counter()
    book = printable.Printable()
    loaded = perf_counter() - origin
    ref = spell.Speller()
    same = verify_tables(book, ref)
    selected = {}
    arms, n, data, _ = score.inputs("original", grades["source"])
    assert arms[0] == "shared" and n == 512
    tally = Counter()
    for j, (query, truth, old, item, *_) in enumerate(data):
        assert query["id"] == old["id"] == item["id"]
        g = truth["corpus"] + "_" + truth["direction"]
        tally[g] += 1
        if g in selected and g + "_copy" in selected:
            continue
        r = score.base.grade.gen
        ans = r.record.read(r.page(query).page, item["reply"])
        assert old["outputs"]["shared"]["ink"] == ans.cells.fingerprint
        history = History(ans.cells, tuple(boundary(ans.parts)["events"]))
        selected.setdefault(g, (j, history))
        if any(isinstance(event, int) and not isinstance(event, bool) for event in history.events):
            selected.setdefault(g + "_copy", (j, history))
    assert len(tally) == 4 and all(v == 512 for v in tally.values())
    missing = [g for g in tally if g + "_copy" not in selected]
    sign = Glyph(
        13,
        15,
        bytes(
            (x, y, 64 + ((x * y) % 159), 255)[i] for y in range(15) for x in range(13) for i in range(4)
        ),
    )
    history = concatenate(quote_answer(Folio((sign,)), 0, 1), print_answer("字"))
    assert book.read(history).cells[0] == spell.COPY
    results = [dict(row=i, **cli_one(tag, h, book, ref)) for tag, (i, h) in selected.items()]
    results.append(cli_one("unknown", history, book, ref))
    assert results[-1]["unavailable"] == 1
    cost = maker.data.receipt(cg, begin)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    files = {name: len(spell._get(name)) for name in spell.PINS if name != "spell/readings.bin"}
    files[str(printable.CHOICES)] = pack.BINARY.stat().st_size
    write(
        out,
        dict(
            code=sha(__file__),
            reader=sha(printable.__file__),
            verification=sha(verify.__file__),
            compiled=record,
            reference=reference,
            restore_seconds=loaded,
            assets=files,
            total=sum(files.values()),
            verified=same,
            examples=results,
            no_copy=missing,
            cost=cost,
        ),
    )
    print("terminal", sha(out), len(results), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
