from io import BytesIO
from zipfile import ZipFile
from radial.stream_shaping import Shaper
from research import (
    grade_stream_shaped as grade,
    print_stream_shaped as screen,
    reserve_stream_shaped as source,
)


def test_round_robin():
    # A later question in one language shares the same article as a higher
    # ranked question in another. A training hit also disqualifies one row.
    sample = [dict(language=k, group=t, rank=t) for k in ("ar", "de", "hi") for t in "abcdef"]
    counts, kept = screen.choose(sample, [r["group"] == "f" for r in sample])
    assert [x["language"] for x in kept] == ["ar", "de", "hi", "ar", "de"]
    assert [x["group"] for x in kept] == list("abcde")
    assert counts["de"] == dict(eligible=5, shared=3, enrolled=2)


def test_positions_over_same_visible_answer():
    engine = Shaper()
    text = "Å Å office"
    question = "नाम?"
    x, q = engine(text), engine(question)
    offset = x.offsets
    values = [[s] for s in ("Å", "ffi")]
    auth = dict(
        offsets=list(offset), answers=[{k: source.occurrences(x, k) for k in terms} for terms in values]
    )
    entry = dict(context=text, ink=x.fingerprint)
    doc = grade.labels(engine, entry, auth)
    with ZipFile(BytesIO(), "w") as z:
        for item in (q, x, q):
            screen.frame(z, item.cells)
        assert len(z.namelist()) == 2
        assert screen.resolve(z, dict(question=q.fingerprint, source=x.fingerprint)) == (
            q.cells,
            x.cells,
        )

    def at(n):
        wire = x.cells.take([n])
        return dict(left=n, right=n + 1, stop="edge", sha256=wire.fingerprint, anonymous=[0])

    assert grade.mark(doc, 0, at(0))["exact"]
    assert grade.mark(doc, 0, at(2))["collision"]
    assert grade.mark(doc, 0, at(2))["normalized"]
    assert not grade.mark(doc, 0, at(2))["exact"]
    assert grade.mark(doc, 1, at(5))["exact"]
    assert grade.mark(doc, 1, at(0))["other"]
    assert not grade.decision(grade.table([]))["pass_transfer"]
    rows = [
        dict(
            doc=i,
            slot=j,
            arms={
                k: grade.mark(doc, j, at([0, 5][j] if k == "pages" else 2))
                for k in grade.run.transfer.KEYS
            },
        )
        for i in range(32)
        for j in range(2)
    ]
    assert grade.decision(grade.table(rows))["pass_transfer"]
    assert not grade.decision(grade.table(rows[:-2]))["pass_transfer"]
    assert grade.table(rows)["measures"]["fast"]["collision"] == 32


def test_original_orientation():
    painter = Shaper()
    text = "سلام و سلام"
    question = painter(text)

    class Unnamed:
        @staticmethod
        def known(cell):
            return None

    with ZipFile(BytesIO(), "w") as out:
        line = screen.line(painter, out, Unnamed(), text, question.fingerprint, len(question.cells))
    total = screen.aggregate([{"measurements": [line]}])
    assert total["lines"] == 1 and total["rtl"] > 5 and total["ink_relative_error"] < 0.01
    assert total["anonymous"] == total["cells"]
