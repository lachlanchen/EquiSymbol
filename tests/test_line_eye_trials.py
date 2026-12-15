"""Address, missing-observation and clustered-pair fixtures. No held questions."""

import json
from hashlib import sha256
from PIL import Image, ImageDraw
import pytest

from radial.ilm.library import Reference
from radial.ilm.language import Copy
from radial.stream_scroll import Address
from radial.stream_folio import Glyph, png
from equisymbol.lines import Decision, Reading, _packed
from research.line_eye import run, measures, compare


def test_family_pairs():
    rows = []
    for i in range(10):
        for j in range(2):
            x = dict(predict=dict(working=dict(title=True)), symbol=dict(working=dict(title=j == 0)))
            rows.append(dict(unit=i, index=i * 2 + j, answers=x))
    score = compare.pairs(rows, "predict", "symbol", "title")
    assert score["units"] == 10 and score["observations"] == 20 and score["gain"] == 10
    assert score["bounds"] == [0.5, 0.5] and score["first_gain"] == 1
    with pytest.raises(AssertionError):
        compare.pairs(rows[:-1], "predict", "symbol", "title")


def test_no_omissions():
    audit = object.__new__(measures.Audit)
    audit.lookup = {}
    a = audit.scores("？甲 乙", None, None, None, {"status": "No lines detected"})
    assert a["direct"]["errors"] == 4 and a["direct"]["compact_errors"] == 3
    assert a["working"]["exact"] is False
    assert measures.subtract([32, ord("人"), 32], [-1, ord("人")]) == 2


def test_audit_sees_both_pictures():
    im = Image.new("RGBA", (24, 24), "white")
    ImageDraw.Draw(im).ellipse((2, 3, 20, 19), fill="black")
    observed = Glyph.from_image(im)
    blank = Glyph.from_image(Image.new("RGB", (5, 5), "white"))
    token = Glyph.from_image(Image.new("RGB", (5, 5), "magenta"))
    tape = _packed((observed,))
    tape.doc.index[0].update(
        kind="image",
        original=0,
        origins=[0],
        line=0,
        source=sha256(im.tobytes()).hexdigest(),
        boxes=[(0, 0, 24, 24)],
    )
    choice = Decision(0, 5, 8, 1.0, 0.0, (), None, 1.0, 1, False)
    q = Reading(tape, (choice,), (blank, token))

    class Reader:
        def select(self, stream):
            a = Address(0, 1)
            return Reference(
                stream.visual,
                Copy(stream.fingerprint, a.pack(), a.cells(stream.cells).fingerprint),
                1.0,
                0.0,
            )

    class Eye:
        def local(self, _):
            return q

        def refine(self, r):
            return r

    row = json.loads(json.dumps(run.measure(Reader(), Eye(), "browser", png(im))))
    row = dict(**run.signature("browser", 5, "regular", sha256(png(im)).hexdigest()), **row)
    assert row["index"] == 5 and row["rectangles"][0][0] == 0
    audit = object.__new__(measures.Audit)
    target = measures.cell_hash(token)
    audit.lookup = {target: ord("Y")}
    audit.symbols = [measures.cell_hash(blank), target]
    audit.forms = lambda s: (target,)
    a = audit.scores("Y", target, None, im, row)
    assert a["working"]["title"] and a["working"]["full"] and a["direct"]["exact"]
    row["rectangles"][0][1][0][2] = 23
    with pytest.raises(AssertionError):
        audit.scores("Y", target, None, im, row)
