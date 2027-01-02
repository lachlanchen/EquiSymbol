"""Second score implementation tested against exhaustive strings and known changes."""

from itertools import product
from rapidfuzz.distance import Levenshtein
from research.letter_parts import check as second, grade as first


def test_distance():
    texts = ["".join(s) for n in range(4) for s in product("uü ", repeat=n)]
    texts += ["á" * 65 + "ó", "ü" * 198, "漢 "]
    for a, b in product(texts, texts):
        assert second.distance(a, b) == Levenshtein.distance(a, b)


def test_location():
    page = "abc d abc"
    centres = [(i + 0.5, 0.5) if k != " " else None for i, k in enumerate(page)]
    for x in range(len(page)):
        for y in range(x + 1, len(page) + 1):
            boxes = [[x, 0, y, 1]]
            a = first.intersection(page, "abc", centres, boxes)
            assert (a["iou"] >= 0.8) == second.measure(page, "abc", boxes, centres)


def test_signed_title_draws():
    held = []
    raw = {}
    for i in range(64):
        values = {}
        for m in first.MODES:
            for j, face in enumerate(("",) if m == "typed" else second.FACES):
                correct = int(i % (j + 2) == (0 if m in ("parts", "typed") else 1))
                same = int(i % 11 == 0 and correct == 1)
                qa = dict(
                    exact=correct, located=same, total=1, f1=(i + 3 * j + correct) / 76
                )
                ledger = first.edits("ü" * int(i + 1), "ü" * int(i + correct))
                held.append(
                    dict(
                        title=i,
                        rank=i,
                        mode=m,
                        face=face,
                        qa=qa,
                        held=True,
                        camera={"p": ledger, "q": ledger}
                        if m in ("parts", "flat")
                        else None,
                    )
                )
                values[m, face] = dict(
                    **qa,
                    chars=ledger["chars"] * 2,
                    edits=ledger["edits"] * 2,
                    held=1,
                    cover=1,
                    target=1,
                )
        raw[i] = values
    summary = first.summary(held)
    _, error = second.calculate(
        {k: raw for k in second.LANG}, dict(report={k: summary for k in second.LANG})
    )
    assert error < 1e-12
