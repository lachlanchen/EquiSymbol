from io import BytesIO
import json
import pytest
from PIL import Image, ImageChops

from research.book_continuation import (
    books,
    grade,
    recount,
    review,
    study as s,
    project,
)


def test_continuous_text():
    title = "文" * 159
    a = title + "。"
    b = "辭" * 63 + "？"
    xml = f"<doc><p>{title}<small>comment</small>。</p><p>{b}</p><h1>title</h1><p>明日。</p></doc>"
    doc = books.document(xml.encode())
    chunks = list(books.segments(doc))
    assert chunks == [[(0, a), (1, b)], [(2, "明日。")]]
    assert books.chosen(chunks) == (0, a, b)
    assert books.first("山" * 158 + "。", 160, 240) == 0
    assert books.first("山" * 159 + "。』", 160, 240) == 161
    assert (
        books.paragraph(books.document("<p>問<sup>*</sup>子。</p>".encode()))
        == "問子。"
    )


def test_alternate_and_erased():
    p = [
        Image.open(BytesIO(books.print_page(*k)))
        for k in (("東。", "serif"), ("東。", "kai"), ("",))
    ]
    assert p[0].size == p[1].size == p[2].size == books.AREA
    assert ImageChops.difference(p[0], p[1]).getbbox()
    assert p[2].getextrema() == ((255, 255),) * 3
    assert (
        project.schedule([dict(variants=dict(intact=dict(ids=[1])))])[0][0].limit == 640
    )
    assert books.tile("kai", "\0") is None


def test_blind_stops_and_controls():
    n = 12
    texts = [dict(successor=str(k) * 15) for k in range(n)]
    votes = {}
    deck = []
    lines = []

    def assign(j, a, v, whole):
        card = str((j, a, v))
        deck.append(dict(work=j, arm=a, view=v, card=card, visible=str(j)))
        votes[card] = dict(
            grade="coherent" if whole else "partial", basis="Contains one more clause."
        )

    for j in range(n):
        for a in s.ARMS:
            for f in s.FACES:
                cap = j == 1 and a == "plane" and f == "kai"
                lines.append(
                    dict(
                        work=j,
                        arm=a,
                        view=f,
                        visible=str(j),
                        stop="cap" if cap else "close",
                        steps=640 if cap else 17,
                        size=len(texts[j]["successor"]),
                        clear=True,
                        answer=texts[j]["successor"],
                    )
                )
                assign(j, a, f, j < 4)
        assign(j, "genuine", "control", j < 9)
        assign(j, "donor", "control", j < 3)
    for a in s.ARMS:
        lines.append(
            dict(
                work=-1, arm=a, view="blank", steps=2, stop="close", size=1, clear=True
            )
        )
    pilot = {a: dict(passed=a != "detail", criteria=dict(long=True)) for a in s.ARMS}
    review.validate(votes, {"cards": list(votes)})
    with pytest.raises(AssertionError):
        review.validate({}, {"cards": list(votes)})
    marked = list(grade.mark(lines, texts, deck, votes))
    report = json.loads(
        json.dumps(dict(questions=len(lines), **grade.compare(marked, lines, n, pilot)))
    )
    assert report["decision"]["ink"]["replicates"]
    assert not report["decision"]["detail"]["replicates"]
    assert report["by_reader"]["plane"]["both"] == 3
    recount.count(report, lines, texts, deck, votes, pilot, marked)
    report["by_reader"]["plane"]["both"] = 4
    with pytest.raises(AssertionError):
        recount.count(report, lines, texts, deck, votes, pilot, marked)
