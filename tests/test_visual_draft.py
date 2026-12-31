from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image
from radial.stream_folio import Folio, Glyph
from equisymbol import draft_reader as d
from research.visual_draft import study as s


def test_card_roundtrip():
    first = Image.new("RGB", (16, 16), "white")
    first.paste("black", (2, 4, 4, 13))
    unknown = Glyph.from_image(first.crop((0, 0, 8, 16)))
    named = d.sw.printed("文").ink.cells[0]

    class Camera:
        register = (named,)

        def read(self, images):
            picture = images[0]
            yield SimpleNamespace(
                reason=None,
                reading=SimpleNamespace(
                    original=picture,
                    visual=Folio((unknown, named)),
                    cuts=np.array(
                        [[0, 0, 8, 16, -1, 0], [8, 0, 16, 16, 0, 0]], dtype=np.int32
                    ),
                ),
            )

    pair = d.capture(Camera(), first)
    assert pair.text == "□文"
    assert pair.proposal.ink.cells[0] == unknown and pair.ink.ink.cells[0] == unknown
    assert (
        pair.record()["boxes"] == [[0, 0, 8, 16], [8, 0, 16, 16]]
        and pair.record()["proposal"]["unidentified"] == 1
    )
    assert d.sw.observe(pair.ink.payload).marks.ink == pair.ink.ink
    with pytest.raises(ValueError):
        d.capture(Camera(), "A")


def test_picture_order_and_unavailable():
    q = d.sw.observe(Image.new("RGB", (33, 37), "white"))
    p = d.sw.observe(Image.new("RGB", (42, 39), "black"))
    images, chat = d.prompt("both", q, p, "Which?", "No <|endoftext|> here.")
    assert [x.size for x in images] == [(42, 39), (33, 37)]
    assert "<|" not in chat[0]["content"][-1]["text"]
    frames, single = d.prompt("marks", q, p, "Which?", "None")
    assert not frames and len(single[0]["content"]) == 1
    with pytest.raises(ValueError):
        d.prompt("both", q, p, " ", "A")
    with pytest.raises(ValueError):
        d.prompt("other", q, p, "?", "A")


def test_design():
    rows = [
        dict(screen=i < 232, dark_ink=i % 2 == 0, group="x" if i < 232 else "y")
        for i in range(392)
    ]
    a = list(s.jobs(rows, "2b"))
    b = list(s.jobs(rows, "8b"))
    assert len(a) == 696 and len(b) == 1480
    assert [x for x in b if x[1] in s.TYPES] == a
    assert all((j - i) % 232 == 2 for i, k, j in a if k == "displaced")


def test_recount_and_intervals():
    from research.visual_draft import grade, verify

    table = []
    for i in range(17):
        r = dict(
            index=i, group=("a" if i % 3 else "b"), screen=True, arms={}, camera={}
        )
        for field in ("q", "page"):
            r["camera"][field] = grade.signal(dict(draft=None, ns=30), "a中")
        for j, arm in enumerate(s.TYPES + ("general", "switch")):
            for k, size in enumerate(("2b", "8b")):
                val = (i + 2 * j + k) % 3
                r["arms"][size + "/" + arm] = dict(
                    ns=20 + i,
                    total_ns=20 + i + j,
                    exact=int(val == 2),
                    native=0,
                    available=1,
                    stop="eos",
                    decision=arm,
                    similarity=val / 2,
                )
        table.append(r)
    totals = grade.collect(table)
    assert verify.check_subset(table, totals) == 13
    a = next(iter(totals["pairs"].values()))
    a["losses"] += 1
    with pytest.raises(AssertionError):
        verify.check_subset(table, totals)
