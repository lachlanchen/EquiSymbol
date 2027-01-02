"""Native citation and refusal checks. Fixtures use no assessment pages or fitted weights."""

from pathlib import Path
import pytest
from PIL import Image
from radial.stream_folio import Glyph, Folio
from equisymbol.paired_stream import PairedStrip
from equisymbol.reading_tables import desk, identity, interface, selector, stream
from equisymbol.studio_ink.typeset import literal
from equisymbol.field_studio import interface as original, release
from equisymbol.letter_parts.port import show_pair
from research.reading_tables import grade, jobs, emit
from types import SimpleNamespace


def fake(row_col):
    # Isolate the transport of a preselected address in both layers.
    def decision(form, query):
        return selector.Result(row_col, "selected" if row_col else "no_key", {})

    return SimpleNamespace(predict=decision)


def sample():
    g = Glyph.from_image(Image.new("RGBA", (23, 22), (205, 50, 160, 230)))
    chars = literal("Name\tSymbol\nCity\t").original.cells
    pair = PairedStrip(Folio(chars + (g,)), Folio(chars + (g,)))
    return stream.obtain(None, pair.eqr)


def test_pair():
    grid = sample()
    q = show_pair(literal("Symbol for City?").eqr, "test", None)
    out = desk.answer(grid, q, fake((1, 1)))
    assert out.reply.text == identity.GAP
    assert out.reply.eqr == out.citation.eqr
    assert out.report["bounds"] == grid.rows[1][1].span
    assert PairedStrip.loads(out.reply.eqr) == PairedStrip.loads(grid.doc.eqr).select(
        *out.report["bounds"]
    )
    assert desk.answer(grid, q, fake(None)).report["status"] == "declined"


def test_empty_fields():
    assert stream.grid("X\tY\nArea\t ")[1][1].text == ""
    assert not grade.good("none", "-", "office")
    assert grade.good("—", "—", "office")
    assert not grade.good("9145", "91 45 22", "local")
    assert grade.good("９１４５", "91 45", "local")
    assert not grade.good("Blvd", "Blvd.", "address")


def test_interface():
    raw = Path("equisymbol/studio_ink/ui/studio.js").read_bytes()
    body = interface.client(original.client(raw, release.ACTIVE), True)
    assert b"table-action" in body and b"TABLE_TRIAL" not in body
    assert b"Select one" in body or b"gridCheck" in body
    assert "document.write(" not in body.decode()
    with pytest.raises(ValueError):
        interface.client(b"")


def test_job_order():
    request = dict(
        id="case",
        text="Name\tCode\nA\t1\nB\t2",
        request="Code for B?",
        screen="first",
        lang="en",
        collection="hall",
    )
    assert jobs.change(request["text"]) == "Code\tName\n2\tB\n1\tA"
    assert jobs.change(jobs.change(request["text"])) == request["text"]
    for arm, n in (("table", 4), ("page", 2), ("quick", 2)):
        plan = list(emit.plan(arm, [request]))
        assert len(plan) == n and all(v[0] == request for v in plan)


def test_authentic_control():
    boxes = [(4, 6, 8, 12), (8, 6, 11, 12)]
    header = dict(
        screen="s",
        view="picture",
        arm="page",
        id="q",
        source="s",
        trace=dict(
            picture=dict(cuts=boxes),
            status="complete",
            bounds=(0, 1),
            writing=dict(stop="eos"),
        ),
        streams=dict(answer="z", citation="m"),
        text=dict(input="52", answer="5"),
    )
    gold = dict(
        dataset="wiki",
        typed="n\tz\n2\t5",
        unit=1,
        row=0,
        role="value",
        different=False,
        field=(1, 1),
        key=(1, 0),
        origin="s",
        label="5",
        box=[3, 1, 10, 24],
    )
    assert grade.grade(header, gold)["numbers"]["located"]
    wrong = grade.grade(header, dict(gold, box=[18, 15, 35, 59]))
    assert wrong["numbers"]["correct"] and not wrong["numbers"]["located"]
    missing = grade.grade(dict(header, error="ValueError"), gold)
    assert missing["numbers"]["error"] and not missing["numbers"]["located"]


def test_district_resampling():
    a = {(1, 0): dict(both=1), (1, 1): dict(both=1), (2, 0): dict(both=0)}
    b = {k: dict(both=0) for k in a}
    score = grade.compare(a, b)
    assert (
        score["total"] == 3 and score["gains"] == 2 and score["interval"] == [0.0, 1.0]
    )
    assert score["delta"] == 2 / 3
