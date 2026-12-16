from dataclasses import replace
import itertools
import pytest
from PIL import Image
from equisymbol.layout import LineInput, paragraph
from equisymbol.lines import Decision, Reading
from radial.ilm.language import Tape
from radial.stream_scroll_input import Document
from radial.stream_folio import Folio, Glyph


def image(i):
    return Glyph.from_image(Image.new("RGB", (6, 7), (12, 23, i)))


def mock(rows):
    obs = tuple(image(i) for i in range(len(rows)))
    records = tuple(
        dict(
            kind="image",
            line=r,
            start=i,
            stop=i + 1,
            visual=Folio((obs[i],)).fingerprint,
            boxes=[(2 * i, 2 * r, 2 * i + 6, 2 * r + 7)],
            origins=[i],
        )
        for i, r in enumerate(rows)
    )
    tape = Tape(Document(obs, records, (None,) * len(rows)))
    hit = Decision(2, 2.0, 6.0, 0.8, 0.0, (), 1, 0.7, 1, True)
    return Reading(
        tape,
        tuple(replace(hit, local=None if i % 2 else 1) for i in range(len(rows))),
        (image(245), image(255)),
    )


def test_breaks_have_no_optical_origin():
    input = LineInput()
    newline = input.stream("\n").cells[0]
    view = mock((0, 0, 2, 3, 3))
    assert paragraph(view, view="flat").working == view.working
    a = paragraph(view)
    assert a.working.cells == (image(255), image(1), newline, image(255), newline, image(3), image(255))
    assert a.original.cells == (image(0), image(1), newline, image(2), newline, image(3), image(4))
    assert all(v is None for v in a.working.doc.readings)
    assert all(p["kind"] == "stream" for p in a.working.doc.index)
    assert paragraph(view, view="cuts").working.cells == a.original.cells
    assert [v.get("between") for v in a.original.doc.index if v["kind"] == "layout"] == [(0, 2), (2, 3)]
    source = a.quote(1, 6)
    changed = a.replace(3, image(92))
    assert changed.quote(1, 6).visual == source.visual
    assert changed.working.cells[3] == image(92)
    assert [r.get("optical") for r in source.origin] == [1, None, 2, None, 3]
    assert [r.get("box") for r in source.origin] == [
        (2, 0, 8, 7),
        None,
        (4, 4, 10, 11),
        None,
        (6, 6, 12, 13),
    ]
    assert a.restore(_quotation(a, 1, 6)).visual == source.visual


def _quotation(a, start, stop):
    from radial.ilm.quotation import quote

    return quote(a.working, start, stop)


def test_lines_keep_all_addresses_across_arbitrary_chunk_transitions():
    for n in range(1, 7):
        for jumps in itertools.product((0, 1, 5), repeat=n - 1):
            lines = tuple(itertools.accumulate((0, *jumps)))
            m = mock(lines)
            scene = paragraph(m)
            assert len(scene) == n + sum(bool(x) for x in jumps)
            pos = [i for i, v in enumerate(scene.hits) if v is not None]
            assert tuple(scene.working.cells[p] for p in pos) == m.working.cells
            assert tuple(scene.original.cells[p] for p in pos) == m.original.cells


def test_mixed_request_measured_once_in_both_fields():
    measured = mock((3, 4))
    calls = []

    class Reader:
        def read(self, source, *, match):
            calls.append((source.size, match))
            return measured

    layer = LineInput(reader=Reader())
    photo = Image.new("RGB", (30, 20), "black")
    pic = layer.prepare(photo)
    assert layer.prepare(image(7), pic, "A").original.cells[1:-1] == pic.original.cells
    assert layer.stream(pic).cells == pic.working.cells
    assert layer.stream(pic.working.visual.framed()).cells == pic.working.cells
    assert layer.stream(measured).cells == pic.working.cells
    assert len(layer.stream("A", image(7))) == 2
    assert calls == [((30, 20), True)]
    cuts = LineInput(reader=Reader(), view="cuts")
    assert cuts.prepare(photo).working.cells == pic.original.cells
    assert calls[-1] == ((30, 20), False)


def test_all_short_ambiguity_counts_match_actual_emissions():
    from collections import Counter
    from equisymbol.layout import measure_breaks

    mark = LineInput().stream("\n").cells[0]
    plain = image(77)
    seen = 0
    # All 2^n fixed binary payloads crossed with all 2^(n-1) line maps.
    for n in range(1, 7):
        for cells in itertools.product((mark, plain), repeat=n):
            group = []
            for jumps in itertools.product((0, 1), repeat=n - 1):
                ids = tuple(itertools.accumulate((0, *jumps)))
                r = mock(ids)
                records = tuple(
                    dict(k, visual=Folio((g,)).fingerprint)
                    for k, g in zip(r.original.doc.index, cells, strict=True)
                )
                measured = replace(r, original=Tape(Document(cells, records, (None,) * n)))
                info = measure_breaks(measured, view="cuts")
                result = paragraph(measured, view="cuts").working.cells
                assert info.before == tuple(i + 1 for i, a in enumerate(jumps) if a)
                assert info.separates_all == (mark not in cells[1:-1])
                group.append((result, info))
                seen += 1
            counts = Counter(v for v, h in group)
            for result, h in group:
                assert (h.possible_streams, h.layouts_for_observation) == (len(counts), counts[result])
    assert seen == 2730


def test_one_occupied_gap_next_to_a_literal_return():
    from equisymbol.layout import measure_breaks

    mark = LineInput().stream("\n").cells[0]
    measured = mock((2, 2, 3))
    h = measured.hits[0]
    new = replace(
        measured, register=(image(33), mark), hits=(replace(h, local=None), h, replace(h, local=None))
    )
    info = measure_breaks(new)
    assert not info.separates_all and info.interior_returns == (1,)
    assert info.layouts_for_observation == 2 and info.possible_streams == 3
    assert measure_breaks(new, view="flat").layouts_for_observation == 4
    assert measure_breaks(new, view="cuts").separates_all


def test_reject_invalid_layout():
    with pytest.raises(ValueError):
        LineInput(view="secret")
    with pytest.raises(TypeError):
        paragraph(object())
    with pytest.raises(ValueError, match="Unordered"):
        paragraph(mock((5, 4)))
    bad = mock((1, 2))
    del bad.original.doc.index[0]["line"]
    with pytest.raises(ValueError, match="Missing"):
        paragraph(bad)
