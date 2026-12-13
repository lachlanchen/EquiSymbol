from itertools import product, combinations
import pytest
from PIL import Image
from io import BytesIO

from radial.stream_folio import Folio, Glyph
from radial.stream_selection_base import lexicon
from radial.stream_language_view import windows, compose, framed
from radial.stream_partner import Plane
from research.stream_reply_roster import reading, translation


def all_costs(indices, width):
    if not indices:
        yield 0, 0
        return
    n = len(indices)
    for count in range(n):
        for cuts in combinations(range(1, n), count):
            starts, stops = (0, *cuts), (*cuts, n)
            sizes = [indices[b - 1] - indices[a] + 1 for a, b in zip(starts, stops, strict=True)]
            if max(sizes) <= width:
                yield len(sizes), sum(sizes)


def test_every_pattern_on_eight_cells():
    for states in product((0, 1), repeat=8):
        unknown = [i for i, t in enumerate(states) if t]
        for width in [1, 3, 5, 8]:
            reference = list(all_costs(unknown, width))
            for count in [0, 1, 2, 3, 4, 8]:
                possible = [(c, n) for n, c in reference if n <= count]
                if not possible:
                    with pytest.raises(ValueError):
                        windows(unknown, count, width=width)
                    continue
                got = windows(unknown, count, width=width)
                assert len(got) <= count
                assert all(any(a <= k < b for a, b in got) for k in unknown)
                assert all(b - a <= width and b > a for a, b in got)
                assert all(a[1] <= b[0] for a, b in zip(got, got[1:]))
                assert (sum(b - a for a, b in got), len(got)) == min(possible)


def test_full_size_and_stable_order():
    assert windows(range(4096), 8) == ((0, 2048), (2048, 4096))
    assert windows([1, 3, 9, 12], 2) == ((1, 4), (9, 13))
    assert windows([2, 5, 8], 2) == ((2, 3), (5, 9))
    for invalid in ([0, 0], [2, 1], [False], [-1], [1.0]):
        with pytest.raises(ValueError):
            windows(invalid, 2)


@pytest.fixture(scope="module")
def joint():
    return lexicon()[1]


def image():
    z = BytesIO()
    Image.new("RGB", (128, 50), "#678").save(z, format="PNG")
    return z.getvalue()


def test_control_conditions(joint):
    def spell(t):
        return joint.alphabet.spelling.render(t.encode())

    for lang, passage, q in [("en", "A page", "What?"), ("zh", "一页纸", "什么？")]:
        p = spell(passage)
        prompt = spell(q)
        for mode in ["photo", "reading", "combined"]:
            req = framed(
                joint, p, prompt, "answer-" + lang, mode, image() if mode != "reading" else None
            )
            assert req.pieces[-1] == reading("" if mode == "photo" else passage, q, lang)
            assert req.spans == () and not req.unknown
            if mode != "reading":
                assert len(req.pieces) == 2 and isinstance(req.pieces[0], Plane) and req.positions > 0
            else:
                assert len(req.pieces) == 1 and req.positions == 0
        assert framed(joint, p, None, lang).pieces == (translation(passage, lang),)


def test_unlisted_shapes_are_inputs_even_with_exact_metadata(joint):
    a = joint.alphabet.spelling.cell("好")
    b = Glyph.from_image(Image.new("RGBA", (25, 60), "#4f5"), text="坏", suggested="Q")
    p = Folio((a, b, a))
    req = compose(joint, p)
    assert req.pieces[0] == req.pieces[2] == "好" and req.spans == ((1, 2),)
    assert req.unknown == (1,) and req.positions == 1
    assert req.pieces[1].source == Folio((b,)).fingerprint
    assert compose(joint, p.strip_labels()).describe() == req.describe()
    with pytest.raises(ValueError):
        compose(joint, p, "photo", image())
    q = compose(joint, Folio(p.cells * 19), "combined", image())
    assert len(q.spans) == 7 and q.unknown == tuple(range(1, 57, 3))
    assert sum(isinstance(s, Plane) for s in q.pieces) == 8
    assert len(q.pieces) <= 32
    assert q.describe()["covered"] == 19 + 2 * (19 - 7)
    assert all(
        plane.source == Folio((p.cells * 19)[start:end]).fingerprint
        for (start, end), plane in zip(
            q.spans, [s for s in q.pieces[1:] if isinstance(s, Plane)], strict=True
        )
    )


def test_reentry_through_pure_image_and_code(joint):
    from radial.answer_page import execute, encode, ingest
    from radial.stream_page_language import Completion, Mark
    from types import SimpleNamespace

    spell = joint.alphabet.spelling
    plain = spell.render("裂".encode())
    ink = Glyph.from_image(Image.new("RGBA", (17, 19), (94, 55, 1, 255)))
    initial = Folio(plain.cells + (ink,))
    record = {}
    encode(joint, initial, record, "manual")

    class Model:
        def __init__(self):
            self.partner = self

        def make(self, pieces, history):
            assert isinstance(pieces[1], Plane) and pieces[1].kind == "cells"
            assert pieces[1].source == Folio((ink,)).fingerprint and pieces[2] == "\n?"
            return SimpleNamespace(describe=lambda: dict(parts=len(pieces)))

        def generate(self, q, limit, show):
            assert limit == 192
            marks = (Mark(plain, "word"), Mark(Folio(()), "stop"))
            for i, m in enumerate(marks):
                show(i, m)
            return Completion(marks, (1, 2), plain, "裂", "eos")

    for k in ("html", "eqg"):
        blob = record["manual." + k]
        replay = ingest(joint, stream=blob)[0]
        assert replay.strip_labels() == initial.strip_labels()
        trace = []
        assets, receipt = execute(
            joint, Model(), dict(stream=blob), "?", show=lambda i, m: trace.append(m.boundary)
        )
        assert receipt["input"]["unknown"] == (1,) and trace == ["word", "stop"]
        assert ingest(joint, stream=assets["answer.html"])[0].fingerprint == plain.fingerprint
        assert receipt["answer"] == "裂" and receipt["stop"] == "eos"
        assert receipt["visual_order"][1]["length"] == 0
        assert assets["answer.eqg"] == assets["marks.eqg"]


def test_api_sends_the_original_before_feedback(joint):
    from types import SimpleNamespace
    from radial.stream_page_language import Completion, Mark
    from radial.stream_reading_desk import create
    from base64 import b64encode

    plain = joint.alphabet.spelling.render(b"A")

    class Model:
        def __init__(self):
            self.partner = self
            self.basis = "direct"
            self.visual_parameters = 1

        def make(self, pieces, history):
            assert isinstance(pieces[0], Plane) and pieces[0].kind == "picture"
            assert pieces[1] == expected
            return SimpleNamespace(ids=(3, 1))

        def generate(self, q, limit, show):
            assert limit == 48
            mark = Mark(plain, "word")
            show(0, mark)
            return Completion((mark,), (1,), plain, "A", "cap")

    model = Model()
    reader = SimpleNamespace(language=model)
    desk = SimpleNamespace(agent=SimpleNamespace(joint=joint, partner=model), outlines=None)
    for view in ["photo", "combined"]:
        expected = reading("A" if view == "combined" else "", "A", "en")
        body = dict(
            language_input=view, task="answer-en", input=dict(image=b64encode(image()).decode("ascii"))
        )
        events = []
        z = create(desk, reader, plain, plain, body, events.append)
        assert z["route"] == "language-" + view and z["feedback"] == [1]
        assert z["input_view"]["photo"] and z["context"] == 2
        assert len(events) == 1 and len(events[0]["tiles"]) == 1 and "feedback" not in events[0]
        with pytest.raises(ValueError):
            create(desk, reader, plain, plain, dict(body, partner=True), events.append)
        with pytest.raises(ValueError):
            create(desk, reader, plain, plain, dict(body, policy="mass"), events.append)
        with pytest.raises(ValueError):
            create(desk, reader, plain, plain, dict(body, input=dict(text="A")), events.append)
