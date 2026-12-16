"""A dense interval calculation and the same neural reader on one joined field."""

from dataclasses import replace
import math
import numpy as np
import pytest
import torch

from test_visual_language import files, system  # noqa:F401
from equisymbol.across_pages import AcrossPages, Bundle, Windows, merged, INTERVAL
from equisymbol.bundle_evidence import Pictures, Article
from equisymbol.evidence_pair import Selector
from radial.stream_folio import Folio
from radial.stream_visual_quotation import blank_question


def brute(plan, spans, scores):
    mass = np.zeros((plan.length, INTERVAL))
    counts = np.zeros_like(mass)
    for (i, j), v in zip(plan, scores, strict=True):
        a = np.arange(i, j)
        ends = a[:, None] + np.arange(INTERVAL)
        ok = np.zeros_like(ends, bool)
        for left, r, _ in spans:
            ok |= (a[:, None] >= left) & (ends < min(r, j))
        mass[i:j] += np.exp(v.numpy().astype(float)) * ok
        counts[i:j] += ok
    mass = mass / np.maximum(counts, 1)
    i, d = np.unravel_index(mass.argmax(), mass.shape)
    ((_, _, doc),) = [o for o in spans if o[0] <= i < o[1]]
    left = next(s for s, t, k in spans if doc == k)
    return (
        doc,
        i - left,
        i + d + 1 - left,
        int(counts[i, d]),
        int((counts > 0).sum()),
    ), mass.max() / mass.sum()


@pytest.mark.parametrize(
    "q,n", [(3, 97), (33, 4651), (793, 1114), (860, 201), (861, 107), (12, 948), (819, 147)]
)
def test_cover_means_and_ties(q, n):
    plan = Windows(q, n)
    spans = ((0, n // 2, 3), (n // 2 + 1, n, 8))
    rng = torch.Generator().manual_seed(n)
    for equal in (False, True):
        scores = [
            torch.zeros((j - i, INTERVAL)) if equal else torch.randn((j - i, INTERVAL), generator=rng)
            for i, j in plan
        ]
        if not equal:
            for (a, b), v in zip(plan, scores, strict=True):
                if a <= n // 2 < b:
                    # The separator itself and a span crossing it cannot win.
                    v[n // 2 - a, 0] = 60
                    if a < n // 2:
                        v[n // 2 - a - 1, 2] = 70
        target, p = brute(plan, spans, scores)
        best = merged(plan, spans, scores, "cpu")
        assert (best.article, best.start, best.stop, best.copies, best.candidates) == target
        assert abs(best.probability - p) < 1e-12


def test_blank_picture_ids():
    pixels = np.full((4, 32, 32), 255, np.uint8)
    pixels[0, 10, 15] = 0
    pixels[1, 10, 16] = 0
    pixels[3, 10, 15] = 1
    p = Pictures.from_gray(pixels, 3)
    assert p.encode(p.cells[1:]).tolist() == [1, 2, 3, 4]
    assert p.white == [3]
    with pytest.raises(ValueError, match="white"):
        Pictures.from_gray(pixels, 4)
    with pytest.raises(ValueError, match="alias"):
        Pictures.from_gray(pixels[[0, 2, 0]], 2)


def test_physical_join_and_empty_detector(system):  # noqa:F811
    layer = system.layer
    q = "Which river flows through Paris?"
    pages = [("old", "a word"), ("Seine", "a river near the city")]
    z = Bundle.prepare(layer, q, pages)
    a = z.articles[0]
    group, spans = z.join((0, 1))
    assert group[len(a.title)] == z.pictures.space == group[spans[0][1]]
    actual = "old a word"
    answer = a.extract(z.pictures, 0, len(actual))
    assert answer[0] == answer[1] == layer.prepare(actual).working.visual.strip_labels()
    with pytest.raises(ValueError):
        z.join((0, 0))
    with pytest.raises(ValueError):
        replace(z, question=np.array([0], np.uint16))
    missing = Article(np.empty(0, np.uint16), np.empty(0, np.uint16), failure="blank")
    out = AcrossPages(system.context, layer).read(replace(z, articles=(missing, missing)))
    assert out.location is None and out.issue == "no_visible_source"


@torch.inference_mode()
def test_announced_visual_path(system):  # noqa:F811
    model = AcrossPages(system.context, system.layer, Selector())
    q = "Which season?"
    docs = [("water", "all year"), ("rain", "in summer")]
    z = model.prepare(q, docs)
    q_tape = system.prepare(q).working.visual.strip_labels()
    doc_tape = system.prepare("water all year rain in summer").working.visual.strip_labels()
    batch = system.context.observe([(q_tape, doc_tape)])
    for erased in (False, True):
        answer = model.read(z, erased=erased)
        scores = system.context.layer(
            blank_question(batch.page) if erased else batch.page, batch.bank
        ).reshape(-1, INTERVAL)[len(q_tape) :]
        _, spans = z.join((0, 1))
        loc, p = brute(Windows(len(q_tape), len(doc_tape)), spans, [scores])
        k = answer.location
        assert (k.article, k.start, k.stop, k.copies, k.candidates) == loc and abs(
            k.probability - p
        ) < 1e-6
        anchor = spans[k.article][0]
        cut = Folio(doc_tape.cells[anchor + k.start : anchor + k.stop])
        assert answer.visual == cut == answer.evidence and math.isfinite(k.score)
        assert answer.spelling == system.posterior(cut).map().text
        raw = model.read(z, erased=erased, project=False)
        assert raw.spelling is None and raw.visual == answer.visual


def test_new_glyph_raw_image_two_lines_and_citation(system):  # noqa: F811
    from PIL import Image
    from research.answer_transfer.printer import Typesetter
    from radial.stream_folio import Glyph, png
    from equisymbol.vision import VisualInput
    from radial.ilm.tokens import Pieces, vocabulary

    class Seen:
        def __init__(self):
            self.outputs = []

        def read(self, picture, *, match):
            view = system.layer.eye.read(picture, match=match)
            self.outputs.append(view)
            return view

    photo = Typesetter("en")
    title, _ = photo.print("A river in a valley")
    body, _ = photo.print("Several salmon were seen in the stream.")
    raw = Image.new("L", (title.width, title.height + body.height), 255)
    raw.paste(title, (0, 0))
    raw.paste(body, (0, title.height))
    novel = Glyph(2, 2, bytes(range(16)), text="Q")
    distractor = (Folio((novel,)), "word")
    spy = Seen()
    layer = VisualInput(reader=spy, match=False)
    question = "Which fish?"
    mixed = Bundle.prepare(layer, Pieces.native(vocabulary().encode(question)), (png(raw), distractor))
    assert len(spy.outputs) == 1
    record = mixed.articles[0]
    assert record.failure is None and record.gap and record.boxes and len(record.body)
    assert (
        mixed.question.tolist() == mixed.pictures.encode(system.prepare(question).working.cells).tolist()
    )
    first = len(record.title)
    tape, evidence, boxes = record.extract(mixed.pictures, first - 1, first + 2)
    assert len(tape) == len(evidence) == len(boxes) == 3 and boxes[1] is None
    assert all(evidence.cells[i] == Glyph.from_image(raw.crop(boxes[i])) for i in (0, 2))
    ink, before, _ = mixed.articles[1].extract(mixed.pictures, 0, 1)
    assert ink.cells == before.cells == (novel.anonymous(),)
