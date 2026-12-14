"""Local passage selection using only the ordered pictures."""

from __future__ import annotations
from base64 import b64encode
from hashlib import sha256
from pathlib import Path

from .stream_unlabelled_reader import Reader, ROOT
from .stream_quote_page import Page

FIT = "f53d0eec11273f650ecb05f93f92283cb250b9f40bcbe90d1bbb29b4406ddc12"
WEIGHTS = Path("models/glyph-stream/reading/interval/selector.safetensors")
KEY = "glyphs"


def load(device="cpu", root=ROOT):
    # Restore the visual state alone. Typed and scanned inputs are adapters
    # outside the selector, and no glyph names pass this boundary.
    return Reader.load("partner", FIT, root=root, device=device, file=WEIGHTS)


def predict(reader, question: Page, source: Page):
    question.check()
    source.check()
    if reader.joint is not None:
        raise ValueError("Use the unlabelled visual reader")
    q = question.cells.strip_labels()
    p = source.cells.strip_labels()
    mark = reader.select(q, p, raw=True)
    cells, index = source.locate(mark.edges)
    if mark.visual != cells.strip_labels() or mark.left != source.positions.index(index[0]):
        raise ArithmeticError("Changed original answer")
    result = dict(
        arm=KEY,
        fit=FIT,
        left=mark.left,
        right=mark.left + len(index),
        question_pixels=q.fingerprint,
        original=source.original.fingerprint,
        source=p.fingerprint,
        sha256=mark.visual.fingerprint,
        positions=source.positions,
        original_positions=index,
        coordinate=sha256(mark.edges).hexdigest(),
        score=mark.probability,
        next_score=mark.runner_up,
        cells=len(index),
        stop="edge",
        selector_reads_names=False,
        requires_answer_in_passage=True,
    )
    return mark, result


def send(desk, reader, prompt, source):
    from .stream_reading_desk import marked

    raw, trace = predict(reader, Page.prepare(prompt), source)
    answer = marked(desk, raw.visual)
    if answer["fingerprint"] != trace["sha256"]:
        raise ValueError("Different reply over transport")
    return dict(
        route="select",
        reader=KEY,
        stop="edge",
        edges=b64encode(raw.edges).decode("ascii"),
        selection=trace,
        answer=answer,
        spelling="",
        left=raw.left,
        right=trace["right"],
        probability=raw.probability,
        runner_up=raw.runner_up,
        source=trace["source"],
        original_positions=trace["original_positions"],
        original=trace["original"],
        estimated_question=None,
        estimated_source=None,
        estimated_answer=None,
        windows=0,
        comparison=None,
    )
