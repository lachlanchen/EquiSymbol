from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from radial.stream_old_print import OldPrint, Examples
from radial.stream_book_camera import Routes
from radial.stream_column_vote import Survey
from radial.stream_print_columns import Box
from radial.stream_typebank import Table
from research.check_stream_old_print import choice


def test_decision():
    line = dict(adopt=True, preservation=dict(passed=True))
    assert choice(line, dict(available=True)) == "reference"
    assert choice(line, dict(available=False)) == "line"
    line["adopt"] = False
    assert choice(line, dict(available=False)) is None
    line["preservation"]["passed"] = False
    assert choice(line, dict(available=True)) is None


def test_actual_ink_and_different_guesses():
    page = Image.new("RGBA", (23, 33), (9, 88, 170, 85))
    page.putpixel((7, 4), (8, 9, 10, 6))
    boxes = (Box((3, 1, 15, 9), 0, 0.91), Box((4, 10, 15, 26), 0, 0.89))
    router = SimpleNamespace(
        survey=lambda p: (Survey(2, 1, 0.8, 45), boxes),
        model=SimpleNamespace(
            reader=SimpleNamespace(emit=lambda text, **kw: SimpleNamespace(text=text))
        ),
    )
    encoder = SimpleNamespace(views=lambda v: dict(joint=torch.eye(2)))
    old = OldPrint(router, 0.90, Examples(encoder, Table(torch.eye(2)), "之乎", "joint"))
    got = old(page)
    got.verify()
    assert got.kind == "columns" and got.view.text == "之乎" and got.folio.project() == "\ufffc\ufffc"
    assert got.folio.cells[0].rgba == page.crop(boxes[0].rect).tobytes()
    assert got.folio.cells[0].confidence is None
    old.bank = Examples(encoder, Table(torch.eye(2)), "甲乙", "joint")
    new = old(page)
    assert new.view.text == "甲乙" and got.folio.fingerprint == new.folio.fingerprint
    router.survey = lambda p: (Survey(2, 1, 0.8, 43), boxes)
    assert old(page) is None


def test_chart_keeps_priority_and_gate_falls_through():
    def chart(n):
        return "chart" if n else None

    old = OldPrint(SimpleNamespace(survey=lambda p: (Survey(0, 0, None, None), ())), 0.9)
    agent = SimpleNamespace(
        books=chart, camera=SimpleNamespace(detector=Routes(chart, lambda _: "print"))
    )
    old.install(agent, old)
    assert agent.camera.detector(1) == "chart" and agent.camera.detector(0) == "print"
    with pytest.raises(ValueError):
        old.install(agent, old)
