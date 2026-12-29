"""Physical protocols on tiny artificial material."""

from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pytest
from PIL import Image
from radial.stream_folio import png
from equisymbol.document_eye import field_sight as m, field_directory as d
from research.printed_fields import native, control, directory, wide
from research.printed_fields.study import c


def test_bounded_image_check():
    pic = m.question("letter")
    raw = png(pic)
    target = dict(sha=c.digest(raw), rgb=m.pages.identity(pic))
    buf = BytesIO()
    with ZipFile(buf, "w") as bank:
        native.safe(bank, c.digest(raw) + ".png", raw)
        assert native.read_image(bank, target) == raw
        with pytest.raises(ValueError):
            native.read_image(bank, dict(target, rgb="other"))


def test_page_choice_and_image_decoder_are_separate(monkeypatch):
    rng = np.random.default_rng(219)
    pic = Image.fromarray(rng.integers(0, 255, (48, 288, 3), dtype=np.uint8))
    source = m.question("letter")
    raw = png(source)
    task = dict(
        i=0,
        task="date",
        edition="demo",
        sha=c.digest(raw),
        rgb=m.pages.identity(source),
        supplied=1,
    )

    def render(doc, i):
        assert i == 0
        return pic

    monkeypatch.setattr(native.library, "render", render)
    monkeypatch.setattr(
        d,
        "detect",
        lambda model, im, j: [
            m.Field(j, (14, 6, 150, 31), (154, 8, 199, 30), 0.8, 0.98)
        ],
    )
    model = m.Reader().eval()
    q = d.index(model, "state", [0], "sha")
    with ZipFile(BytesIO(), "w") as marks, ZipFile(BytesIO(), "w") as queries, ZipFile(
        BytesIO(), "w"
    ) as laws:
        native.safe(queries, c.digest(raw) + ".png", raw)
        rows, packets = [], {}
        native.evaluate(
            [0], q, "demo", model, marks, queries, laws, [task], rows, packets
        )
        assert len(rows) == 1 and len(packets) == 1 and len(marks.namelist()) == 4
        for k in native.SCOPES:
            assert rows[0]["routes"][k]["arms"]["agreement"]["status"] == "ready"
        assert c.digest(laws.read("0.bin")) == rows[0]["request"]["distribution"]
    with pytest.raises(ValueError):
        directory.identifier("wrong")


def test_prior_choices_and_no_ink():
    a = np.array([-np.inf, -np.inf, -np.inf])
    b = np.arange(3, dtype=float)
    assert control.nomination(a)["first"] is None
    outputs = control.combine(a, b, b[::-1])
    assert len(outputs) == 5 and np.array_equal(outputs[3], b)
    both = control.combine(b, b[::-1], b)
    assert control.nomination(both[-1])["first"] == 3
    assert control.nomination(both[-2])["ties"] == 2
    with pytest.raises(ValueError):
        control.combine(a, b[:2], b)


def test_wide_keeps_rejected_questions_and_does_not_mask_other_errors(monkeypatch):
    data = dict(supplied=2, rgb="test", i=1)

    def refused(*args):
        raise ValueError("No readable marks were found in the question")

    monkeypatch.setattr(wide.desk, "emit", refused)
    assert wide.issue(None, None, None, data, b"x", None)["status"] == "input_refused"

    def changed(*args):
        raise ValueError("source mismatch")

    monkeypatch.setattr(wide.desk, "emit", changed)
    with pytest.raises(ValueError):
        wide.issue(None, None, None, data, b"x", None)
