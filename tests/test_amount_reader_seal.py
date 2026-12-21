from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np
from PIL import Image
import pytest

from equisymbol.visual_dialogue import reading, receipts, amount_lens as m, surface
from research.amount_reader import emit, seal, study as s


def test_choices():
    assert emit.requests("questions") == s.QUESTIONS
    assert s.QUESTIONS[1].startswith("What is the tax amount")
    assert [emit.occasion(i, emit.METHODS["small"])[0] for i in range(6)] == list(
        receipts.CONDITIONS
    ) * 2


def test_physical_only():
    page = Image.new("RGB", (24, 24), "black")
    x = np.zeros((m.SITES, 44), np.float32)
    x[1, :4] = (0.25, 0.25, 0.5, 0.5)
    x[1, 4:9] = (2, 1, 0, 1, 1)
    vote = np.zeros((5, 25), np.float32)
    vote[2, 2] = 4
    form = receipts.Printer().form(
        page, np.concatenate((vote.ravel(), x.ravel())), True
    )
    output = BytesIO()
    written = set()
    with ZipFile(output, "w") as z:
        record = emit.record(z, written, "joint", ({}, form, page))
    seen = set()
    with ZipFile(output) as z:
        stats = seal.compact(z, seen, "joint", record, page)
        assert seen == written and stats["witnesses"] == 1 and stats["absent"] == 4
        assert record["fields"][2]["value"] == "100"
        with pytest.raises(AssertionError):
            seal.compact(z, seen, "joint", record, Image.new("RGB", page.size, "grey"))
        record["fields"][2]["site"] = 1
        with pytest.raises(AssertionError):
            seal.compact(z, seen, "joint", record, page)


@pytest.mark.skipif(
    not (emit.fetch.SOURCE / "tokenizer.json").exists(),
    reason="Needs optional processor",
)
def test_shared_questions(monkeypatch):
    torch = emit.torch
    torch.set_num_threads(1)
    _, pins = emit.inputs("general", "", ())
    assert "equisymbol/sightline.py" in pins
    s.c.verify(pins)

    class Fake:
        def read(self, q, *, page, limit, mode, document):
            writer = surface.Surface()
            for i in [16, 151645]:
                logits = np.zeros(surface.SIZE)
                logits[i] = 1
                writer.step(logits)
            return SimpleNamespace(
                mode=mode,
                grids=((32, 32),),
                turn=SimpleNamespace(
                    lexical=True,
                    page=reading.take(page),
                    result=SimpleNamespace(request=q),
                ),
                answer=writer.finish(),
                limit=limit,
            )

    photo = Image.new("RGB", (128, 164), "white")
    fake = Fake()
    turns = emit.questions(fake, photo, "form")
    out = BytesIO()
    with ZipFile(out, "w") as z:
        row = emit.record(z, set(), "form", ({}, turns, photo))
    with ZipFile(out) as z:
        assert seal.general(z, set(), "form", row) == {"replies": 1, "valid": 1}
        row["passages"][0]["record"]["feedback"] = (1,)
        with pytest.raises(ValueError):
            seal.general(z, set(), "form", row)


def test_sealed(monkeypatch, tmp_path):
    monkeypatch.setattr(s, "A", tmp_path)
    with pytest.raises(ValueError):
        seal.closed("")
