from pathlib import Path
from io import BytesIO
from types import SimpleNamespace as NS
import shutil
import subprocess
import pytest
import torch
from PIL import Image

from radial.stream_shelf import Page
from radial.stream_folio import Glyph
from equisymbol.study_reader import scripts
from equisymbol.visual_dialogue import entry_vision as e, volume, reading, print_run


def sheet():
    def slot(n):
        return volume.Slot(
            str(n), str(n), Glyph.from_image(Image.new("L", (17, 18), n)), ()
        )

    return volume.Table("One", (slot(12), slot(23)))


class Book:
    def __init__(self, ref):
        self.ref = ref

    def lookup(self, h):
        return self.ref

    def picture(self, item):
        return self.ref


def test_matches_only():
    def glyph(h, s):
        return dict(c=h, stage=s)

    m = Page("示", (), (glyph("示", "seal"), glyph("示", "bronze")), "main")
    x = Page(
        "示",
        (),
        (glyph("示", "oracle"), glyph("示", "seal"), glyph("天", "clerical")),
        "alt",
    )
    a = e.Combined(Book(m), Book(x))
    assert a.lookup("示").pictures == m.pictures + x.pictures[:1]
    assert a.picture({"offset": 0, "png": "x"}) == m and a.picture({"png": "p"}) == x
    assert e.Combined(Book(m), Book(None)).lookup("示") is m
    assert e.Combined(Book(None), Book(x)).lookup("示") is x
    assert e.Combined(Book(None), Book(None)).lookup("X") is None
    with pytest.raises(ValueError):
        a.lookup("水")
    with pytest.raises(ValueError):
        e.Combined(Book(Page("水", (), (), "k")), Book(x)).lookup("示")


def fake(monkeypatch, picks):
    steps = []
    state = []
    monkeypatch.setattr(e.columns, "query", lambda *args: 0)
    monkeypatch.setattr(e.columns, "digits", lambda tokenizer: tuple(range(5, 15)))
    monkeypatch.setattr(
        e.prompt,
        "batch",
        lambda *a, **k: (
            {"input_ids": torch.tensor([[1]]), "attention_mask": 0, "position_ids": 0},
            None,
            None,
        ),
    )

    def again(a, b, val):
        steps.append(val.item())
        return dict(input_ids=val, attention_mask=0, position_ids=0)

    monkeypatch.setattr(e.network, "next_input", again)

    class Head:
        weight = torch.zeros(3)

        def __call__(self, h):
            z = torch.zeros((1, 1, 15))
            z[0, 0, 5 + picks[len(state) - 1]] = 55
            z[0, 0, -1] = 66
            return z

    def model(**kw):
        state.append(kw["past_key_values"])
        return NS(last_hidden_state=torch.ones((1, 1, 3)), past_key_values=len(state))

    return NS(model=model, lm_head=Head(), training=False), steps


def test_actual_return_changes_feedback_and_ink(monkeypatch):
    net, steps = fake(monkeypatch, [1, 2, 1, 0])
    page = sheet()
    before = []
    result = e.select(
        net,
        NS(tokenizer=None),
        None,
        None,
        page,
        intervene=lambda i, mark: page.rows[1].ink if i == 0 else mark,
        before_feedback=lambda i, mark: before.append((i, mark)),
    )
    assert steps == [7, 7, 6]
    prefix, codes = e.reread(page, result)
    assert codes == (2, 2, 1) and result.stop == "stop" and len(before) == 4
    assert before[0][1].surface.cells[0] == prefix.ink.cells[0]
    assert before[-1][1].boundary == "end"
    with pytest.raises(ValueError):
        e.reread(page.rotated(), result)
    sim = NS(
        text="Legible", displayed=prefix, record=lambda: {}, stop="close", complete=True
    )
    key = NS(displayed=prefix, record=lambda: {})
    book = e.edition.Sheet(page, page, dict(edition="test"))
    answer = e.Answer(key, "opened", book, result, sim, 12, "unit", {})
    meta, files = answer.export()
    assert reading.opaque(files["answer.eqg"]).cells == prefix.ink.cells * 2
    assert [v["number"] for v in meta["answer"]["aligned"]] == list(codes)
    with Image.open(BytesIO(files["answer.png"])) as image:
        assert print_run.recover(image, meta["answer"]["boxes"]) == answer.packet.ink
    assert meta["answer"]["trace"]["prefix"]["actions"] == result.actions


@pytest.mark.parametrize("choice,stop", [(0, "stop"), (2, "cap")])
def test_closed_and_cap(monkeypatch, choice, stop):
    net, _ = fake(monkeypatch, [choice] * 10)
    page = sheet()
    selection = e.select(net, NS(tokenizer=None), None, None, page)
    p, z = e.reread(page, selection)
    assert len(z) == len(p.ink) == (10 if choice else 0) and selection.stop == stop


def test_ui_script(tmp_path):
    src = scripts().decode()
    assert src.count("function entrySources") == 1 and "Boolean(ui.model?.shelf)" in src
    if shutil.which("node"):
        p = tmp_path / "reader.js"
        Path(p).write_text(src)
        subprocess.run(["node", "--check", p], check=True)


@pytest.mark.parametrize("lst", [[1, 2, 0], [0], [2] * 10])
def test_raw_browser_and_packet_replay(monkeypatch, lst):
    import numpy as np
    from zipfile import ZipFile
    from time import perf_counter
    from collections import Counter
    from research.open_library import write, mask, grade, recount

    net, _ = fake(monkeypatch, lst)
    table = sheet()

    def paint(text, show=None):
        motor = e.surface.Surface()
        x = np.zeros(e.surface.SIZE, dtype=np.float32)
        for i, token in enumerate((*motor.index.joint.alphabet.encode(text), 151645)):
            x.fill(0)
            x[token] = 3
            motor.step(x)
            if show is not None:
                show(0, i, motor.path[-1])
        return motor.finish()

    monkeypatch.setattr(e.glyph_citations, "title", lambda *a: paint("One"))
    monkeypatch.setattr(e.library, "read_page", lambda *a: (table, "opened"))
    monkeypatch.setattr(e.library, "photograph", lambda *a: None)
    monkeypatch.setattr(e, "message", lambda *a: (NS(ids=[1, 2]), None, None))
    monkeypatch.setattr(
        e.ink_writer,
        "write",
        lambda *a, **kw: [paint("文字 and images", kw["before_feedback"])],
    )
    monkeypatch.setattr(write.old, "visual", lambda *a: None)
    monkeypatch.setattr(write.device, "tick", perf_counter)
    deck = BytesIO()
    source = dict(questions=[dict(photo="p")], pool="sign", index=0, rank="r")
    with ZipFile(deck, "w") as z:
        t = mask.canonical(
            write.run(source, None, NS(tokenizer=None), net, z, set(), set(), Counter())
        )["turns"][0]
    with ZipFile(deck) as z:
        mask.restore(z, None, "sign", t, set(), set())
        ref = write.ledger.summary(table)
        truth = ref["slots"]
        rec = grade.reading(t, ref, truth)
        assert (
            recount.check(z, t, ref, truth)
            == (rec["ordered"], rec["whole"])
            == (lst == [1, 2, 0],) * 2
        )
        t["selected"]["logits"][0] = [0, 1e6, 1e7]
        with pytest.raises((AssertionError, ValueError)):
            mask.restore(z, None, "sign", t, set(), set())


def test_three_image_turn_and_order(monkeypatch):
    placeholder = e.prompt.IMAGE_ID

    class Tokenizer:
        def apply_chat_template(self, chat, *, tokenize, add_generation_prompt):
            self.content = chat[0]["content"]
            assert chat[0]["role"] == "user" and len(chat) == 1
            assert not tokenize and add_generation_prompt
            return "template"

        def encode(self, text, *, add_special_tokens):
            assert text == "template" and not add_special_tokens
            return [1, placeholder, 2, placeholder, 3, placeholder, 4]

    tokenizer = Tokenizer()
    p, m, q = [NS(length=n) for n in (4, 2, 3)]
    monkeypatch.setattr(e.prompt.Plane, "prepare", lambda proc, image, cap: m)
    turn, _, _ = e.message(NS(tokenizer=tokenizer), p, q, e.Folio(()))
    assert turn.planes == (p, m, q)
    assert tokenizer.content == [{"type": "image"}] * 3 + [
        {"type": "text", "text": e.EXPLAIN}
    ]
    assert turn.ids == (1,) + (placeholder,) * 4 + (2,) + (placeholder,) * 2 + (3,) + (
        placeholder,
    ) * 3 + (4,)
    for invalid in ((p, m), (p, NS(length=0), q), (p, NS(length=3072), q)):
        with pytest.raises(ValueError):
            e.triplet(tokenizer, invalid)
    tokenizer.encode = lambda *a, **kw: [placeholder, placeholder]
    with pytest.raises(ValueError, match="placeholder"):
        e.triplet(tokenizer, (p, m, q))
