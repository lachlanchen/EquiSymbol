import json
from types import SimpleNamespace
import pytest
from PIL import Image
from radial.ilm.tokens import vocabulary
from radial.stream_folio import Folio, Glyph, png
from equisymbol import reading_switch as a
from equisymbol.sign_register import pack


def drawing():
    f = Image.new("RGBA", (17, 23), (130, 30, 50, 0))
    f.putpixel((6, 7), (10, 40, 140, 255))
    return Glyph.from_image(f)


def test_types(tmp_path):
    t = "What is 酸?\n树 / 𠂉"
    x = a.printed(t)
    assert not x.unidentified
    plain = x.ink
    filename = tmp_path / "ink.txt"
    filename.write_bytes(x.payload)
    for v in (
        t,
        vocabulary().encode(t),
        x,
        plain,
        filename,
        x.payload,
        plain.framed(),
        pack(plain).payload,
    ):
        r = a.observe(v)
        assert r.marks.ink == plain and a.spelling(r.marks) == t
        assert a.pack(r, r)[1][0]["content"][-1]["text"] == a.TEXT + t


def test_drawing(tmp_path):
    tape = Folio((drawing(),))
    field = a.observe(tape)
    assert a.spelling(field.marks) is None
    assert a.observe(pack(tape).payload).marks.ink == tape
    assert a.observe(tape.framed()).marks.ink == tape
    assert len(a.pack(field, field)[0]) == 2
    x = a.Reply(
        "native", "complete", field.marks, field.marks, ((0, 0, 17, 23),), (0, 1)
    )
    out = tmp_path / "save"
    x.save(out)
    data = json.loads((out / "reply.json").read_bytes())
    assert data["text"] is None and data["answer"]["unidentified"] == 1
    with Image.open(out / "answer.png") as f:
        assert a.print_run.recover(f, data["files"]["answer"]["cells"]) == tape
    assert a.observe(out / "original.eqg").marks.ink == tape
    with pytest.raises(FileExistsError):
        x.save(out)


def test_image():
    raw = Image.new("RGBA", (14, 19), (10, 80, 70, 0))
    field = a.observe(png(raw))
    assert field.marks is None and field.source.getpixel((0, 0)) == (255, 255, 255)
    assert not field.source.info
    assert a.pack(a.observe("Q"), field)[1][0]["content"][-1]["text"] == a.TEXT + "Q"
    x = a.observe("<|image_pad|>")
    assert a.pack(x, field)[1][0]["content"][-1]["text"] == a.PICTURE
    assert len(a.pack(x, field)[0]) == 2
    y = a.resize(Image.new("RGB", (5000, 1)))
    assert y.height >= 40


def test_invalid():
    for bad in ([], [True], [10**8], Folio(()), "", "A" * 8193, b"eqglyph\x01"):
        with pytest.raises(ValueError):
            a.observe(bad)


class Expert:
    def __init__(self):
        self.calls = 0

    def ask(self, q, p):
        self.calls += 1
        return a.Reply("general", "eos", a.printed("word"))


def test_decision():
    expert = Expert()
    native = SimpleNamespace()
    log = []

    def gate(raw):
        log.append(raw.size)
        return float(raw.height - 30)

    reader = a.Reader(SimpleNamespace(measure=gate), native, expert)

    def narrow(s):
        if isinstance(s, Image.Image) and s.height == 25:
            raise ValueError("No readable line")
        out = a.turn_reader.Answer(
            Folio((drawing(),)), Folio((drawing(),)), None, 0, 1, None, 0.4, None
        )
        return SimpleNamespace(
            ask=lambda x: SimpleNamespace(turns=1, previous=False, output=out)
        )

    native.open = narrow
    page = Image.new("RGB", (18, 25))
    assert reader.ask("Q", page).decision == "rejected"
    assert reader.ask("Q", page, arm="native").reply.stop == "rejected"
    assert reader.ask("Q", page, arm="general").reply.text == "word"
    assert reader.ask("Q", page.resize((18, 31))).decision == "scan"
    reply = reader.ask("Q", page.resize((18, 30)))
    assert reply.decision == "lines" and reply.reply.text is None
    assert reader.ask("Q", "scanned").decision == "marks"
    assert len(log) == 3 and expert.calls == 3
    native.open = lambda _: (_ for _ in ()).throw(ValueError("corrupt state"))
    with pytest.raises(ValueError, match="corrupt"):
        reader.ask("Q", page)


def test_transfer():
    from research.reading_switch.shift import certificate

    record = certificate(["form", "paragraph"], [60, 40], [-6, 16])
    assert record["first_tie"]["tv"] == "1/5" and record["first_tie"]["gap"] == "0"
    assert record["shifts"][1]["gap"] == "3/40"
    assert certificate(["x"], [4], [1])["status"] == "every_mixture"
    assert certificate(["x"], [4], [0])["status"] == "not_strict"
    with pytest.raises(ValueError):
        certificate(["x"], [True], [1])


def test_review(tmp_path):
    from equisymbol.ask_page import review

    pic = Image.new("RGB", (80, 60), "#dedbce")
    original = Folio((Glyph.from_image(pic.crop((9, 10, 20, 30))),))
    observed = a.Carrier.make(a.lexicon(), original)
    proposed = a.printed("</h1><script>.")
    answer = a.Reply(
        "native", "complete", proposed, observed, ((9, 10, 20, 30),), (0, 1)
    )
    reading = a.Reading(answer, -0.8, "lines", None)
    path = tmp_path / "a"
    review(path, pic, "Why?", reading)
    text = (path / "index.html").read_text()
    assert "<script>" not in text and "&lt;script&gt;" in text
    assert a.observe(path / "answer.eqg").marks.ink == proposed.ink
    assert a.observe(path / "original.eqg").marks.ink == observed.ink
    with pytest.raises(ArithmeticError):
        review(tmp_path / "b", Image.new("RGB", pic.size), "Why?", reading)


def test_qwen_return():
    import torch

    class Fixture:
        tokenizer = SimpleNamespace(
            decode=lambda ids, **kw: "123" if ids == [42] else "uncertain"
        )

        def apply_chat_template(self, messages, **kw):
            return "rendered"

        def __call__(self, **kw):
            class Fake:
                shape = (1, 10)

                def to(self, device):
                    return self

                def __len__(self):
                    return len(kw["images"])

            return {"input_ids": Fake(), "image_grid_thw": Fake()}

    expert = a.Companion.__new__(a.Companion)
    expert.processor = Fixture()
    expert.stops = (151645, 151643)
    expert.model = SimpleNamespace(
        generate=lambda **kw: torch.tensor([[8] * 10 + [42, 151645]])
    )
    field = a.observe("How many?")
    answer = expert.ask(field, field)
    assert answer.ids == (42, 151645) and answer.text == "123" and answer.stop == "eos"
    expert.model.generate = lambda **kw: torch.tensor([[8] * 10 + [42] * 96])
    assert expert.ask(field, field).stop == "limit"
    expert.model.generate = lambda **kw: torch.tensor([[8] * 10 + [42, 151645, 42]])
    with pytest.raises(ArithmeticError):
        expert.ask(field, field)


def test_large_paper():
    im = Image.new("1", (4100, 8000), 1)
    im.getexif()[274] = 6
    page = a.observe(im)
    assert page.marks is None
    w, h = page.source.size
    assert page.picture().mode == "RGBA" and 31_980_000 <= w * h <= 32_000_000
    assert abs(w / h - 8000 / 4100) < 1e-3
    with pytest.raises(ValueError, match="48 megapixels"):
        a.observe(Image.new("1", (6200, 8000)))
    with pytest.raises(ValueError, match="16384 per side"):
        a.observe(Image.new("1", (16385, 30)))
