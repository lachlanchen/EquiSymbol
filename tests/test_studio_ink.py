from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
import torch
from safetensors.torch import save
from radial.stream_folio import Folio, Glyph
from equisymbol.letter_parts import marks, port
from equisymbol.paired_stream import PairedStrip
from equisymbol.studio_ink import active, assets, desk, quote, strip

FILES = Path(__file__).resolve().parents[1] / "evidence/stream-v1/pictured-reading/cli"


def test_real_location():
    packet = (FILES / "input.eqr").read_bytes()
    picked = strip.interval(packet, 143, 153)
    assert picked.text == "north gate"
    assert PairedStrip.loads(picked.eqr) == PairedStrip.loads(
        (FILES / "citation.eqr").read_bytes()
    )
    generated = PairedStrip.loads((FILES / "answer.eqr").read_bytes())
    assert generated.reading == PairedStrip.loads(picked.eqr).reading
    assert generated.original != PairedStrip.loads(picked.eqr).original


@pytest.mark.parametrize(
    "bounds", [(False, 1), (True, 2), (1, 2.0), (-1, 2), (0, 0), (0, 11)]
)
def test_bad_interval(bounds):
    with pytest.raises(ValueError):
        strip.interval((FILES / "answer.eqr").read_bytes(), *bounds)


def test_beyond_the_table():
    a = Image.new("RGB", (19, 28), "pink")
    b = Image.new("RGBA", (27, 23), "#11223388")
    raw = strip.with_drawings("x{2}y{1}{2}", [a, b])
    assert desk.kind(raw) == "paired"
    both = strip.interval(raw, 1, 5)
    assert both.proposed.description["ids"] is None
    assert both.record["anonymous"] == 3
    assert len(PairedStrip.loads(raw)) == 5
    assert PairedStrip.loads(raw).reading.cells[1] == Glyph.from_image(b)
    assert strip.interval(raw, 1, 2).eqr == strip.interval(raw, 4, 5).eqr
    with pytest.raises(ValueError):
        strip.with_drawings("{2}", [a, b])
    with pytest.raises(ValueError):
        strip.with_drawings("{2}", [a])
    with pytest.raises(ValueError):
        strip.with_drawings("{1}", [Image.new("RGB", (513, 1))])


def test_same_turned_glyph_two_different_photos():
    fake = marks.palette().typed("Z").reading.cells[0]
    other = marks.palette().typed("Y").reading.cells[0]
    a, b = [Glyph.from_image(Image.new("L", (11, 17), k)) for k in (22, 29)]
    page = PairedStrip(Folio((a, b)), Folio((fake, fake)))
    answer = PairedStrip(Folio((fake,)), Folio((fake,)))
    src = port.show_pair(page.eqr, "test", None)
    t = SimpleNamespace(abc=SimpleNamespace(paths=[(), (8,)]), observed=lambda _: [8])
    f = SimpleNamespace(tape=t, locate=lambda r: [(0, 1), (1, 2)])
    r = dict(
        packet=answer.eqr,
        quote=page.select(0, 1).eqr,
        glyphs=1,
        status="answer",
        matches=2,
        interval=[0, 1],
        decisions=[{"action": 1}, {"action": 0}],
    )
    observed, proof, hits = quote.verify(src, f, r)
    assert observed.text == proof.text == "Z" and len(hits) == 2
    assert PairedStrip.loads(proof.eqr).original.cells == (a,)
    wrong = dict(r, quote=page.select(1, 2).eqr)
    with pytest.raises(ValueError, match="Original"):
        quote.verify(src, f, wrong)
    src.eqr = PairedStrip(Folio((a, b)), Folio((fake, other))).eqr
    with pytest.raises(ValueError, match="Another"):
        quote.verify(src, f, r)
    with pytest.raises(ValueError, match="locations"):
        quote.verify(src, f, dict(r, matches=1))


def test_empty_must_stop():
    f = SimpleNamespace(locate=lambda r: [])
    r = dict(
        packet=None,
        quote=None,
        glyphs=0,
        status="declined",
        stop="eos",
        matches=0,
        interval=None,
        decisions=[{"action": 0}],
    )
    assert quote.verify(None, f, r) == (None, None, [])
    with pytest.raises(ValueError):
        quote.verify(None, f, dict(r, stop="limit"))


def test_load_only_verified_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "HERE", tmp_path)
    file = tmp_path / "written-numbers" / "work.safetensors"
    file.parent.mkdir()
    raw = save({"a": torch.zeros(4)})
    file.write_bytes(raw)
    monkeypatch.setattr(active, "WRITING", {"work": sha256(raw).hexdigest()})
    calls = []
    tasks = SimpleNamespace(
        deltas={"reader": {"a": torch.ones(4)}}, select=calls.append
    )
    assets.switch(tasks, "work")
    assert calls == ["work"] and not tasks.deltas["work"]["a"].any()
    tasks.deltas.pop("work")
    file.write_bytes(raw + b"x")
    with pytest.raises(ValueError):
        assets.switch(tasks, "work")
    assert calls == ["work"]


def test_conserve_source_choice():
    reader = desk.Studio(SimpleNamespace(writer=None))
    for k, v in (
        ("answer", {}),
        ("read", dict(temporary=True)),
        ("read", dict(question="a")),
        ("translate", dict(layout="letters")),
        ("escape", {}),
    ):
        with pytest.raises(ValueError):
            reader.submit("ok", k, **v)
