"""Local desk checks without a fitted translator or translation targets."""

from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

import pytest
import torch
from equisymbol.following_ink import desk, model, runtime
from equisymbol.ink_translation.addresses import Surface, LOST
from equisymbol.paired_stream import PairedStrip
from radial.stream_folio import Folio


@pytest.fixture(scope="module")
def assets():
    from research.following_ink import study as s, bank

    if (
        not s.initial.path("book").exists()
        or not Path(s.CHECKPOINT / "tokenizer.json").exists()
    ):
        pytest.skip("local training vocabulary")
    d = s.inventory()
    table, _ = bank.prepare(d["grid"], s.c.read(s.pretrain("tokenizer.json")))
    return d, table


def test_script_assembly():
    compiled = desk.assemble()
    assert b"X-Written-Mark" in compiled and b"drawBase(result)" in compiled
    if shutil.which("node"):
        subprocess.run(["node", "--check", "-"], input=compiled, check=True)


def test_compressed_source_keeps_correct_addresses(assets):
    ink = Surface(assets[0]["grid"])
    vals = ink.chinese("  x  2  国 3 ")
    src = Folio(tuple(map(ink.mark, vals)))
    letters, addresses = runtime.align(ink, src)
    assert letters == b"x 2 " + bytes([LOST]) + b" 3"
    assert addresses == [2, 3, 5, 6, 8, 9, 10]
    assert [ink.address(src.cells[i]) for i in addresses] == ink.chinese("x 2 国 3")


def test_intervention_requires_the_proposed_prefix(assets):
    ink = Surface(assets[0]["grid"])
    x, y = ink.chinese("年元")
    digest = sha256(x.to_bytes(2, "little")).hexdigest()
    replace, seen = desk.revision("0.5143." + digest, ink)
    with pytest.raises(ValueError, match="changed"):
        replace(0, ink.mark(y))
    assert seen == []
    replace, seen = desk.revision("0.5143." + digest, ink)
    assert ink.address(replace(0, ink.mark(x))) == y and seen == [0]
    assert replace(1, ink.mark(x)) == ink.mark(x)
    with pytest.raises(ValueError):
        desk.revision("0.1f605." + digest, ink)
    with pytest.raises(ValueError):
        desk.revision("broken", ink)


def test_live_ink_feedback_changes_trace_without_changing_source(assets):
    d, t = assets
    torch.manual_seed(241)
    network = model.Writer(model.Shape(len(t["seed"]), 32, 48, 2, 4, 2, 8, 16))
    # Create a controlled exact source pointer without any language examples.
    with torch.no_grad():
        network.weight.bias.fill_(8)
        network.weight.weight.zero_()
        network.select.weight.zero_()
    engine = runtime.Engine(d, t, network, "test")
    ink = engine.ink
    source = ink.packet(ink.chinese(" AA A"))
    before = engine.respond(source)
    assert before.text == "A" * 128 and not before.trace["complete"]
    first = before.trace["provenance"][0]
    assert [p for p, _ in first["source"]] == [1, 2, 4]
    assert (
        0.99 < first["source_share"] < 1.00001 and first["written"] == first["proposed"]
    )
    assert first["source_share"] == pytest.approx(sum(p for _, p in first["source"]))
    manual = ink.mark(ink.chinese("元")[0])
    pixels = []
    after = engine.respond(
        source,
        replace=lambda i, g: manual if i == 0 else g,
        progress=lambda i, g: pixels.append(g),
    )
    assert after.trace["edited"] == 1
    assert after.text == "元" + "A" * 127
    assert (
        after.trace["provenance"][1]["probability"]
        != before.trace["provenance"][1]["probability"]
        or after.trace["provenance"][1]["generator_probability"]
        != before.trace["provenance"][1]["generator_probability"]
    )
    assert tuple(pixels) == PairedStrip.loads(after.packet).original.cells
    assert ink.display(source) == " AA A"
    with pytest.raises(ValueError):
        engine.respond(ink.packet(ink.chinese("一")))
    with pytest.raises(ValueError):
        engine.respond(ink.packet(ink.chinese("K" * 500)), multiple=False)
