from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from io import BytesIO

import pytest
from PIL import Image

from equisymbol import visible_prefix as p
from equisymbol.visual_dialogue import print_run
from radial.stream_folio import Glyph

pytest_plugins = ["test_shared_reader"]
auth = pytest.mark.skipif(
    not Path(".local/multimodal/base/tokenizer.json").is_file(),
    reason="requires local vocabulary",
)


def material():
    return p.Folio(
        (
            Glyph.from_image(Image.new("RGBA", (17, 12), (38, 54, 73, 0)), text="A"),
            Glyph.from_image(Image.new("RGBA", (11, 8), (21, 40, 9, 255)), text="B"),
        )
    )


def test_equal_scale():
    f = material()
    im, boxes = p.sheet(f)
    a, b = boxes
    assert a[2] < b[0] and im.getpixel((a[0] + 1, a[1] + 1)) == (255, 255, 255)
    assert abs((a[2] - a[0]) / 17 - (b[2] - b[0]) / 11) < 0.1
    assert p.sheet(f.strip_labels())[0].tobytes() == im.tobytes()
    assert p.sheet(f.take([1, 0]))[0].tobytes() != im.tobytes()
    with pytest.raises(ValueError):
        p.sheet(f.take([0] * 65))


def test_empty_and_physical():
    for n in [(), (1, 0, 1), (0,)]:
        f = material().take(n).strip_labels()
        packet = p.Carrier.make(p.lexicon(), f)
        assert p.from_bytes(packet.payload).ink == f
        assert len(p.sheet(f)[1]) == len(f)
        x = p.Carrier.make(p.lexicon(), p.reading.spelled("答"))
        assert p.concatenate(packet, x).ink.cells == f.cells + x.ink.cells
    with pytest.raises(ValueError):
        p.from_bytes(packet.payload[:-5])


@auth
def test_follow(loaded):
    loaded.proc.tokenizer.convert_tokens_to_ids = {
        "<|vision_start|>": 151652,
        "<|vision_end|>": 151653,
    }.__getitem__
    reader = NS(_gate=NS(turn=lambda: nullcontext(), base=loaded))
    f = material().strip_labels()
    packet = p.Carrier.make(p.lexicon(), f)
    seen = []
    ans = p.follow(
        reader,
        packet.payload,
        "Which?",
        limit=2,
        before_feedback=lambda i, t, g: seen.append(g),
    )
    assert ans.words.decisions == tuple(seen)
    r, files = ans.export()
    assert r["order"] == [m.digest for m in f.cells]
    assert p.from_bytes(files["answer.eqg"]).ink.cells[:2] == f.cells
    assert (
        print_run.recover(Image.open(BytesIO(files["answer.png"])), r["answer_boxes"])
        == ans.packet.ink
    )
    assert p.reading.opaque(files["request.eqg"]) == p.reading.spelled("Which?")


def test_unopened():
    x = p.ColumnHead.__new__(p.ColumnHead)
    r = x.select(None, "Which?")
    assert r.status == "unavailable" and r.packet is None
