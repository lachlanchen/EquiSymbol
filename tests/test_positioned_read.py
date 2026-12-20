from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from PIL import Image, ImageDraw
import torch

from research.positioned import grade as g, write as w
from equisymbol.visual_dialogue import layout as l, ink, prompt
from test_visual_trace import tiny


def test_intervention_keeps_every_other_field():
    if not Path(".local/multimodal/base/tokenizer.json").exists():
        pytest.skip("Need picture processor")
    proc = w.prepare.processor()
    trunk = tiny()
    picture = Image.new("RGB", (263, 281), "white")
    ImageDraw.Draw(picture).rectangle((13, 45, 109, 65), fill="blue")
    ImageDraw.Draw(picture).ellipse((99, 60, 260, 220), fill="green")
    pos = l.Place((13, 45, 110, 66), 0, 0.7)
    page = l.Page.take(picture, [pos])
    question = l.Page.take(ink.snapshot("Which colour is darker?"), [])
    prefix = prompt.request(proc, l.png(question.render()), page=l.png(picture))
    h = ink.visual_hash(picture)
    a = ink.visual_hash(question.render())
    roles = {"page_rgb": h, "question_rgb": a}
    table = {
        h: {"layers": {k: ink.visual_hash(page.render(k)) for k in ["paper", "words"]}}
    }
    stream = BytesIO()
    with ZipFile(stream, "w") as z:
        for ident, layer in [(h, page), (a, question)]:
            for piece, blob in layer.pack().items():
                z.writestr(ident + "/" + piece, blob)
    with ZipFile(stream) as z:
        calls = [
            w.compare_inputs(proc, view, roles, prefix, z, table)[0] for view in w.VIEWS
        ]
    assert len({w.position_digest(trunk, [q]) for q in calls}) == 1
    assert not torch.equal(calls[1].planes[0].values, calls[2].planes[0].values)
    assert torch.equal(calls[1].planes[1].values, calls[2].planes[1].values)


def test_pairs_and_stops():
    def score(k):
        return dict(output=k, clean=True, stop="close", exact=k > 0)

    panel = [
        dict(
            family=j,
            slot=i,
            complete=score(1),
            words=score(1),
            previous=1,
            paper=score(0),
        )
        for j in range(17)
        for i in [0, 1]
    ]
    assert g.summarize(panel)["passed"]
    for q in panel[::2]:
        q["words"] = score(0)
    u = g.summarize(panel)
    assert not u["passed"] and u["layers"]["words"]["both"] == 0
    assert u["contrasts"]["words-complete"]["losses"] == 17
    with pytest.raises(AssertionError):
        g.summarize(panel[1:])
