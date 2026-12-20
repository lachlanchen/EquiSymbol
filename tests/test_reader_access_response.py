from hashlib import sha256
from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from radial.ilm.tokens import lexicon

from equisymbol.visual_dialogue import (
    layout,
    ink,
    intake,
    perception,
    reading,
    page_path,
    session,
    lookback,
)
from equisymbol.visual_dialogue.response import Response
from equisymbol.visible_reply import Carrier


def test_closed_glyphs_can_be_mixed_without_recognition():
    line = reading.take("木 water")
    from_reply = Carrier.make(lexicon(), line.glyphs)
    assert intake.splice(None, "read ", from_reply).spelling() == "read 木 water"


def test_export_original_map_and_feed_back(tmp_path):
    if not Path(".local/multimodal/base/tokenizer.json").is_file():
        pytest.skip("Local test uses pinned public processor")
    from test_follow_ink_learning import tiny
    from research.printed_questions.prepare import processor

    trunk = tiny()
    bare = session.Model(processor(), trunk, None)
    bare.about = {
        "model": "test",
        "edition": "public",
        "parameters": 0,
        "components": {},
    }
    owner = page_path.Model(
        bare,
        lookback.Update(trunk).eval().requires_grad_(False),
        label="follow",
        pin="fixture",
    )
    pic = Image.linear_gradient("L").resize((160, 96)).convert("RGB")
    page = reading.take(layout.Page.take(pic, ()))

    def run(p):
        ask = perception.look(None, reading.take("Which?"), p)
        with owner.stream(p.visual() if p else None, reuse=False) as reader:
            turn, receipt = ask.write(reader, limit=3)
            return Response(turn, receipt, owner.about, reader.trail)

    q = run(page)
    assert q.trail.rgb == ink.visual_hash(pic)
    assert q.glyphs == q.turn.glyphs and q.complete == q.turn.result.answer.complete
    r = q.save(tmp_path / "reply")
    doc = json.loads((tmp_path / "reply/reply.json").read_text())
    f = (tmp_path / "reply/attention.f32").read_bytes()
    assert sha256(f).hexdigest() == r["files"]["attention.f32"] == q.trail.digest
    meta = doc["attention"]
    assert np.array_equal(
        np.frombuffer(f, dtype="<f4").reshape(meta["shape"]),
        q.trail.weights.reshape(meta["shape"]),
    )
    assert meta["boxes"][0] == list(q.trail.box(0))
    patch = q.cut(0)
    original = pic.crop(q.trail.box(0))
    assert (
        patch.glyphs.cells[0].original().convert("RGB").tobytes() == original.tobytes()
    )
    assert intake.splice(None, "read ", patch).glyphs.cells[-1] == patch.glyphs.cells[0]
    plain = run(None)
    assert plain.trail is None and "attention" not in plain.export()[0]
    with pytest.raises(ValueError):
        plain.cut(0)
    with pytest.raises(ValueError):
        q.cut(len(meta["boxes"]))
    with pytest.raises(ValueError):
        Response(SimpleNamespace(page=None), {}, {}, q.trail)
