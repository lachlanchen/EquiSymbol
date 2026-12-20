"""No held prompts, answer columns or fitted language model."""

from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import pytest
from research.visual_input import projection as p


def test_projection(monkeypatch):
    if not Path(".local/multimodal/base/tokenizer.json").exists():
        pytest.skip("Local tokenizer")
    p.torch.set_num_threads(1)
    processor = p.device.pp.processor()
    monkeypatch.setattr(
        p.layout,
        "read",
        lambda _, pic: p.layout.Page.take(
            pic, [p.layout.Place((20, 20, 60, 50), 0, 0.75)]
        ),
    )
    text = "Please translate the following. 两把钥匙和一条绳子。"
    with ZipFile(BytesIO(), "w") as z:
        views, h, im = p.s.render(processor, text, z, set())
        card = dict(
            id="x",
            task="test",
            i=0,
            text=text,
            wording=p.c.digest(text),
            views=views,
            png=h,
            visual=im,
        )
        row = p.row(processor, object(), z, card)
    meta = p.summarize([row])
    assert p.accepted(meta)
    assert meta["picture"]["pixels"] > 0 and meta["text"]["cells"] == len(text)
    meta["picture"]["exact_prompt"] = 0
    assert not p.accepted(meta)


def test_wrong_dialog():
    s = dict(
        text=dict(
            requests=2, exact_prompt=2, paths={"typed": 1, "picture": 1}, unknown=1
        ),
        picture=dict(requests=1, same_ink=1, exact_prompt=1),
    )
    assert not p.accepted(s)
    with pytest.raises(ValueError):
        p.ids("hello", "invalid")
