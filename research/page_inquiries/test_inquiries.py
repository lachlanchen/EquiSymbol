"""The same question can follow different earlier answers without changing its prompt."""

from io import BytesIO
from types import SimpleNamespace

import torch
import pytest
from PIL import Image, ImageDraw

from . import generator as g


def test_boundary():
    proc = SimpleNamespace(vision_end_token_id=5, image_token_id=4)

    def batch(ids):
        return dict(input_ids=torch.tensor([ids]))

    assert g.boundary(proc, batch([2, 3, 4, 4, 5, 1])) == (5, 2)
    for ids in ([2, 3, 4, 4, 5, 5, 1], [2, 3, 4, 9, 5, 1], [2, 3, 5, 4, 1], [2, 3, 4, 5]):
        with pytest.raises(AssertionError):
            g.boundary(proc, batch(ids))


def test_no_lookahead():
    class One:
        def __getitem__(self, j):
            if j == 1:
                raise AssertionError("Question two read before the first prompt")
            return "X"

    x = g.prep.turn(dict(questions=One(), key="en-reddit"), 0, "image")
    assert x[0]["content"][-1]["text"].endswith("X")


@pytest.mark.skipif(
    not (g.prep.release.ROOT / "config.json").exists(), reason="Requires the processor files"
)
@torch.inference_mode()
def test_official_cache(monkeypatch):
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    torch.manual_seed(808)
    # Exercise the installed implementation on CPU without reading its trained weights.
    cfg = Qwen3VLConfig(
        text_config=dict(
            vocab_size=151936,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=32,
            rope_scaling={"rope_type": "default", "mrope_section": [6, 5, 5]},
        ),
        vision_config=dict(
            depth=2,
            hidden_size=32,
            intermediate_size=48,
            num_heads=2,
            patch_size=16,
            out_hidden_size=32,
            num_position_embeddings=64,
            deepstack_visual_indexes=[0],
        ),
    )
    model = Qwen3VLForConditionalGeneration(cfg).eval()
    proc = g.prep.processor()
    monkeypatch.setattr(g.primary, "LIMIT", 3)
    raw = Image.new("L", (192, 96), 255)
    ImageDraw.Draw(raw).text((12, 12), "A line of ink", 0)
    sink = BytesIO()
    raw.save(sink, format="PNG")
    image = sink.getvalue()
    histories = []
    for question in ["Which words appear?", "What?"]:
        doc = dict(id=1, key="en-reddit", questions=[question, "What appears after line?"])
        _, f = g.prep.encode(proc, doc, 0, "image", image)
        y, cache, _ = g.generation(model, proc, "cpu", f, [])
        edge, n = g.boundary(proc, f)
        cache.crop(edge)
        assert g.memory(cache)["length"] == edge
        a, follow = g.suffix(proc, doc, n)
        z, _, _ = g.generation(model, proc, "cpu", follow, [], cache)
        t, raw = g.prep.encode(proc, doc, 1, "image", image)
        assert t == a
        assert all(torch.equal(raw[k], v) for k, v in follow.items())
        expected, _, _ = g.generation(model, proc, "cpu", raw, [])
        assert z == expected and len(y["ids"]) == 3
        histories.append(z)
    assert histories[0] == histories[1]
