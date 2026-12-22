"""Numerical check of the external OCR control on a generated, nonstudy sign."""

from PIL import Image, ImageDraw
import numpy as np
import pytest
import torch
from research.visual_competition import reference as ref


def test_selected_language():
    assert len(ref.CHARS) == 94
    assert ref.cases(" ＡＰＰＬＥ\n") == ("APPLE", "apple", "Apple")
    assert ref.cases("0045") == ("0045",)
    assert ref.cases("墨水") == () and ref.cases("New York") == ()
    assert ref.cases("r" * 26) == () and ref.cases(" ") == ()
    assert ref.cases("MixedCase") == (
        "MixedCase",
        "mixedcase",
        "MIXEDCASE",
        "Mixedcase",
    )


@pytest.mark.skipif(
    not (ref.ROOT / ref.WEIGHT).is_file(), reason="External reference files"
)
@torch.inference_mode()
def test_causal_and_setup():
    torch.set_num_threads(1)
    model = ref.Reference.load()
    from torchvision import transforms as T

    photo = Image.new("RGB", (94, 26), "white")
    ImageDraw.Draw(photo).text((2, 4), "Example 3", fill="black")
    boxes = [(0, 0, 60, 23), (0, 0, 75, 21)]
    inputs = ref.crop(photo, boxes)
    batch = ref.pixels(inputs, "cpu")
    original = T.Compose(
        [
            T.Resize((32, 128), T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(0.5, 0.5),
        ]
    )
    assert torch.equal(batch, torch.stack([original(photo.crop(b)) for b in boxes]))
    tokenizer = model.tokenizer
    official = model.net(tokenizer, batch)
    words, prob = tokenizer.decode(official.softmax(-1))
    assert [z["text"] for z in model.greedy(inputs)] == words
    memory = model.net.encode(batch)
    parts = []
    for s in ref.cases("Example"):
        values = model.steps(memory, s)
        direct = []
        ids = tokenizer.encode([s]).expand(len(batch), -1)
        for i in range(len(s) + 1):
            q = model.net.pos_queries[:, i : i + 1].expand(len(batch), -1, -1)
            v = model.net.decode(ids[:, : i + 1], memory, tgt_query=q)
            logp = model.net.head(v).squeeze(1).double().log_softmax(-1)
            direct.append(logp[:, ids[0, i + 1]])
        z = torch.stack(direct, 1)
        assert torch.allclose(values, z, atol=6e-5, rtol=1e-6)
        parts.append(torch.exp(z.sum(-1)))
    theory = torch.stack(parts).sum(0).log().numpy()
    np.testing.assert_allclose(
        model.sites(photo, boxes, ref.cases("Example")), theory, atol=1.5e-4
    )
    assert model.force(inputs, ()).tolist() == [0, 0]
    assert sum(p.numel() for p in model.net.parameters()) == 23832671
    with pytest.raises(ValueError):
        model.force(inputs, ("1", "1"))
