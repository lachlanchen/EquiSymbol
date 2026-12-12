import hashlib

import numpy as np
import pytest
from PIL import Image
from safetensors.torch import save
import torch

from radial.stream_caption import cluster, neighbor_box, thumbnail, grayscale, ReaderNet, CaptionReader
from radial.stream_plate import Item, capture


def figures(n=6):
    return [Item(0.95, "column", (100, 5 + 36 * i, 122, 27 + 36 * i)) for i in range(n)]


def test_cluster_keeps_outlier_anonymous():
    a = figures()
    a.insert(2, Item(0.7, "head", (12, 40, 19, 43)))
    a.reverse()
    assert cluster(a) == (6, 5, 3, 2, 1, 0)
    assert not cluster(a + 6 * [a[4]])
    assert not cluster(figures(1))
    assert cluster(figures(3)) == (0, 1, 2)
    picture = Image.new("L", (170, 240))
    assert len(capture(picture, a)) == 7


def test_crop_and_alpha():
    pic = Image.new("RGBA", (200, 60), (0, 0, 0, 0))
    assert not thumbnail(grayscale(pic), neighbor_box(200, 60, figures()[0].box)).any()
    with pytest.raises(ValueError):
        neighbor_box(10, 10, figures()[0].box)
    assert neighbor_box(100, 100, (98, 50, 100, 53)) is None


def test_restore_and_abstain(tmp_path):
    model = ReaderNet(3)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.net[-1].bias[2] = 5.0
    raw = save(model.state_dict())
    file = tmp_path / "labels"
    file.write_bytes(raw)
    r = dict(
        labels=[None, "a", "b"], mode="caption", model=hashlib.sha256(raw).hexdigest(), threshold=0.9
    )
    page = Image.new("L", (172, 240))
    caps = CaptionReader.load(file, r).read(page, figures())
    assert len(caps) == 6 and all(z.label == "b" for z in caps)
    assert all(not z.label for z in CaptionReader.load(file, dict(r, threshold=1)).read(page, figures()))
    with pytest.raises(ValueError):
        CaptionReader.load(file, dict(r, model=""))
    with pytest.raises(ValueError):
        CaptionReader.load(file, r).read(page, figures(), [1, 1])
    assert np.isfinite(caps[0].confidence)
