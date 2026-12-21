import torch
import pytest
from PIL import Image

from equisymbol.visual_dialogue import atlas_book as a, order_paths as p
from research.local_illustrations import portable


def test_all_public_references(tmp_path):
    b = a.Atlas()
    assert b.counts == dict(oracle=814, bronze=1076, seal=1586)
    assert b.lookup("水").head == "水" and b.lookup("日").head == "日"
    assert b.lookup(" 水") is None and b.lookup("water") is None
    n = 0
    for key, page in b.entries.items():
        assert key == page.head and not page.sections
        for x in page.pictures:
            assert x["c"] == key and x["file"].startswith("File:" + key + "-")
            assert b.picture(x).startswith(b"\x89PNG")
            n += 1
    assert n == 3476
    with a.open_book() as active:
        assert active.identity == b.identity
    q = tmp_path / "forms.html"
    q.write_bytes(b"bad")
    with pytest.raises(ValueError):
        a.Atlas(q)
    with pytest.raises(ValueError):
        b.picture(page.pictures[0] | dict(raster="bad"))
    with pytest.raises(ValueError):
        a.open_book("typo")


def test_order_projection():
    torch.manual_seed(124)
    original = p.o.Direction().eval()
    tensors = {"read." + k: v for k, v in original.state_dict().items()}
    state, summary = portable.selected(p.Direction, "read.", tensors)
    reduced = p.Direction().eval()
    reduced.load_state_dict(state, strict=True)
    assert (
        len(portable.compare(reduced, tensors)) == 3 and len(summary["discarded"]) > 0
    )
    photo = Image.new("RGB", (70, 64), "white")
    a = p.o.examine(original, photo, None, identify=False)
    b = reduced.read(photo)
    assert a.reverse == b["reverse"] and a.task == b["state"]
    assert list(a.probabilities) == b["probabilities"]
    with pytest.raises(ValueError):
        reduced.train().read(photo)


def test_authentication(tmp_path):
    f = tmp_path / "weights"
    f.write_bytes(b"")
    with pytest.raises(ValueError):
        p.load_model(p.Direction, f, "bad")
