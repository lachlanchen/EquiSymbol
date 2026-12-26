from hashlib import sha256
import numpy as np
from PIL import Image
import pytest
from safetensors.torch import save
import torch

from equisymbol.visual_dialogue import change_field as field
from research.second_look import prints, fit


def test_first_max_through_all_rows():
    r = np.random.default_rng(111)
    for n in [1, 8, 96, 97, 117, 128, 310, 463, 512]:
        for hi in (1, 2, 65536):
            for _ in range(8):
                values = r.integers(hi, size=n).tolist()
                totals = [sum(values[i : i + 96]) for i in range(max(n - 95, 1))]
                assert field.select(values) == (totals.index(max(totals)), max(totals))
    for value in ([], [0, -1], [65536], [1.01]):
        with pytest.raises(ValueError):
            field.select(value)


def test_context_and_resize(tmp_path):
    n = field.Model().eval()
    raw = save(n.state_dict())
    path = tmp_path / "fit"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        field.Model.load(path, "0" * 64)
    t = field.Model.load(path, sha256(raw).hexdigest())
    rng = np.random.default_rng(555)
    for h, w in [(1, 1), (23, 21), (96, 113), (101, 87), (337, 1024), (259, 497)]:
        image = Image.fromarray(rng.integers(256, size=(h, w, 3), dtype=np.uint8))
        focus = t.read(image)
        assert n.read(image) == focus
        for final in (True, False):
            top = max(0, h - 96) if final else focus.top
            x = np.asarray(focus.crop(image, final=final))
            assert (
                x == np.asarray(image)[top : top + 96].repeat(2, 0).repeat(2, 1)
            ).all()
        image.putpixel((0, 0), (255, 255, 255))
        with pytest.raises(ValueError):
            focus.crop(image)


def test_visual_targets_no_change_outside_insert():
    for face in ("fixed_cells", "proportional"):
        source = "一串文字。" * 64
        qs = ["第几个？", "这是第几个带有标点的长句子？" * 4]
        a, b = [prints.fields(source, q, face) for q in qs]
        assert a[0].tobytes() == b[0].tobytes()
        sa, sb = prints.aligned([a[1], b[1]])
        changed = prints.change((sa, sb))
        assert changed.any()
        for kind, pages in prints.training(source, qs, face):
            if kind == "end":
                continue
            mask = prints.change(pages)
            offset = 0 if kind == "first" else a[0].height // 64 * 32
            assert mask.sum() == changed.sum() and np.array_equal(
                mask[offset : offset + len(changed)], changed
            )


def test_gradient_and_reset():
    rng = torch.Generator().manual_seed(31)
    source = {
        h: [
            (
                torch.randint(256, (h // 4, 32), dtype=torch.uint8, generator=rng),
                torch.rand(h // 8, generator=rng),
            )
            for _ in range(17)
        ]
        for h in (88, 128)
    }
    a, r = fit.fit(source)
    b, t = fit.fit(source)
    assert len(r) == len(t) == 5
    assert all(x["steps"] == 4 and x["images"] == 34 for x in r)
    assert [(x["order"], x["mean_bce"]) for x in r] == [
        (x["order"], x["mean_bce"]) for x in t
    ]
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())


def test_regret_and_rounding():
    r = np.random.default_rng(14)
    for n in (4, 11, 15):
        for _ in range(64):
            y = r.random(n)
            f = r.random(n)
            z = np.rint(f * 65535) / 65535
            for k in (1, n // 2, n):
                windows = np.lib.stride_tricks.sliding_window_view(
                    np.r_[np.zeros(n), np.ones(k), np.zeros(n)], n
                )[k : n + 1]
                a = windows[(windows @ y).argmax()]
                b = windows[(windows @ z).argmax()]
                left = ((a - b) @ y) ** 2
                d = ((a - b) ** 2).sum()
                assert d == 2 * (k - a @ b)
                assert left <= d * ((z - y) ** 2).sum() + 1e-12
