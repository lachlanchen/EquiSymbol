from zipfile import ZipFile
import numpy as np
import torch
import pytest
from research import emit_stream_impressions as emit, grade_stream_impressions as report
from radial.stream_impressions import Sharpen
from radial.stream_visual_encoder import Names, MASK


def test_source_intervention():
    x = torch.rand((160, 384))
    where = torch.arange(178 % 80, 160, 8)
    a, b, d = emit.input_arrays(x, where, True)
    x[where] = torch.rand_like(x[where])
    c, j, _ = emit.input_arrays(x, where, True)
    assert torch.equal(a, c) and torch.equal(j, b)
    assert (b[0, d] == MASK).all() and a[0, d].count_nonzero() == 0
    assert not torch.equal(a, emit.input_arrays(x, where, False)[0])


def test_complete_intervals():
    x = np.ones((3, 16), bool)
    x[0, 0] = False
    x[1, 3:6] = False
    assert report.blocks(x).sum(1).tolist() == [7, 7, 8]
    assert report.blocks(x).shape == (3, 8)
    labels = np.array([report.reserve.pages.GROUPS[i] for i in [0, 2, 0]])
    b = report.weights(labels, 3, draws=100)
    assert (b[:, 1] == 1).all() and np.max(b[:, 2]) == 2
    r = report.contrast(b, np.ones_like(x), x, np.zeros_like(x))
    assert r["n"] == 48 and r["gains"] == 44 and r["difference"] == 44 / 48
    assert r["ci95"][0] > 0.8


def test_strict_floors():
    counts = dict(paragraphs=256, ideographs=1024, paragraphs_with_ideographs=64)
    source = {k: dict(ci95=[0.01, 0.04], undefined=0) for k in ("image_all", "image_cjk", "name_all")}
    data = {
        k + "-" + t: {j: dict(v) for j, v in source.items()}
        for k in emit.SCORES
        for t in ("dense", "nearest", "raw")
    }
    assert report.decision(counts, data)["learned"] == "compact"
    data["compact-dense"]["image_all"]["ci95"] = [-0.01, 0.02]
    assert report.decision(counts, data)["learned"] == "dense"
    data["dense-raw"]["name_all"]["ci95"] = [-0.02, 0.05]
    assert report.decision(counts, data)["learned"] is None
    counts["ideographs"] -= 1
    assert not report.decision(counts, data)["eligible"]


@torch.inference_mode()
def test_emit_then_score(monkeypatch, tmp_path):
    # A complete four-coordinate head, including all positions of a truncated field.
    torch.manual_seed(4)
    torch.set_num_threads(1)
    size = 913
    for obj in (emit, report):
        monkeypatch.setattr(obj, "SIZE", size)
    monkeypatch.setitem(emit.SHAPES, "dense", size)
    monkeypatch.setattr(report, "ROOT", tmp_path)
    bank = torch.randint(256, (size, 256), dtype=torch.uint8)
    data0 = torch.randint(256, (32, 256), dtype=torch.uint8)
    keys = [({"index": 12}, "")]
    layers = Names().eval()
    coords = emit.prototype(layers, bank)
    coords.numpy().astype("<i2").tofile(tmp_path / "prototypes.i16")
    near = emit.Dictionary(bank).nearest(data0)
    predictions = {"ids": np.array([12])}
    with ZipFile(tmp_path / emit.ART, "x") as output:
        for k in emit.ARMS:
            if k == "raw":
                pixels, fields = data0, {}
            elif k == "nearest":
                pixels = bank[near.index]
                fields = dict(address=near.index, tie=near.ties, d2=near.distance)
            else:
                net = layers if k == "frozen" else Sharpen(k, size).eval()
                pixels, fields = emit.rank(k, net, data0, bank, coords, tmp_path)
            png = emit.record(pixels, k, [12], output)
            fields.update(emit.measurements(layers, png, torch.device("cpu")))
            for field, t in fields.items():
                predictions[k + "_" + field] = t.numpy().reshape((1, 2, 16) + t.shape[1:])
    np.savez(tmp_path / emit.NPZ, **predictions)
    images, calls = report.open_outputs(keys, bank.numpy())
    expected = np.arange(16).reshape(1, 16)
    expected[0, -1] = -1
    bits, audit = report.verify_laws(calls, images, bank.numpy(), expected)
    assert audit["dense"]["rows"] == 32
    assert np.isinf(bits["compact"]).sum() == 2
    ref = dict(
        pixels=bank[:16].numpy()[None],
        codes=np.arange(18000, 18016).reshape(1, 16),
        rank=expected,
        aliases=np.ones_like(expected),
    )
    metrics = report.variables(ref, images, calls, bits)
    assert metrics["dense"]["image"].shape == (1, 2, 16)
    a, b = report.summarize(keys, ref, metrics, np.ones((6, 1)))
    assert a["hidden"]["all"]["dense"]["bits"]["finite"] == 15
    assert b["compact-dense"]["image_all"]["n"] == 16
    calls["nearest_address"][0, 0, 0] = -1
    with pytest.raises(AssertionError):
        report.verify_laws(calls, images, bank.numpy(), expected)


def test_guard_before_ledger():
    with pytest.raises(ValueError):
        emit.authenticate("")
