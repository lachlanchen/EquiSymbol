import json
from hashlib import sha256
import numpy as np
import pytest
import torch
from radial.ilm.context import Context, skeleton
from radial.ilm.forecast import PredictiveReader, schedule
from radial.ilm.predict import parser, execute, parse_sites
from radial.stream_folio import Glyph


def fixture(folder):
    torch.manual_seed(133)
    net = Context(skeleton())
    path = folder / "trial.safetensors"
    data = net.package()
    path.write_bytes(data)
    return path, sha256(data).hexdigest()


def test_schedule():
    indices = (1194, 866, 455, 1217, 852, 101, 7, 912)
    order, layout = schedule(14, 1452, indices)
    assert order == indices and len(layout) > 1
    for a, b, h in layout:
        assert set(i + a for i in h) == {t for t in indices if a <= t < b}
    assert parse_sites(["11", "3:6", "9"], 12) == [11, 3, 4, 5, 9]
    for invalid in (["9:9"], ["12"], ["1:4", "2"], ["-2"], ["2:999999999999999"], []):
        with pytest.raises(ValueError):
            parse_sites(invalid, 12)


def test_arbitrary_edit_overlap(tmp_path):
    model = PredictiveReader(*fixture(tmp_path))
    p = model.stream("abcdefghijklmno" * 101)
    q = model.stream("Which?")
    sites = [1021, 705, 673, 815, 885, 12]
    out = model.inspect(q, p, sites, reveal=True)
    assert max(out.coverage) >= 2
    assert out.prediction.positions == tuple(sites)
    assert out.prediction.values.shape == (6, 64)
    assert out.comparison().numel() == 6
    changed = p
    for i in sites:
        changed = changed.replace(i, Glyph(1, 1, bytes([i % 251, 0, 0, 255])))
    again = model.inspect(q.blind(), changed, sites, reveal=False)
    assert torch.equal(out.prediction.values, again.prediction.values)
    assert torch.equal(out.erased.values, again.erased.values)
    assert out.difference.norm() > 0 and again.reference is None
    with pytest.raises(ValueError):
        again.comparison()


def test_cli(tmp_path):
    file, pin = fixture(tmp_path)
    out = tmp_path / "answers"
    args = parser().parse_args(
        [
            "--weights",
            str(file),
            "--sha256",
            pin,
            "--at",
            "1:4",
            "--at",
            "0",
            "--question",
            "Why?",
            "--source",
            "winter",
            "--reveal",
            "--output",
            str(out),
        ]
    )
    report = execute(args)
    assert report["positions"] == [1, 2, 3, 0] and report["channels"] == 64
    data = json.loads((out / "inspection.json").read_bytes())
    with np.load(out / "fields.npz") as arrays:
        assert arrays["positions"].tolist() == report["positions"]
        for key, digest in data["little_endian_float32"].items():
            assert sha256(arrays[key].astype("<f4").tobytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        execute(args)
