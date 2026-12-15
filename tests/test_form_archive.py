from __future__ import annotations
from io import BytesIO
from hashlib import sha256
import gzip
import json

import numpy as np
from PIL import Image
import pytest

from radial import form_archive as archive, form_ink as ink, form_material as pages
from radial.build_local_chronicle import enrolled
from radial.form_link import Link
from research.local_chronicle_camera import inspect, quantize
from research.chronicle_browser_parity import compare


def test_preserve_opaque_source_bits():
    rng = np.random.default_rng(1017)
    for side, size in ((32, 128), (64, 512)):
        source = rng.integers(0, 2, (side, side), dtype="u1")
        plane = 255 - 255 * source
        raw = np.packbits(source).tobytes()
        signature = dict(offset=3, size=size, sha=sha256(raw).hexdigest())
        png, n, h = archive.read_mark(b"abc" + raw + b"de", signature)
        assert n == side and h == sha256(plane.tobytes()).hexdigest()
        assert Image.open(BytesIO(png)).convert("L").tobytes() == plane.tobytes()
        with pytest.raises(ValueError):
            archive.read_mark(b"abc" + bytes(len(raw)), signature)


def test_ambiguous_print_does_not_attach():
    marks = {
        "chars": "aAbc",
        "tiles": pages.pack(bytes([3]) * 2048 + bytes([4]) * 1024 + bytes([3]) * 1024),
    }
    rows = [
        dict(head="a", names=["A"], fields=[None, None, None, 0]),
        dict(head="b", names=["c"], fields=[1]),
        dict(head="d", names=[], fields=[2]),
    ]
    assert archive.lookup(rows, marks, False).find(bytes([3]) * 1024) == 0
    assert archive.lookup(rows, marks, True).find(bytes([3]) * 1024) is None
    records = list(enrolled(dict(font=marks, book=dict(rows=rows))))
    assert [len(v) for v in records] == [1, 2, 1]
    assert records[1][0][1] == bytes([4]) * 1024
    with pytest.raises(ValueError):
        archive.prints(dict(marks, chars="abcd!"))


def test_quantized_exclusion():
    r = np.random.default_rng(2018)
    directions = r.normal(size=(128, 128))
    x = (directions / np.linalg.norm(directions, axis=1, keepdims=True)).astype("f")
    v, y = quantize(x)
    assert v.nbytes == 128 * 128 and np.max(abs(np.linalg.norm(y, axis=1) - 1)) < 1e-5
    assert np.max(np.linalg.norm(x - y, axis=1)) <= np.sqrt(128) / 127
    ids = np.arange(len(x))
    a, b = inspect(x, y, ids, ids, ids)
    assert a["n"] == 64 and a["float32"]["top5"] == a["quantized"]["top5"] == 0
    for i, row in enumerate(b):
        for points, key in [(x, "original"), (y, "compressed")]:
            by_score = sorted(set(range(len(x))) - {i}, key=lambda j: -float(points[j] @ x[i]))[:5]
            assert by_score == row[key]
    with pytest.raises(ValueError):
        quantize(np.zeros((3, 128)))


def test_cross_runtime_comparison(tmp_path):
    q = ink.text_folio("abc")
    keys = tuple(ink.print_cell(s) for s in ink.TITLES)
    packet = Link(keys).encode(0, [0, 2])
    colors = q.cells[0].digest
    label = "X"
    sample = dict(id=label, split="one", question="abc")
    out = dict(
        position=0, page=None, slots=[0, 2], stop=True, shortcut=False, cells=[colors], returned=[]
    )
    saved = dict(
        id="serif/original/" + label,
        face="serif",
        view="original",
        question=q.fingerprint,
        joint=dict(legal=out, pointer=bytes(12).hex(), logits=bytes(49 * 4).hex()),
    )
    original, raw = tmp_path / "native.gz", tmp_path / "browser.gz"
    original.write_bytes(gzip.compress(json.dumps(saved).encode()))
    browser = dict(
        **out,
        id=label,
        pointer=[0, 0, 0],
        ms=0.1,
        logits=[0] * 49,
        question=q.fingerprint,
        wire=packet.hex(),
    )
    raw.write_bytes(gzip.compress(json.dumps(browser).encode()))
    assert compare([sample], raw, original)["counts"]["delivered"] == 1
    browser["cells"] = []
    raw.write_bytes(gzip.compress(json.dumps(browser).encode()))
    assert compare([sample], raw, original)["different"][0]["changed"] == ["cells"]
    browser["wire"] = Link(keys).encode(2, []).hex()
    raw.write_bytes(gzip.compress(json.dumps(browser).encode()))
    with pytest.raises(AssertionError):
        compare([sample], raw, original)
