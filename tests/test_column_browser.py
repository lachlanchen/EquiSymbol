"""Exercise the regular offline code in a separate V8 process."""

import json
import subprocess

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from radial.build_column_filter import HOME, camera, bundle, compile_filter
from radial.stream_column_phase import Phase, locate, observed


@pytest.fixture(scope="module")
def reader(tmp_path_factory):
    folder = tmp_path_factory.mktemp("column")
    torch.manual_seed(781)
    torch.set_num_threads(1)
    model = Phase()
    for _ in range(3):
        model(torch.rand(4, 32, 83))
    model.eval()
    source = (HOME / "frame.js").read_text() + camera() + (HOME / "columns.js").read_text()
    launch = bundle(compile_filter(), model.filters().tobytes())
    code = source + "\n" + launch + '\nconst data = require("fs").readFileSync(0);\n'

    def run(js, payload):
        work = folder / "probe.cjs"
        work.write_text(code + js)
        return subprocess.check_output(["node", work], input=payload)

    return model, run


@pytest.mark.parametrize("size", [1, 3, 82, 391, 642])
def test_angles(reader, size):
    net, run = reader
    sample = np.random.default_rng(75293 + size).random((size, 32)).astype("<f4")
    received = run(
        """
 const raw=PocketColumn.sense(new Float32Array(data.buffer,data.byteOffset,data.length/4));
 process.stdout.write(Buffer.from(raw.buffer));
 """,
        sample.tobytes(),
    )
    a = np.frombuffer(received, dtype="<f4").reshape(size, 4).T
    b = net(torch.from_numpy(sample.T[None])).detach().numpy()[0]
    np.testing.assert_allclose(a, b, atol=8e-6, rtol=3e-6)


@pytest.mark.parametrize("kind", ["phase", "rate"])
def test_readout(reader, kind):
    _, run = reader
    n = 799
    theta = np.linspace(-0.05, 28, n) + np.random.default_rng(6412).normal(0.0, 0.031, n)
    raw = np.stack(
        (np.cos(2 * np.pi * theta), np.sin(2 * np.pi * theta), np.linspace(-1.0, 2, n), np.ones(n)),
        axis=-1,
    ).astype("<f4")
    js = run(
        'console.log(JSON.stringify(PocketColumn.cuts(new Float32Array(data.buffer,data.byteOffset,data.length/4),"'
        + kind
        + '")))',
        raw.tobytes(),
    )
    ref = locate(torch.stack(observed(torch.from_numpy(raw.T[None]))).numpy()[:, 0], kind)
    np.testing.assert_allclose(json.loads(js), ref, atol=2e-4)


def bands(run, img):
    return json.loads(
        run(
            """const page=PocketColumn.prepare({width:%d,height:%d,rgba:data});
    const b=PocketColumn.bands(page);
    const q=PocketColumn.locate(page,b.bands,true);
    console.log(JSON.stringify({b,q}));"""
            % img.size,
            img.convert("RGBA").tobytes(),
        )
    )


def test_blank_route(reader):
    _, run = reader
    out = bands(run, Image.new("L", (289, 330), 128))
    assert out["q"] == []


@pytest.mark.parametrize("vertical", [False, True])
def test_order_of_regular_bands_in_both_polarities(reader, vertical):
    _, run = reader
    im = Image.new("L", (717, 414), 230)
    pen = ImageDraw.Draw(im)
    for j in range(8):
        for i in range(18):
            x, y = 22 + 36 * i, 20 + 49 * j
            pen.rectangle((x, y, x + 24, y + 26), outline=20, width=3)
            pen.line((x + 4, y + 10, x + 24, y + 10), fill=38, width=3)
    if vertical:
        im = im.transpose(Image.Transpose.TRANSPOSE)
    out = bands(run, im)
    stable = out["b"]["bands"]
    assert out["b"]["v"] == vertical
    assert len(stable) == 8
    assert [r["box"][int(not vertical)] for r in stable] == sorted(
        (r["box"][int(not vertical)] for r in stable), reverse=vertical
    )
    other = bands(run, Image.fromarray(255 - np.asarray(im)))
    assert other == out
    for row in out["q"]:
        for arm in ("phase", "rate", "projection"):
            for x, y, x1, y1 in row[arm]["boxes"]:
                assert 0 <= x < x1 <= im.width and 0 <= y < y1 <= im.height
