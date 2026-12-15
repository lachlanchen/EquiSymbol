"""Compare the browser with physical measurement and all legal Torch scores."""

import base64
import json
import subprocess
import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from radial.build_address import HOME, MODELS, compact, kernel
from radial.ilm import ink, point
from radial.stream_folio import Glyph


def coded(v):
    return base64.b64encode(v).decode()


def run(data, work):
    script = (
        (HOME / "address.js").read_text()
        + """
    const value=JSON.parse(require("node:fs").readFileSync(0));
    const decode=x=>Uint8Array.from(Buffer.from(x,"base64"));
    const item=x=>({...x,rgba:decode(x.rgba)});
    const bytes=x=>Buffer.from(x.buffer,x.byteOffset,x.byteLength).toString('base64');
    """
        + work
    )
    out = subprocess.run(
        ["node", "-e", script],
        input=json.dumps(data).encode(),
        stdout=subprocess.PIPE,
        check=True,
        timeout=120,
    )
    return json.loads(out.stdout)


def data():
    rng = np.random.default_rng(6455)
    for i in range(800):
        w, h = rng.integers(1, 71, 2).tolist()
        if i == 0:
            w = h = 32
        if i == 1:
            w = h = 16
        if i == 2:
            w = h = 64
        if i == 3:
            w = h = 48
        if i == 4:
            w = h = 1
        bits = rng.integers(0, 256, (h, w, 4), dtype="u1")
        if i % 2 == 0:
            bits[:, :, 3] = 255
        if i % 3 == 1:
            bits[:, :, 0:2] = bits[:, :, 2:3]
        if i % 17 == 0:
            bits[1:] = 255
        if i % 19 == 0:
            bits[:] = 255
        yield Glyph(w, h, bits.tobytes())


def test_thumbnails():
    cells = list(data())
    line = np.arange(len(cells), dtype="i4") // 26
    reference = ink.bands(ink.shapes(cells), line)
    test = run(
        [
            dict(line=int(j), width=g.width, height=g.height, rgba=coded(g.rgba))
            for j, g in zip(line, cells, strict=True)
        ],
        "console.log(JSON.stringify(bytes(Address.samples(value.map(item)).raw)))",
    )
    measured = np.frombuffer(base64.b64decode(test), dtype="u1").reshape(reference.shape)
    if not np.array_equal(measured, reference):
        i, j = np.where(measured != reference)
        examples = [
            (int(r), cells[r].width, cells[r].height, int(t), int(measured[r, t]), int(reference[r, t]))
            for r, t in zip(i[:7], j[:7])
        ]
        print("deltas", len(set(i)), len(i), sum(j >= 256), examples)
    assert np.array_equal(measured, reference)


def test_points():
    torch.set_num_threads(1)
    a = point.Point()
    a.load_state_dict(load_file(str(MODELS / "predict.safetensors")))
    a.eval()
    cells = list(data())[:177]
    lines = np.array([0, *([1] * 35), *([5] * 4), *([6] * 137)], np.int32)
    feat = ink.bands(ink.shapes(cells), lines)
    q = ink.key(cells[3:27])
    tests = [q[:1], q[:2], q[:9], q, np.zeros((13, 268), "u1")]
    obj = dict(
        kernel=coded(kernel()),
        weights=coded(compact()),
        features=coded(feat),
        lines=lines.tolist(),
        keys=[coded(z) for z in tests],
    )
    new = run(
        obj,
        """
    const m=Address.reader(decode(value.kernel),decode(value.weights));
    m.install({raw:decode(value.features),lines:new Int32Array(value.lines)});
    console.log(JSON.stringify(value.keys.map(q=>m.predict(decode(q),true).map(z=>({...z,logits:bytes(z.logits)})))));
    """,
    )
    with torch.inference_mode():
        for k, answers in zip(tests, new, strict=True):
            query = np.zeros((1, 1, 24, 268), "u1")
            query[0, 0, : len(k)] = k
            field = point.Field(torch.from_numpy(feat)[None], torch.from_numpy(lines)[None])
            request = point.Request(torch.from_numpy(query), torch.tensor([[len(k)]]))
            logits = a(field, request).logits[0, 0]
            poses = point.indices(logits)
            probs = logits.softmax(-1)
            for i, r in enumerate(answers):
                x = np.frombuffer(base64.b64decode(r["logits"]), "<f4")
                v = logits[i].numpy()
                mask = np.isfinite(v)
                assert np.array_equal(mask, np.isfinite(x))
                err = np.abs(x[mask] - v[mask])
                assert err.max() < 0.00025
                assert poses[i] == r["code"]
                assert r["p"] == pytest.approx(float(probs[i].max()), abs=3e-5)
                assert r["absent"] == pytest.approx(float(probs[i, -1]), abs=3e-5)


def test_guard():
    with pytest.raises(ValueError):
        compact(b"wrong")
    checks = run(
        {},
        """let n=0;
    for(const cells of [[],new Array(25).fill({})]){
       try{Address.samples(cells,true)}catch(e){n++}
    }
    console.log(JSON.stringify(n));""",
    )
    assert checks == 2
