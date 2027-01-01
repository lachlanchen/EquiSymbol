"""Scalar product oracle versus the actual SIMD worker on controlled logits."""

import base64
import json
import shutil
import subprocess
import numpy as np
import pytest
from equisymbol.script_twins import build, bundle


def test_alphabet_bits():
    split = [i in (0, 3, 9, 8191) for i in range(8192)]
    b = build.bitmap(split)
    assert b[:2] == bytes([9, 2]) and b[-1] == 128 and not any(b[2:-1])
    with pytest.raises(ValueError):
        build.bitmap([True] * 2)
    with pytest.raises(ValueError):
        bundle.body({"size": 2, "sha": "0"}, b"xx")
    assert b"function addForms" in bundle.js()


def exhaustive(case, split):
    d = case[:97]
    a = case[97:225]
    b = case[225:289]
    z = case[289]
    x = a - np.logaddexp.reduce(a)
    y = b - np.logaddexp.reduce(b)
    pair = (d[-1] + x[:, None] + y).ravel()
    base = np.where(split, pair - np.logaddexp(0, z), pair)
    alt = np.where(split, pair - np.logaddexp(0, -z), -np.inf)
    return int(np.concatenate([d[:96], base, alt]).argmax())


@pytest.mark.skipif(
    not all(shutil.which(s) for s in ("node", "clang++")),
    reason="Needs browser build tools",
)
def test_sparse_product_matches_free_dense_choice():
    split = np.arange(8192) % 3 == 0
    binary = build.compile_wasm(split, fixture=True)
    rng = np.random.default_rng(351)
    h = rng.standard_normal((300, 305)).astype("<f4")
    h[:, 96] = rng.uniform(3, 15, len(h))
    # Equal coarse and product, a winning unsplit runner-up, a form whose
    # parent would win, a lower-id unsplit tie, and an ordinary Latin/blank tie.
    h[:5] = -1e3
    h[:5, 96] = 10
    h[:5, 97] = 0
    h[:5, 225] = 0
    h[:5, 289] = 0
    h[0, 0] = 10
    h[1, 226] = np.log(0.75)
    h[2, 289] = 2
    h[3, 226:228] = 0
    h[4, :96] = 100
    expect = [exhaustive(x.astype("d"), split) for x in h]
    assert expect[:5] == [0, 97, 96 + 8192, 97, 0]
    js = """
    const input=JSON.parse(require('fs').readFileSync(0,'utf8'));
    const api=new WebAssembly.Instance(new WebAssembly.Module(Buffer.from(input.code,'base64'))).exports;
    const arr=new Float32Array(api.memory.buffer,api.address(6),305);
    console.log(JSON.stringify(input.cases.map(row=>{arr.set(row);return api.checkGlyph()})));
    """
    out = subprocess.run(
        ["node", "-e", js],
        input=json.dumps(
            dict(cases=h.tolist(), code=base64.b64encode(binary).decode())
        ),
        capture_output=True,
        check=True,
        text=True,
    )
    assert json.loads(out.stdout) == expect
