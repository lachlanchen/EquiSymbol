"""Numerical checks independent of the trained weights and screen experiments."""

import itertools
import json
import shutil
import subprocess

import numpy as np
import pytest

from equisymbol.portable_lines import build
from equisymbol.visual_runs import expected
from research.portable_lines.grade import compare


def levels():
    for w in range(1, 5):
        yield from itertools.product(range(2), repeat=w)


def examples():
    yield from itertools.product(list(levels()), repeat=2)
    for x in [0, 1, 2, 95]:
        yield [x] * 256, [x] * 704
    yield [0, 1, 0, 1] * 12, [0, 1, 0, 1] * 17
    g = np.random.default_rng(20261231)
    for _ in range(64):
        a = int(g.integers(2, 130))
        b = int(g.integers(2, 400))
        yield (
            g.choice([0, 1, 2, 95], size=a).tolist(),
            g.choice([0, 1, 2, 95], size=b).tolist(),
        )


def toolchain():
    if not shutil.which("node") or not shutil.which("clang++"):
        pytest.skip("No local wasm compiler or host")
    try:
        build.link()
    except StopIteration:
        pytest.skip("Install wasm-ld")


def test_all_masks(tmp_path):
    toolchain()
    cases = list(examples())
    p = tmp_path / "geometry.wasm"
    p.write_bytes(build.compile_wasm(probe=True))
    script = """
const fs=require('node:fs');
const g=new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(process.argv[1]))).exports;
if(g.features(1,961)||g.features(257,900)||g.features(1,1))throw Error();
let rows=[];
const bits=new Uint8Array(g.memory.buffer,g.address(1),960);
for(const [q,s] of JSON.parse(fs.readFileSync(0,"utf8"))){
    const n=q.length+s.length;
    bits.set(q.concat(s));
    let a=g.features(q.length,n);
    if(!a)throw Error();
    const f=new Float32Array(g.memory.buffer,a,24*n);
    const values=f.filter((x,j)=>j%24<18);
    rows.push(Buffer.from(values.buffer));
}
process.stdout.write(Buffer.concat(rows));
"""
    out = subprocess.check_output(
        ["node", "-e", script, str(p)], input=json.dumps(cases).encode()
    )
    at = 0
    for q, s in cases:
        a = np.asarray(q)
        b = np.asarray(s)
        equal = (a[:, None] == b[None, :]) & (a[:, None] != 95)
        ref = expected(np.where(a == 95, -1, a), equal)
        assert out[at : at + ref.nbytes] == ref.tobytes()
        at += ref.nbytes
    assert at == len(out)


def test_no_dependencies(tmp_path):
    toolchain()
    file = tmp_path / "normal.wasm"
    file.write_bytes(build.compile_wasm())
    script = """
const mod=new WebAssembly.Module(require('node:fs').readFileSync(process.argv[1]));
if(WebAssembly.Module.imports(mod).length)throw Error();
const g=new WebAssembly.Instance(mod).exports;
if(g.features||g.read(-1,10,0,7)||g.camera(771)||g.reserve(512,1)||g.reserve(4,-1)||g.reserve(3,150000000))throw Error();
"""
    subprocess.run(["node", "-e", script, str(file)], check=True)


def test_pairing():
    def row(value):
        return {k: value for k in ("exact", "f1", "physical")}

    cases = [dict(local=row(int(i // 4 < 96)), lines=row(0)) for i in range(768)]
    a = compare(cases)
    assert a["f1"]["estimate"] == 0.5
    assert a["exact"]["interval"] == a["physical"]["interval"]
    assert a["f1"]["interval"][0] < 0.45
    assert a["f1"]["interval"][1] > 0.55
