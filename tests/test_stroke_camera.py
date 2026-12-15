"""Check isolated and end-to-end browser optics on varied, unnamed marks."""

import json
import subprocess
from base64 import b64encode, b64decode
import numpy as np
import torch
from PIL import Image
import pytest

from radial import build_stroke_camera as build
from radial.stream_typebank import Matcher, pair
from radial.stream_folio import Glyph, Folio


def line(a):
    return b64encode(a).decode("ascii")


def test_inference_across_faces(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(3445)
    m = build.Strokes()
    with pytest.raises(ValueError):
        build.tensors(m)
    for _ in range(12):
        with torch.no_grad():
            m(torch.rand(8, 1, 48, 48))
    m.eval()
    spec = build.export(m)
    rng = np.random.default_rng(16)
    pages = []
    for w, h in [
        (1, 1),
        (32, 32),
        (17, 31),
        (32, 64),
        (48, 48),
        (63, 66),
        (104, 78),
        (128, 128),
        (4, 79),
        (115, 4),
        (120, 89),
        (7, 3),
    ]:
        for j in range(3):
            a = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
            if not j:
                a.fill(255)
                a[2:-2:5, 2:-2, :3] = 10
                a[:, 0, :3] = 0
            if j == 1:
                a[:, :, 3] = 255
                a[:, :, :3] = a[:, :, 0, None]
            pages.append(Glyph.from_image(Image.fromarray(a)))
    records = []
    raw = []
    for c in pages:
        flat = np.stack(pair(c)).tobytes()
        raw.append(np.frombuffer(flat, np.uint8))
        records.append(dict(width=c.width, height=c.height, rgba=line(c.rgba), views=line(flat)))
    file = tmp_path / "query.json"
    file.write_text(json.dumps(dict(net=spec, pages=records)))
    script = """
const data=JSON.parse(require('node:fs').readFileSync(process.argv[1]));
const C=require('./radial/offline/stroke_camera.js');
const assert=require('node:assert/strict');
(async()=>{
 const m=await C.restore(data.net);
 assert.throws(()=>m.embed(new Uint8Array(1)));
 const v=new Float32Array(128);v[0]=1;
 const table=new Float32Array(6*128);
 table[0]=table[128]=table[256]=1;
 const match=C.gallery([2,1,1,1,1],table,-1);
 assert.equal(match(v).accepted,false);
 table[256]=.9;
 assert.equal(match(v).accepted,true);
 assert.equal(C.gallery([2,1,1,1,1],table,.6)(v).accepted,false);
 assert.deepEqual(match(v).best.map(x=>x.index),[0,1,2,3,4]);
 console.log(JSON.stringify(data.pages.map(t=>{
   const c={...t,rgba:Buffer.from(t.rgba,"base64")};
   return {views:Buffer.from(C.process(c)).toString("base64"),isolated:[...m.embed(Buffer.from(t.views,"base64"))],actual:[...m.measure(c)]};
 })));
})();
"""
    reply = json.loads(subprocess.check_output(["node", "-e", script, str(file)]))
    pixels = np.stack([np.frombuffer(b64decode(t["views"]), np.uint8) for t in reply])
    drift = np.abs(pixels.astype(int) - np.asarray(raw))
    pred = Matcher(m).views(Folio(tuple(pages)))["joint"].numpy()
    errors = [np.max(np.abs(pred - [a[k] for a in reply])) for k in ("isolated", "actual")]
    print(len(pages), len(b64decode(spec["kernel"])), drift.max(), drift.sum(), errors)
    assert errors[0] < 3e-5 and errors[1] < 0.005
    assert drift.max() <= 1 and drift.mean() < 0.001
