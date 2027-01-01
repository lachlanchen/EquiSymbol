"""Use the ordinary Python wire as an independent reader and producer."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import pytest
from PIL import Image, ImageDraw
import torch

from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph, Folio
from equisymbol.paired_stream import PairedStrip
from equisymbol.open_reading import build, pack
from equisymbol.paired_type import Refinement


def test_axes_fold():
    m = Refinement("pair")
    h = torch.randn((3, 6, 192))
    a, b = pack.fold(m)
    z = h @ a.T + b
    for explicit, compiled in zip(m.axes(h), z.split([128, 64], -1), strict=True):
        torch.testing.assert_close(
            explicit, compiled.log_softmax(-1), rtol=2e-6, atol=2e-6
        )


def test_wasm_build():
    if not shutil.which("clang++"):
        pytest.skip("requires clang and wasm-ld")
    try:
        assert build.compile_wasm().startswith(b"\x00asm")
    except StopIteration:
        pytest.skip("requires wasm-ld")


@pytest.mark.skipif(not shutil.which("node"), reason="requires Node with WebCrypto")
def test_wire(tmp_path):
    codec = lexicon()
    x = "Let's read the new chapter. 青青子衿，悠悠我心。\nΕλληνικά. 戶外 𓀀 ✳ 12月  "
    cell = codec.alphabet.spelling.cell
    p = Image.new("RGBA", (29, 23), "white")
    ImageDraw.Draw(p).line((23, 4, 4, 19, 23, 19, 4, 4), fill="#334466", width=2)
    glyph = Glyph.from_image(p)
    expected = Folio(tuple(map(cell, x)) + (glyph, glyph))
    reading = Folio(tuple(map(cell, x)) + (cell("七"), glyph))
    (tmp_path / "from.eqr").write_bytes(PairedStrip(expected, reading).eqr)
    data, masks = pack.alphabet()
    data.update(alphabet=" " + "a" * 94 + "\ufffc" + "七", text=x)
    assert data["start"] == 16384
    (tmp_path / "spec.json").write_text(json.dumps(data))
    (tmp_path / "masks").write_bytes(masks)
    trial = (
        Path("equisymbol/open_reading/packets.js").read_text()
        + """
const fs=require("node:fs");
const assert=require("node:assert/strict");
async function test(){
 const spec=JSON.parse(fs.readFileSync("spec.json","utf8"));
 const reader=glyphPackets(spec,new Uint8Array(fs.readFileSync("masks")));
 const z=new Uint8Array(fs.readFileSync("from.eqr"));
 const pair=await reader.divide(z.buffer);
 assert.equal(pair.original.cells.length,Array.from(spec.text).length+2);
 assert.deepEqual(pair.reading.keys.slice(-2),[96,95]);
 assert.equal(reader.name(pair.reading.cells.at(-1)),null);
 assert.equal(pair.original.cells.map(reader.name).slice(0,-2).join(""),spec.text);
 assert.equal(reader.decode(reader.encode(spec.text),128),spec.text);
 const list=Array.from(spec.text,reader.cell)
 const a=await reader.pack([...list,...pair.original.cells.slice(-2)]);
 const b=await reader.pack([...list,reader.cell("七"),pair.original.cells.at(-1)]);
 assert.equal(a.objects,1);
 assert.equal(a.ids.at(-2),a.ids.at(-1));
 assert.equal(a.pixels,pair.original.pixels);
 const encoded=await reader.pair(a.data,b.data);
 fs.writeFileSync("returned.eqr",encoded);
 z[17]^=1;
 await assert.rejects(reader.divide(z.buffer));
 b.data[75]^=1;
 await assert.rejects(reader.unpack(b.data.buffer));
 assert.throws(()=>reader.decode([spec.start],4));
 assert.throws(()=>reader.decode([0],0));
}
test().catch(e=>{console.error(e);process.exitCode=1})
"""
    )
    (tmp_path / "check.cjs").write_text(trial)
    env = dict(os.environ)
    cmd = ["node", "--experimental-global-webcrypto", "check.cjs"]
    subprocess.run(cmd, cwd=tmp_path, check=True, env=env, timeout=40)
    out = PairedStrip.loads((tmp_path / "returned.eqr").read_bytes())
    assert out.reading.fingerprint == reading.fingerprint
    assert out.original.fingerprint == expected.fingerprint
