"""A single visible image is sufficient to resume. No model or data files needed."""

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import subprocess
import shutil

import numpy as np
from PIL import Image
import pytest

from equisymbol.draft import Draft, History, frame, Folio, Glyph, BARS


def one(w, h, z):
    # Several marks with nonzero RGB under alpha zero.
    pixels = np.random.default_rng(z).integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    pixels[0, :, 3] = 0
    return Glyph(w, h, pixels.tobytes())


def original():
    tiles = tuple(one(i + 1, i + 3, i) for i in range(8))
    stamp = Glyph(16, 16, b"".join(bytes((n, n, n, 255)) for n in range(256)))
    q = Folio((Glyph(1, 1, b"\x73\x62\x97\x00", text="A"), tiles[1]))
    src = Folio((tiles[3],))
    h = History(Folio((stamp, *tiles[:5])), ("lookup", "stamp", 3, "field", 2))
    return Draft(q, src, h)


def modified(value, change):
    with Image.open(BytesIO(value)) as p:
        data = np.array(p)
    change(data)
    return frame.png(Image.fromarray(data))


@pytest.mark.parametrize("cols", [1, 2, 3, 5, 7, 9, 19, 256])
def test_return(cols):
    a = original()
    blob = a.png(columns=cols)
    assert Draft.load(blob) == a
    assert a.question.cells[0].text is None
    assert not any(b in blob for b in (b"iTXt", b"tEXt", b"eXIf"))
    assert Draft.load(a.through(0).png()).history == History()
    with pytest.raises(ValueError):
        Folio.read(blob)


def test_edit_control_and_crop():
    a = original()

    # 16 by 16 is the maximum. Each frame position spans 20 pixels.
    def edit(x):
        x[6, 6] = [9, 4, 8, 0]

    b = Draft.load(modified(a.png(), edit))
    assert a.history == b.history and a.source == b.source
    assert b.question.cells[0].rgba == bytes([9, 4, 8, 0])

    def new_run(x):
        x[5, 5 + 6 * 20 : 5 + 6 * 20 + 18] = BARS[3]

    c = Draft.load(modified(a.png(), new_run))
    assert c.history.events == ("lookup", "stamp", 1, 2, "field", 2)
    assert c.history.visual == a.history.visual

    def swap(x):
        # Swap a question and source tile including rulers and pixels, but leave the bars.
        left = x[4:24, 4:24].copy()
        right = x[4:24, 44:64].copy()
        left[1], right[1] = right[1].copy(), left[1].copy()
        x[4:24, 44:64] = left
        x[4:24, 4:24] = right

    d = Draft.load(modified(a.png(), swap))
    assert d.source.cells[0] == a.question.cells[0]
    assert d.question.cells[0] == a.source.cells[0]


def test_reject():
    a = original()
    b = a.png()
    bad = [b[:-1], b + b"?", a.question.framed(), b[:39] + b"\x00\x00\x00" + b[42:]]
    for y, x, rail in ((5, 5, BARS[6]), (2, 0, 255), (6, 66, 255), (6, 86, [7, 2, 3, 255]), (8, 4, 0)):
        bad.append(modified(b, lambda data: data.__setitem__((y, x), rail)))
    for index, flag in ((0, 4), (1, 1), (4, 4), (5, 0), (5, 1), (5, 2), (9, 4)):
        bad.append(
            modified(
                b, lambda data: data.__setitem__((5, slice(5 + index * 20, 23 + index * 20)), BARS[flag])
            )
        )
    # Moving the second question into evidence is a legitimate new page.
    ok = bad.pop(10)
    assert len(Draft.load(ok).question) == 1
    for k in bad:
        with pytest.raises(ValueError):
            Draft.load(k)


def test_portable_envelope():
    tile = one(1, 1, 3)
    x = Draft(Folio((tile,)))
    assert Draft.load(x.png(columns=256)) == x
    for n in (False, 0, 257, None):
        with pytest.raises(ValueError):
            x.png(columns=n)
    for q in (Folio(()), Folio((one(129, 1, 4),)), Folio((tile,) * 961)):
        with pytest.raises(ValueError):
            Draft(q)
    with pytest.raises(ValueError):
        Draft(Folio((one(100, 100, 2),) * 640)).png()
    with pytest.raises(ValueError):
        Draft((tile,))
    z = Draft(Folio((tile,) * 704), None, History(Folio(()), ("lookup",) * 256))
    assert Draft.load(z.png()) == z
    with pytest.raises(ValueError):
        z.resume(None)
    assert z.through(255).resume(SimpleNamespace(write=lambda *a, **kw: kw["maximum"])) == 1
    with pytest.raises(ValueError):
        z.through(255).resume(None, maximum=2)


def test_response():
    a = original()

    def scene(x):
        return SimpleNamespace(working=SimpleNamespace(visual=x))

    r = SimpleNamespace(visual=a.history.visual, trace=dict(prior=0, boundaries=a.history.boundaries))
    ans = SimpleNamespace(question=scene(a.question), source=scene(a.source), visit=None, reply=r)
    assert Draft.from_response(ans) == a
    assert Draft.from_response(ans, through=3) == a.through(3)
    r.trace["prior"] = 1
    with pytest.raises(ValueError):
        Draft.from_response(ans)
    assert Draft.from_response(ans, previous=a.through(1).history).history.events == (
        "lookup",
        *a.history.events,
    )


NODE = r"""
const fs=require('node:fs');
const assert=require('node:assert/strict');
const document={getElementById(){return {textContent:"{}"}}},window={};
async function run(){
const pen=window.EquiSymbolWriter;
const directory=process.argv[2];
const image=path=>new Blob([fs.readFileSync(directory+'/'+path+'.png')]);
for(const filename of ['ordinary','broken','walk','extra','short']){
  await assert.rejects(()=>pen.openDraft(image(filename)));
}
for(const name of ['one','mixed','full','limit']){
 const m=await pen.openDraft(image(name));
 if(name==='mixed'){
   assert.deepEqual(m.history.map(x=>x.action),['find','draw','ink','break','ink']);
   assert.equal(m.question[0].rgba[0],115);
   assert.equal(m.question[0].rgba[3],0);
   m.history.push({action:'halt',cells:[]});
   await assert.rejects(()=>pen.saveDraft({...m,question:[]}));
   await assert.rejects(()=>pen.saveDraft({...m,history:[...m.history,...m.history]}));
 }
 const result=await pen.saveDraft(m,11);
 fs.writeFileSync(directory+'/'+name+'-browser.png',new Uint8Array(await result.arrayBuffer()));
}
}
run().catch(e=>{console.error(e);process.exitCode=1});
"""


def test_browser_codec(tmp_path):
    browser = Path("radial/offline")
    node = shutil.which("node")
    assert node
    script = tmp_path / "verify.cjs"
    script.write_text(
        "const documentStub = true;\n"
        + NODE.split("async function run")[0]
        + "\n".join((browser / name).read_text() for name in ("core.js", "frame.js", "pen_bridge.js"))
        + "\nasync function run"
        + NODE.split("async function run")[1]
    )
    a = original()
    tiny = one(1, 1, 1)
    sets = dict(
        one=Draft(Folio((tiny,))),
        mixed=a,
        full=Draft(Folio((one(128, 128, 7),))),
        limit=Draft(Folio((tiny,) * 704), None, History(Folio(()), ("field",) * 256)),
    )
    for k, v in sets.items():
        (tmp_path / (k + ".png")).write_bytes(v.png(columns=16))
    b = a.png()
    for name, data in dict(
        ordinary=a.question.framed(),
        broken=modified(b, lambda v: v.__setitem__((5, 5), 4)),
        walk=modified(b, lambda v: v.__setitem__((5, slice(5, 23)), BARS[4])),
        extra=b + b"bad",
        short=b[:-4],
    ).items():
        (tmp_path / (name + ".png")).write_bytes(data)
    subprocess.run([node, str(script), str(tmp_path)], check=True, timeout=20)
    for name, x in sets.items():
        assert Draft.load((tmp_path / (name + "-browser.png")).read_bytes()) == x
