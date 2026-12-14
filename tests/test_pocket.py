"""Exercise the actual Wasm bytecode with synthetic inputs, without a browser."""

from pathlib import Path
import json
import shutil
import subprocess
import pytest
import numpy as np

from radial import build_pocket as pocket
from radial import stream_glance_cpu as native
from radial.stream_edges import Edges
from radial.stream_folio import Glyph

pytestmark = pytest.mark.skipif(
    not (
        shutil.which("node")
        and shutil.which("clang++")
        and (shutil.which("wasm-ld") or shutil.which("rustc"))
    ),
    reason="Optional browser build tools",
)


def execute(tmp, program, payload, sources=("core.js",)):
    f = tmp / "test.mjs"
    f.write_text(
        'import fs from "node:fs"; import {webcrypto as crypto} from "node:crypto";\n'
        + "\n".join((pocket.HOME / a).read_text() for a in sources)
        + '\nconst params=JSON.parse(fs.readFileSync(0,"utf-8"));\n'
        + program
    )
    raw = subprocess.run(
        ["node", str(f)],
        cwd=tmp,
        input=json.dumps(payload),
        text=True,
        check=True,
        stdout=subprocess.PIPE,
    )
    return json.loads(raw.stdout)


@pytest.fixture(scope="module")
def model():
    import torch
    from radial.stream_glance_reader import Selector

    torch.manual_seed(791)
    net = Selector("shift").eval().requires_grad_(False)
    return pocket.compile_engine(), {k: v.numpy() for k, v in net.state_dict().items()}


def approx(state, fmt):
    if fmt == "f32":
        return native.packed(state)
    if fmt == "f16":
        return native.packed(state).astype("f2").astype("f")
    out = {}
    for key, value in state.items():
        if value.ndim == 2 and key.endswith(".weight") and key != "field.special.weight":
            amp = np.abs(value).max(1, keepdims=True) / np.float32(127)
            amp[amp == 0] = 1
            value = np.rint(value / amp).astype(np.int8) * amp
        out[key] = value
    return native.packed(out)


@pytest.mark.parametrize("fmt", pocket.FORMATS)
def test_browser(model, tmp_path, fmt):
    kernel, state = model
    if not Path("/proc/cpuinfo").exists() or "avx2" not in Path("/proc/cpuinfo").read_text():
        pytest.skip("Comparison requires AVX2")
    reader = native.Reader(state)
    expected = approx(state, fmt)
    reader.weights = expected
    rng = np.random.default_rng(456)
    obs = []
    rows = []
    for n, q, k in [
        (2, 1, 1),
        (3, 2, 2),
        (87, 32, 7),
        (91, 19, 19),
        (243, 99, 2),
        (958, 1, 8),
        (959, 958, 43),
        (960, 50, 960),
    ]:
        index = rng.integers(0, k, n, dtype="i")
        index[:k] = np.arange(k)
        if k < n // 2 and q > 20 and n > 2 * q:
            index[q : 2 * q] = index[:q]
        fields = rng.integers(0, 256, (k, 256), "u1")
        obs.append(native.Observation(native.LEVELS[fields], index, q, native.layout(index, q)))
        rows.append(dict(index=index.tolist(), q=q, fields=fields.ravel().tolist()))

    result = execute(
        tmp_path,
        """
    const m=await PocketEngine.restore(params.pack),rows=[];
    for(const row of params.rows){
       const a=m.score({ink:Uint8Array.from(row.fields),ids:Int32Array.from(row.index),q:row.q},true);
       fs.writeFileSync('scores'+rows.length,a.scores);
       fs.writeFileSync('layout'+rows.length,a.geometry);
       rows.push([a.win.start,a.win.length,Buffer.from(a.win.word).toString('hex')]);
    }
    let errors=0;
    try{m.score({ink:new Uint8Array(256),ids:new Int32Array([0,2]),q:1});}catch{errors++;}
    try{m.score({ink:new Uint8Array(256),ids:new Int32Array(961),q:2});}catch{errors++;}
    try{await PocketEngine.restore({...params.pack,data_sha256:'bad'});}catch{errors++;}
    console.log(JSON.stringify({rows,errors,weights:m.parameters,size:m.memory}));""",
        dict(pack=pocket.assets(kernel, state, fmt), rows=rows),
    )
    assert result["weights"] == pocket.digest(expected.tobytes())
    assert result["size"] == 8 * 1024 * 1024 and result["errors"] == 3
    for i, (row, (start, length, address)) in enumerate(zip(obs, result["rows"], strict=True)):
        ref = reader.logits(row)
        np.testing.assert_array_equal(np.fromfile(tmp_path / f"layout{i}", "f"), row.margins.ravel())
        scores = np.fromfile(tmp_path / f"scores{i}", "f").reshape(ref.shape)
        np.testing.assert_allclose(scores, ref, rtol=0, atol=5e-5)
        assert address == Edges(start, length).pack().hex()
        assert int(scores.argmax()) == start * 96 + length - 1


def test_physical(model, tmp_path):
    kernel, state = model
    rng = np.random.default_rng(771)
    cells = []
    for w, h in (
        (33, 33),
        (1, 1),
        (29, 63),
        (40, 40),
        (128, 128),
        (7, 23),
        (23, 7),
        (100, 11),
        (61, 99),
    ):
        pixels = rng.integers(0, 256, (h, w, 4), "u1")
        cells.append(Glyph(w, h, pixels.tobytes()))
    out = execute(
        tmp_path,
        """
       const m=await PocketEngine.restore(params.pack);
       const group=params.letters.map(x=>({...x,rgba:new Uint8Array(x.rgba)}));
       const c=m.observe([group[0],{...group[0],label:"other"}],group);
       let e=0;
       try{ m.plane({width:129,height:1,rgba:new Uint8Array(129*4)}); }catch{e++;}
       try{ m.observe([],group); }catch{e++;}
       console.log(JSON.stringify([Array.from(c.ids),Array.from(c.ink),e]));
    """,
        dict(
            pack=pocket.assets(kernel, state, "f32"),
            letters=[dict(width=x.width, height=x.height, rgba=list(x.rgba)) for x in cells],
        ),
    )
    assert out[0] == [0, 0, *range(len(cells))] and out[2] == 2
    np.testing.assert_allclose(native.planes(native.native(), cells).ravel(), out[1], rtol=0, atol=1)


def test_address(tmp_path):
    rows = execute(
        tmp_path,
        """
       const out=[];
       for(const [left,n] of params) {
         const packet=PocketEngine.packet(left,n);
         for(let i=0;i<90;i++)packet[i]^=0x1d;
         for(let i=256;i<268;i++)packet[i]^=0x1d;
         const got=PocketEngine.receive(packet);
         out.push([got.start,got.length,got.errors,Buffer.from(packet).toString("hex")]);
       }
       let rejected=false;
       try{PocketEngine.receive(new Uint8Array(288));}catch{rejected=true;}
       if(!rejected)throw new Error("bad packet");
       console.log(JSON.stringify(out));
    """,
        [(0, 1), (512, 92), (864, 96), (941, 7)],
    )
    for start, length, errors, packet in rows:
        value, changed = Edges.receive(bytes.fromhex(packet))
        assert value == Edges(start, length) and list(changed) == errors == [360, 48]


def test_frames(tmp_path):
    from radial.stream_folio import Folio

    rng = np.random.default_rng(813)
    group = []
    for i in range(21):
        w, h = i + 1, 2 * i + 1
        data = rng.integers(0, 256, (h, w, 4), "u1")
        data[0, 0] = [120, 34, 77, 0]
        group.append(Glyph(w, h, data.tobytes()))
    page = Folio(tuple(group))
    (tmp_path / "native.png").write_bytes(page.framed(7))
    result = execute(
        tmp_path,
        """
    const raw=new Blob([fs.readFileSync("native.png")]);
    const src=await PocketFrame.pixels(raw);
    const glyphs=PocketFrame.read(src);
    const sheet=PocketFrame.sheet(glyphs,16);
    const out=await PocketFrame.png(sheet);
    fs.writeFileSync("answer.png",Buffer.from(await out.arrayBuffer()));
    let refused=0;
    const first=PocketFrame.read(await PocketFrame.pixels(out))[0];
    sheet.rgba[sheet.rgba.length-2]=0;
    try{PocketFrame.read(sheet);}catch{refused++;}
    const bad=new Uint8Array(await out.arrayBuffer());bad[48]^=1;
    try{await PocketFrame.pixels(new Blob([bad]));}catch{refused++;}
    console.log(JSON.stringify([glyphs.length,Array.from(first.rgba),refused]));
    """,
        None,
        ("core.js", "frame.js"),
    )
    answer = Folio.read((tmp_path / "answer.png").read_bytes())
    assert answer == page
    assert result == [len(group), [120, 34, 77, 0], 2]


def test_token_boundaries(tmp_path):
    from radial.stream_codec import StreamCodec
    from base64 import b64encode

    texts = [
        "山川 river 🌊",
        "我爱大江 and 火!",
        "north-south 𠮷",
        "e\u0301a",
        "Joe's red pen, can’t they?",
        "汉字\u3000字形 123\n",
    ]
    native = StreamCodec.load(pocket.VOCAB)
    sent = [native.encode(text) for text in texts]
    extra = [b64encode(bytes([b])).decode("ascii") for b in texts[0].encode()]
    result = execute(
        tmp_path,
        """
       const d=PocketInput.tokens(Buffer.from(params.dict,"base64"));
       const check=params.input.map(v=>d.read(v).text);
       const recovered=params.texts.map(t=>d.encode(t));
       let bad=0;
       for(const e of [[16368],[-1],[2.1],[],[null],[true],[9000000]]){
          try{d.read(e);}catch{bad++;}
       }
       try{d.read([0x81],"utf8");}catch{bad++;}
       const first=d.read(params.extra,"bytes");
       const edited=PocketInput.project([{label:"a"},{rgba:new Uint8Array(4)}],d);
       console.log(JSON.stringify([check,recovered,bad,first.text,edited]));
    """,
        dict(texts=texts, input=sent, dict=b64encode(pocket.vocabulary()).decode("ascii"), extra=extra),
        ("core.js", "frame.js", "glyphs.js"),
    )
    assert result == [texts, sent, 8, texts[0], None]


def test_polarity_directions(tmp_path):
    result = execute(
        tmp_path,
        """
    const rows=[];
    for(const inv of [false,true])for(const tall of [true,false]){
      const w=tall?27:75,h=tall?75:27;
      const page=PocketFrame.rgba(w,h);
      for(let j=0;j<h;j++)for(let i=0;i<w;i++){
        const x=tall?j:i,y=tall?i:j;
        const ink=y>=4&&y<23&&x>=4&&x<71&&(x-4)%24<19;
        for(let c=0;c<3;c++)page.rgba[4*(j*w+i)+c]=ink!==inv?0:255;
      }
      const answer=PocketCamera.segment(page);
      const all=PocketCamera.segment(page,"mark");
      const copy=PocketCamera.segment(PocketFrame.sheet(answer.cells));
      rows.push([answer.route,answer.cells.length,answer.lines,all.cells.length,copy.route,copy.cells.length]);
    }
    console.log(JSON.stringify(rows));
    """,
        None,
        ("core.js", "frame.js", "camera.js"),
    )
    assert result == [["columns", 3, 1, 1, "frame", 3], ["lines", 3, 1, 1, "frame", 3]] * 2
