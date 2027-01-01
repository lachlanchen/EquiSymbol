"""Fast fixtures for the portable bilingual printing press without fitting."""

from base64 import b64encode
import json
import subprocess
import numpy as np
import pytest
from equisymbol.portable_writer import build


def node(source, records=None):
    program = (
        (build.HERE / "write.js").read_text()
        + "\nconst x = JSON.parse(require('node:fs').readFileSync(0,'utf8'));\n"
        + source
    )
    cmd = subprocess.run(
        ["node", "-e", program],
        input=json.dumps(records),
        text=True,
        capture_output=True,
    )
    assert cmd.returncode == 0, cmd.stderr[-1200:]
    return json.loads(cmd.stdout)


def test_integer_executables():
    code = build.compile_wasm(probe=True)
    rng = np.random.default_rng(56283)
    rows = []
    for i in range(26):
        w = rng.integers(-127, 128, 128)
        a = rng.standard_normal(2048).astype("f")
        if i == 0:
            a.fill(0)
        if i in (1, 2, 3, 4):
            w.fill(-127 if i % 2 else 127)
            a.fill(8191 if i < 3 else -8191)
        if i == 5:
            a[:7] = [8191, -8191, 0.5, 1.5, 2.5, -2.5, -1.5]
        rows.append([w.tolist(), a.tolist()])
    out = node(
        """
    const api=penProgram(x.code), b=api.memory.buffer;
    const v=new Int8Array(b,api.address(0),128), a=new Float32Array(b,api.address(3),2048);
    const q=new Int16Array(b,api.address(5),2048);
    if(api.commit(0)!==-1 || api.bind(api.size()-4)!==0 || api.read(1)!==0) throw Error("Boundary");
    let res=[];
    for (const [w,r] of x.rows) { v.set(w);a.set(r);
       res.push([api.quantize(),Array.from(q),api.dot()]); }
    console.log(JSON.stringify([api.size(),res]));
    """,
        dict(code=b64encode(code).decode(), rows=rows),
    )
    size, raw = out
    assert size == sum(
        (
            n * k + n * k // 32
            if k
            else 4 * n * (512 if name.endswith(".position") else 1)
        )
        for name, n, k in build.fields()
    )
    for (w, r), (scale, q, dot) in zip(rows, raw, strict=True):
        a = np.asarray(r, dtype="f")
        assert (np.max(np.abs(a)) * np.float32(1 / 8191) or 1) == scale
        exact = np.rint(a / np.float32(scale)).astype(np.int64)
        assert np.max(np.abs(exact)) <= 8191
        np.testing.assert_array_equal(exact, q)
        assert int(exact[:128] @ w) == dot


def test_zero_and_plateau():
    y = np.zeros((3, 384), dtype="<f4")
    y[1, 128:256] = np.linspace(-127, 127, 128)
    q, a = build.blocks(y)
    assert a.shape == (3, 3) and np.all(a == 1)
    assert np.array_equal(q, np.rint(y))
    for invalid in (np.array([1, 2, 3]), y[:, :129], np.full_like(y, np.nan)):
        with pytest.raises(ValueError):
            build.blocks(invalid)


def test_optimal_runs_and_whole_coverage():
    from equisymbol.ink_translation.addresses import Runs
    from equisymbol.ink_translation.runtime import sections

    records = [(chr(i), -1) for i in range(32, 127)] + [
        ("abc", -3),
        (" a", -2),
        (" cc", -1),
        ("ccc", -2),
        (" ab", -3),
    ]
    table = Runs([(list(q.encode()), p, 0) for q, p in records])
    atoms = [
        b"abc",
        b"a! cc\177cccc",
        b"cc" * 170,
        b"aa abc. " * 55 + b"ad",
        b"12345" * 93,
        b"a" * 90 + b"? abc " * 19 + b"abc",
    ]
    out = node(
        """const t=penTrie(x.rows);
      console.log(JSON.stringify(x.atoms.map(v=>t.split(v,true))));
    """,
        dict(rows=records, atoms=list(map(list, atoms))),
    )
    for actual, src in zip(out, atoms, strict=True):
        expected = sections(src, table)
        assert actual == [
            dict(first=z.first, end=z.end, ids=list(z.tokens)) for z in expected
        ]


def test_alphabet_needs_actual_rgba():
    res = node("""
    const names=Array.from({length:8286},(_,i)=>String.fromCodePoint(i+32)).join("");
    const wire={cell(ch) {
      const c=ch.codePointAt(0), data=new Uint8Array(4096);
      data[0]=c>>8;data[4]=c&255;return {w:32,h:32,data};}};
    (async()=>{
      const a=await penPalette(wire,names,"test",async v=>v.length===4096*8286?"test":"fail");
      const changed=a.paint(10);changed.data[3]=28;
      console.log(JSON.stringify([a.address(changed),a.address(a.paint(10)),a.address(a.paint(8287)),a.english([a.paint(2),a.paint(3),changed,a.paint(97),a.paint(2)])]));
    })().catch(e=>{console.error(e);process.exitCode=1;});
    """)
    assert res == [-1, 10, 8287, [33, 127, 127]]


def test_offline_and_malformed_packages(tmp_path):
    from equisymbol.portable_writer import application
    from io import BytesIO
    import re
    from base64 import b64decode

    eye = tmp_path / "example.bin"
    eye.write_bytes(bytes(301) + b"compact reader")
    parts = application.header(
        application.joined(b"let probe=1", dict(size=1), None), b"sample", "<&", False
    )
    data = BytesIO()
    application.merge(data, parts, eye, eye)
    html = data.getvalue().decode()
    assert (
        "@@" not in html
        and "connect-src 'none'" in html
        and "http" not in html.split("<style>")[1].split("</style>")[0]
    )
    records = re.findall(
        r'<script type="application/octet-stream" data-part="(\w+)"[^>]*>([^<]+)</script>',
        html,
    )
    assert [(k, b64decode(d)) for k, d in records] == [
        (v, eye.read_bytes()) for v in ("reader", "writer")
    ]
    for file in ("desk.js", "desk-worker.js"):
        subprocess.run(["node", "--check", str(application.UI / file)], check=True)
    assert (
        node("""
    (async()=>{
      try { await installWriter(Uint8Array.from([1]),{}, {size:1,sha:"bad"}); }
      catch(e){console.log(JSON.stringify(e.message));}
    })();
    """)
        == "Incorrect writer file."
    )


def test_paired_glyph_bound():
    from research.portable_writer.calibrate import stats
    from research.portable_writer.numeric import Parallel

    x = np.zeros((2, 256), dtype="f4")
    x[1, :128] = 1.0
    x[1, 128:] = -0.5
    w = np.vstack([x[1] * -1, x[1], x[0]])
    ref = Parallel({"row.weight": w, "row.bias": np.zeros(3, dtype="f4")})
    test = ref.linear("row", x)
    assert np.array_equal(test[0], [0.0, 0.0, 0.0])
    assert np.allclose(test[1], [-160, 160, 0], atol=0.01)
    probe = stats(x @ w.T, test)
    assert probe["certified"] == 1 and probe["changed"] == 0
    probe = stats(x @ w.T, -test)
    assert probe["certified"] == 0 and probe["changed"] == 1
