"""Independent per-position check against the ordinary paired model and C++ reader."""

from unittest.mock import patch
import base64
import json
import subprocess
import tempfile
from pathlib import Path
import torch
import numpy as np
from radial import build_next_reader as build
from radial.ilm.forecast import PredictiveReader
from radial.stream_folio import Glyph

DRIVER = """
import fs from 'node:fs';
const payload=JSON.parse(fs.readFileSync(0,'utf8'));
const engine=await PocketEngine.restore(payload.data);
const decode=cs=>cs.map(([width,height,b64])=>({width,height,rgba:new Uint8Array(Buffer.from(b64,'base64'))}));
function record(u){
 const q=decode(u.q),p=decode(u.p);
 const rows=engine.inspect(q,p,u.positions,true);
 // Remove the hidden cells altogether, preserving geometry.
 const partial=engine.inspect(q,p.map((v,i)=>u.positions.includes(i)?null:v),u.positions);
 const serial=(v)=>JSON.stringify(v,(_,a)=>a instanceof Float32Array?Array.from(a):a);
 for(let j=0;j<rows.length;j++)for(const k of Object.keys(partial[j])){
    if(serial(partial[j][k])!==serial(rows[j][k])) throw Error('hidden leak')
 }
 const full=engine.select(q,p);
 const all=engine.observe(q,p);const output={rows,full,raw:Array.from(all.ids,k=>Buffer.from(all.ink.slice(k*256,k*256+256)).toString('base64'))};
 return JSON.parse(serial(output));
}
console.log(JSON.stringify(payload.cases.map(record)));
"""
SAMPLES = [
    ("When does the ferry leave?", "The ferry leaves at noon.", [23, 20, 21, 22]),
    ("小李从哪里出发？", "春天，小李从武汉乘船到上海。", [0, 11, 3, 1, 5]),
    (
        "誰把第一張照片放進了相冊？",
        "林老師在湖邊拍了三張照片。回到學校以後，小周把第一張照片放進了相冊，小李把另外兩張貼在牆上。",
        list(range(15, 23)),
    ),
    ("x", "x", [0]),
    ("a", "a" * 959, [958, 2, 0, 1, 805, 806]),
    ("a" * 953, "x" * 7, list(range(7))),
    ("?", ("left", Glyph(3, 3, bytes([217, 91, 48, 255]) * 9), "right"), [2, 4, 5]),
]


def transfer(v):
    return [(g.width, g.height, base64.b64encode(g.rgba).decode()) for g in v.visual.cells]


def compare(kernel, name, folder):
    model = PredictiveReader.bundled(name)
    js = Path(folder) / "engine.mjs"
    js.write_text(build.engine() + "\n" + DRIVER)
    cases = []
    inputs = []
    for q, p, positions in SAMPLES:
        q = model.stream(q)
        p = model.stream(*(p if isinstance(p, tuple) else (p,)))
        cases.append(dict(q=transfer(q), p=transfer(p), positions=positions))
        inputs.append((q, p, positions))
    obj = dict(data=build.pack(kernel, name), cases=cases)
    out = json.loads(
        subprocess.run(
            ["node", str(js)], input=json.dumps(obj), text=True, stdout=subprocess.PIPE, check=True
        ).stdout
    )
    records = []
    for (q, p, sites), y in zip(inputs, out, strict=True):
        state = model.inspect(q, p, sites, reveal=True)
        raw = model.context._sensor.planes(q.visual.cells + p.visual.cells)
        theirs = np.frombuffer(b"".join(map(base64.b64decode, y["raw"])), dtype="u1").reshape(raw.shape)
        view_diff = int(np.abs(raw.astype(int) - theirs).max())
        # Only replace the thumbnail measurement. The packing, geometry,
        # masking, attention, position indexing and all heads stay in Python.
        atlas = {
            (g.width, g.height, g.rgba): v
            for g, v in zip(q.visual.cells + p.visual.cells, theirs, strict=True)
        }
        atlas[1, 1, b"\xff" * 4] = np.zeros(256, "u1")
        with patch.object(
            model.context._sensor,
            "planes",
            side_effect=lambda cells, memory: np.stack(
                [atlas[g.width, g.height, g.rgba] for g in cells]
            ),
        ):
            aligned = model.inspect(q, p, sites, reveal=True)
        obs = y["rows"]
        assert [r["i"] for r in obs] == sites

        def measure(state):
            native = dict(
                predicted=state.prediction.values,
                erased=state.erased.values,
                difference=state.difference,
                revealed=state.reference.values,
                cosine=state.comparison(),
            )
            diff = {}
            for k, v in native.items():
                calc = np.asarray([r[k] for r in obs])
                assert np.isfinite(calc).all() and calc.shape == v.numpy().shape
                diff[k] = float(np.abs(v.numpy() - calc).max())
            return diff

        same = measure(aligned)
        diff = measure(state)
        ans = model.read(q, p)
        span = [y["full"]["start"], y["full"]["length"]]
        assert span == [ans.origin[0]["position"], len(ans.origin)], (ans.origin, span)
        records.append(
            dict(
                q=len(q),
                p=len(p),
                sites=sites,
                exact_without_covered=True,
                address=span,
                absolute_max=diff,
                common_input=same,
                pixels_changed=int((raw != theirs).sum()),
                max_gray=view_diff,
            )
        )
    return records


def main(pin):
    if not __debug__ or build.digest((build.HERE / "edition.json").read_bytes()) != pin:
        raise ValueError("Expected a sealed edition and active assertions")
    torch.set_num_threads(1)
    binary = build.kernel()
    data = json.loads((build.HERE / "edition.json").read_bytes())
    html, receipt = build.build()
    assert data == json.loads(json.dumps(receipt))
    assert html == (build.ROOT / "docs/ilm.html").read_bytes()
    assert all(build.digest(binary) == x["kernel_sha256"] for x in data["variants"].values())
    records = {}
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ["effect", "detached"]:
            results = compare(binary, mode, tmp)
            assert max(max(row["common_input"].values()) for row in results) < 1e-5
            assert max(row["max_gray"] for row in results) <= 1
            records[mode] = results
    report = dict(
        edition=pin,
        source=build.digest(Path(__file__).read_bytes()),
        torch=torch.__version__,
        node=subprocess.check_output(["node", "-v"], text=True).strip(),
        requests=sum(map(len, records.values())),
        covered=sum(len(r["sites"]) for rows in records.values() for r in rows),
        common=max(max(r["common_input"].values()) for rows in records.values() for r in rows),
        maximum=max(max(r["absolute_max"].values()) for rows in records.values() for r in rows),
        results=records,
    )
    file = build.HERE / "numerical.json"
    with file.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(
        build.digest(file.read_bytes()),
        report["requests"],
        report["covered"],
        report["common"],
        report["maximum"],
    )


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
