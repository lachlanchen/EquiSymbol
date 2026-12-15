"""Feed the browser classifier the exact RGBA rasters of the registered font panel."""

from __future__ import annotations
import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
from research.ilm_matching_fonts import accepted, HOME, ROOT
from research.check_ilm_matching import ROWS, RESULT
from research.fit_ilm_palette import anchors, book, render, measure, MODEL, FIT
from research.emit_book_point import sha, check, digest, read, write

OUT = HOME / "portable" / "letters.json"
PATH = Path("radial/offline")
CHECK = r"""
const fs=require("node:fs");
const net=InkSet.open(fs.readFileSync("models/glyph-stream/address/bridge/latin.eqp"));
const ix=JSON.parse(fs.readFileSync(0,"utf8"));
const pixels=fs.readFileSync(process.argv[2]);
const width=72*72*4,hash=require("node:crypto").createHash("sha256");
const out=[];
for(const s of ix){
 const start=s.start*width;
 const marks=s.columns.map(k=>net.measure({width:72,height:72,rgba:pixels.subarray(start+k*width,start+(k+1)*width)}));
 for(const t of marks)hash.update(t);
 const record={};
 for(const mode of ["align","nearest"]){
   const {total,gap,independent,joint}=net.classify(marks,mode);
   const reversed=net.classify([new Uint8Array(266),...marks.slice().reverse(),marks[0]],mode);
   const demand=(v,t)=>{if(!v)throw Error(t);};
   demand(reversed.total===total&&reversed.gap===gap,"score after duplication");
   demand(reversed.joint[0]===-1&&reversed.independent[0]===-1,"blank");
   demand(reversed.joint.at(-1)===joint[0],"duplicate");
   demand(joint.every((k,j)=>reversed.joint[marks.length-j]===k),"order");
   record[mode]={total,gap,independent,joint};
 }
 out.push(record);
}
let errors=0;
const cells=net.centers();
const extra=new Uint8Array(266);extra[0]=99;
for(const f of [
 ()=>InkSet.open(new Uint8Array(13476)),
 ()=>net.classify(cells.concat([extra])),
 ()=>net.classify([extra.subarray(0,265)]),
 ()=>net.read([{width:2,height:3,rgba:extra}]),
 ()=>InkSet.optimal([[1,2,-Infinity]],3)
]){try{f();}catch(_){errors++;}}
if(errors!==5)throw Error("bad data accepted");
process.stdout.write(JSON.stringify({measured:hash.digest("hex"),out,errors,version:process.version}));
"""


def main(pin, plan):
    start = book.begin()
    check(
        not OUT.exists() and sha(OUT.parent / "plan.md") == plan and sha(RESULT) == pin, "prior record"
    )
    rec = read(RESULT)
    panel = accepted(rec["panel"])
    check(
        panel["fit"] == sha(FIT) and sha(ROWS) == rec["rows"] and read(FIT)["model"] == sha(MODEL),
        "inputs",
    )
    with gzip.open(ROWS, "rt") as f:
        rows = [json.loads(r) for r in f]
    ref = anchors(read(FIT)["bindings"]["source"])
    sources = {name: sha(PATH / name) for name in ("address.js", "palette.js")}
    index = []
    measured = bytearray()
    with TemporaryDirectory() as tmp:
        js = Path(tmp) / "test.js"
        raw = Path(tmp) / "cells"
        js.write_text("\n".join((PATH / v).read_text() for v in sources) + "\n" + CHECK)
        offsets = {}
        with raw.open("wb") as stream:
            for page in rows:
                key = page["file"], page["size"]
                letters = [render(ch, ROOT / key[0], key[1]) for ch, _ in ref]
                if key not in offsets:
                    offsets[key] = 26 * len(offsets)
                    for g in letters:
                        stream.write(g.rgba)
                x = np.stack([measure(letters[i]) for i in page["columns"]])
                check(digest(x.tobytes()) == page["ink"], "original ink")
                measured.extend(x[:, :266].tobytes())
                index.append(dict(start=offsets[key], columns=page["columns"]))
        check(
            raw.stat().st_size == len(offsets) * 26 * 72 * 72 * 4
            and len(offsets) == 309
            and len(rows) == 1236,
            "whole cell roster",
        )
        body = sha(raw)
        p = subprocess.run(
            ["node", str(js), str(raw)],
            input=json.dumps(index).encode(),
            stdout=subprocess.PIPE,
            check=True,
            timeout=240,
        )
    z = json.loads(p.stdout)
    check(z["measured"] == digest(measured), "different sensor samples")
    tested = 0
    for result, record in zip(z["out"], rows, strict=True):
        for mode in ("nearest", "align"):
            a = result[mode]
            b = record[mode]
            check(
                a["total"] == b["score"]["total"] and a["gap"] == b["score"]["gap"], "objective and gap"
            )
            check(a["independent"] == b["local"] and a["joint"] == b["collective"], "winning cells")
            tested += 2 * record["n"]
    write(
        OUT,
        dict(
            native=pin,
            plan=plan,
            code=sha(Path(__file__)),
            runtime=sources,
            engine=z["version"],
            errors=z["errors"],
            rgba=body,
            measurements=z["measured"],
            result=digest(p.stdout),
            pictures=26 * len(offsets),
            sets=len(rows),
            decisions=tested,
            cost=book.cost(start),
        ),
    )
    print(sha(OUT), tested, read(OUT)["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
