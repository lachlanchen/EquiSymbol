from base64 import b64encode
import json
import subprocess

import numpy as np
import torch

from radial import build_form_reader as build, form_selector, form_ink as ink, form_reader as reader


def encode(inks):
    return [b64encode(t).decode() for t in inks]


def test_no_transcript_and_header_orders(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(3039)
    file = tmp_path / "plan.json"
    model = form_selector.Selector()
    spec = build.export(model)
    queries = [ink.cells(ink.text_folio(q)) for q in ("A", "水木甲", "Hey 铁", "w" * 320, "§ eQ! 马")]
    k = ink.cells(ink.text_folio(ink.TITLES))
    file.write_text(json.dumps(dict(spec=spec, queries=list(map(encode, queries)), titles=encode(k))))
    code = """
const engine=require("./radial/offline/forms_engine.js");
const data=JSON.parse(require("fs").readFileSync(process.argv[1]));
(async()=>{
 const model=await engine.restore(data.spec);
 const all=[];
 const headers=data.titles.map(engine.binary);
 const names=[10,11,12,13,14,15];
 for(const q of data.queries){
   const cells=q.map(engine.binary);
   const lookup=engine.photoIndex(cells.map(t=>[0,t]));
   for(const n of [0,7,29,63]){
    const row=names.map((a,i)=>(n&(1<<i))?a:null);
    const out=model.query(cells,headers,lookup,[row],true);
    const rev=model.query(cells,headers.slice().reverse(),lookup,[row.slice().reverse()],true);
    if(out.items.join()!==rev.items.join()||out.plan.join()!==rev.plan.map(t=>5-t).join())throw new Error("rotation");
    all.push({q:Array.from(out.pointer),s:Array.from(out.logits),pos:out.position,plan:out.plan});
   }
 }
 let z=engine.stopped(Array(49).fill(0),true);
 if(z.plan.length!==0)throw new Error("tie");
 console.log(JSON.stringify(all));
})();
"""
    result = json.loads(subprocess.check_output(["node", "-e", code, str(file)]))
    native = reader.Reader(model)
    index = tuple(sorted(range(6), key=k.__getitem__))
    max_diff = 0.0
    for group in queries:
        raw, z = native.encode([group])
        for mask in (0, 7, 29, 63):
            layout = reader.Board(
                k, (tuple(str(j) if mask >> j & 1 else None for j in range(6)),), ink.Directory([])
            )
            order, s = native.compose(layout, [0], z)
            assert index == order
            actual = result.pop(0)
            pos = int(raw[0].argmax())
            top = reader.readout(order, pos, 0, s[0], check=True)
            assert list(top.addresses) == actual["plan"] and pos == actual["pos"]
            max_diff = max(
                max_diff,
                float(np.max(np.abs(raw[0] - actual["q"]))),
                float(np.max(np.abs(s[0].flatten() - actual["s"]))),
            )
    print("max abs", max_diff)
    assert max_diff < 3e-5 and len(result) == 0
