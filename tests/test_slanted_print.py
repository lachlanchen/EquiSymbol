"""Geometry, source retention and cross-column validation without trial text."""

import subprocess
from pathlib import Path

from equisymbol.slanted_print import bundle
from research.slanted_print import driver, reserve
from PIL import Image


def node(src):
    core = bundle.PART.read_bytes()
    subprocess.run(
        ["node", "-"],
        input=core + b"\nconst assert=require('node:assert/strict');\n" + src.encode(),
        check=True,
    )


def test_pixels_and_every_box():
    node("""
    for (const d of [0,-3,3,1,-1]) {
       const w=29, h=7;
       const p={w,h,L:Uint8Array.from({length:w*h},(_,i)=>i+1)};
       const q=liftPaper(p,d);
       assert.equal(q.h,h+Math.abs(d));
       const used=new Set();
       for(let y=0;y<h;y++)for(let x=0;x<w;x++){
          const k=(y+shiftAt(d,w,x))*w+x;
          assert.equal(q.L[k],p.L[y*w+x]);used.add(k);
       }
       assert.equal(used.size,p.L.length);
       for(let a=0;a<w;a++)for(let b=a+1;b<=w;b++){
          for(let c=0;c<q.h;c++)for(let e=c+1;e<=q.h;e++){
             const rows=[];
             for(let y=0;y<h;y++)for(let x=a;x<b;x++){
               let r=y+shiftAt(d,w,x);
               if(c<=r && r<e)rows.push(y);
             }
             const t=[a,c,b,e,95,0];
             if(!rows.length){
               assert.throws(()=>restoreBox(t,d,w,h));
               assert.equal(restoreBox([a,c,b,e,0,1],d,w,h)[6],1);
             } else {
               const crop=restoreBox(t,d,w,h);
               assert.deepEqual(crop,[a,Math.min(...rows),b,Math.max(...rows)+1,95,0]);
             }
          }
       }
    }
    """)


def test_validation_is_independent():
    node("""
    const w=650,h=301;
    function stripes(d,validation) {
       const p={w,h,L:new Uint8Array(w*h),cut:128};
       for(let x=0;x<w;x++){
           const z=shiftAt(x%2?validation:d,w,x);
           for(let i=100;i<=290;i+=39)
              for(let j=0;j<=3;j++)p.L[(i-z+j)*w+x]=240;
       }
       return alignRows(p);
    }
    for(const d of [-61,0,47,80]){
       assert.equal(stripes(d,d).d,d);
       assert.equal(stripes(d,0).d,0);
    }
    const flat=alignRows({w,h,L:new Uint8Array(w*h),cut:128});
    assert.equal(flat.d,0);
    """)


def test_control_cannot_enter_the_public_worker():
    auto = bundle.js()
    base = driver.build("plain")[0]
    assert driver.build("auto")[0] == auto
    assert auto.count(b"alignRows(raw)") == 1 and b"image.oracle" not in auto
    assert b"image.oracle" in driver.build("known")[0]
    assert b"alignRows" not in base
    assert Path(bundle.PART).read_bytes() in auto


def test_selection_replicated():
    rows = [
        dict(lang=k, pid=f"{k}-{i}", group=i // 2, questions=[{}, {}])
        for k in ("en", "zh")
        for i in range(105)
    ]
    final = list(reserve.selected(rows))
    assert len(final) == 96 and final == list(reserve.selected(rows[::-1]))
    assert len({(row["group"], row["lang"]) for row, _ in final}) == 96
    assert all(len(set(angles)) == 3 for _, angles in final)


def test_real_colour_channels():
    im = Image.new("RGB", (63, 14), (7, 20, 212))
    assert driver.payload(im)["n"] == 3 and "oracle" not in driver.payload(im)
