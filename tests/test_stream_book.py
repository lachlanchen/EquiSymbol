"""Cross-runtime tests of the long visual location code and overlap-offset reducer."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from radial.stream_scroll import Address, combine, legal, mask, windows

JS = Path("radial/offline/book_score.js").read_text()


def js(expr, data=b""):
    return json.loads(subprocess.check_output(["node", "-e", JS + "\n" + expr], input=data))


def run(q, n, bands):
    return js(
        """
    let raw=require('fs').readFileSync(0);
    let f=new Float32Array(raw.buffer,raw.byteOffset,raw.length/4),i=0;
    let r=PocketScroll.combine(%d,%d,(a,b)=>{let k=i;i+=96*(b-a);return f.subarray(k,i);});
    if(f.length!==i)throw Error("unused data");
    console.log(JSON.stringify({...r,packet:[...r.packet],positions:[...r.positions]}));
    """
        % (q, n),
        b"".join(b.astype("<f4").tobytes() for b in bands),
    )


@pytest.mark.parametrize("size", [(11, 1), (1, 959), (278, 683), (576, 4139), (177, 2830), (575, 8192)])
def test_native_comparison(size):
    q, n = size
    rng = np.random.default_rng(q + 16541)
    bands = [
        np.where(mask(b - a), rng.standard_normal((b - a, 96)).astype("f"), -np.inf)
        for a, b in windows(q, n)
    ]
    ref, meta = combine(q, n, bands, ("aligned",))
    got = run(q, n, bands)
    chosen = ref["aligned"]
    assert [(v["start"], v["end"]) for v in got["views"]] == list(windows(q, n))
    assert got["score"] == pytest.approx(chosen.score, abs=1e-11)
    assert got["intervals"] == legal(n)
    assert (got["start"], got["length"]) == (chosen.address.left, chosen.address.length)
    assert bytes(got["packet"]) == chosen.address.pack()
    assert abs(sum(got["positions"]) - 1.0) < 1e-11


def test_absolute_location_survives_discontinuous_offsets():
    n, q = 4207, 249
    result = Address(2780, 93)
    table = np.full((n, 96), -7.0, np.float32)
    table[result.left, result.length - 1] = 2
    table[729, 3] = 0
    bands = [
        np.where(mask(b - a), table[a:b] + 900 - 128 * i, -np.inf)
        for i, (a, b) in enumerate(windows(q, n))
    ]
    got = run(q, n, bands)
    assert bytes(got["packet"]) == result.pack()
    assert got["alternative"]["start"] == 729
    z = np.where(mask(n), np.exp(table.astype("d")), 0)
    np.testing.assert_allclose(got["positions"], z.sum(1) / z.sum(), atol=2e-13)
    assert got["probability"] == pytest.approx(np.exp(2) / z.sum(), abs=1e-13)


def test_tied_locations_unaffected_by_later_windows():
    bands = [np.where(mask(b - a), -10.0, -np.inf) for a, b in windows(321, 2192)]
    got = run(321, 2192, bands)
    assert (got["start"], got["length"]) == (0, 1)
    assert got["alternative"]["length"] == 2


@pytest.mark.parametrize("pos,size", [(0, 96), (37184, 44), (8191, 1), (262144 - 96, 96)])
def test_full_code_and_single_damage(pos, size):
    got = js(
        """
    const packet=PocketScroll.encode(%d,%d);
    for(let k=0;k<packet.length*8;k++){
      let v=packet.slice();v[k>>3]^=(1<<(k&7));
      let r=PocketScroll.decode(v);
      if(r.start!==%d||r.length!==%d||r.errors.reduce((s,x)=>s+x,0)!==1)throw Error("corruption");
    }
    console.log(JSON.stringify([...packet]))
    """
        % (pos, size, pos, size)
    )
    assert bytes(got) == Address(pos, size).pack()


def test_unaddressed_cells_do_not_reappear():
    out = js("""
     const r=PocketScroll.cells(PocketScroll.encode(1025,2),Array.from({length:4000},(_,i)=>({index:i,glyph:String.fromCodePoint(0xe000+i)})));
     let failed=0;
     for(const f of [()=>PocketScroll.cells(PocketScroll.encode(1000,12),[]),
       ()=>PocketScroll.encode(262143,2),()=>PocketScroll.decode(new Uint8Array(80)),
       ()=>PocketScroll.decode(new Uint8Array(81)),()=>PocketScroll.views(577,1500),
       ()=>PocketScroll.views(960,1),()=>PocketScroll.views(1,262145)]){
       try {f();}catch(e){failed++}
     }
     console.log(JSON.stringify({r,failed}));
    """)
    assert out["failed"] == 7
    assert [x["index"] for x in out["r"]] == [1025, 1026]
