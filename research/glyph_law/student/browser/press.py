"""Check both optical input images, the byte inverse and every drawing address.

The import of pen_input.js uses Node's JS engine in a single process. No
trained student, private prompt or model prediction is needed for this test.
"""

from pathlib import Path
import json
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from radial import build_web_pen as web
from radial.ilm.tokens import lexicon
from radial.stream_reading_pixels import coarse, glyph_views
from research.stream_legend import sha, write

DIR = web.small_pen.model.PUBLIC / "student" / "browser"

SCRIPT = r"""
const fs=require("node:fs"),crypto=require("node:crypto");
const input=require("./radial/offline/pen_input.js");
const data=Object.fromEntries(JSON.parse(fs.readFileSync(0)).map(([k,v])=>[k,fs.readFileSync(v)]));
const press=input.letters(data);
const visible=crypto.createHash("sha256"),drawn=crypto.createHash("sha256");
function check(condition){if(!condition)throw Error("Browser round trip failed");}
const alphabet=Array.from(data.alphabet.toString("utf8"));
const planes=Buffer.alloc(alphabet.length*(2304+256));
for(const [i,letter] of alphabet.entries()){
  const cell=press.mark(letter),guess=press.name(cell);
  check(guess.value===letter);
  const [other]=press.tokens(guess.ids);
  check(other.rgba.every((v,j)=>cell.rgba[j]===v));
  visible.update(cell.rgba);
  const views=input.views(cell);
  planes.set(views.tight,i*2560);
  planes.set(views.coarse,i*2560+2304);
}
let known=0,ambiguous=0;
for(let i=0;i<37729;i++){
  const g=press.draw(i),guess=press.name(g),ink=input.stamp(g);
  drawn.update(ink);
  const truth=data.reverse.readInt32LE(4*i);
  if(truth>=0){
     check(guess.value===String.fromCodePoint(truth));known++;
     const [typed]=press.tokens(guess.ids);
     check(press.name(typed).value===guess.value);
  }else{
     check(guess.reason==="ambiguous"&&guess.value===null&&guess.ids===null);ambiguous++;
  }
}
process.stdout.write(JSON.stringify({known,ambiguous,visible:visible.digest("hex"),
  drawn:drawn.digest("hex"),node:process.version})+"\n");
process.stdout.write(planes);
"""


def run():
    from hashlib import sha256

    files = web.inventory()
    with TemporaryDirectory() as tmp:
        pairs = []
        for k, v in files.items():
            f = Path(tmp) / k
            f.write_bytes(v)
            pairs.append((k, str(f)))
        payload = subprocess.check_output(
            ["node", "-e", SCRIPT], cwd=web.ROOT, input=json.dumps(pairs).encode(), timeout=180
        )
    first, planes = payload.split(b"\n", 1)
    checked = json.loads(first)
    chars = files["alphabet"].decode()
    assert len(chars) == 28535 and checked["known"] == 37515 and checked["ambiguous"] == 214
    assert checked["drawn"] == web.signature(files["bank"])
    js = np.frombuffer(planes, "u1").reshape(len(chars), 2560)
    refs = np.empty_like(js)
    cells = sha256()
    press = lexicon().alphabet.spelling
    for i, c in enumerate(chars):
        g = press.cell(c)
        cells.update(g.rgba)
        full, tight = glyph_views(g)
        refs[i, :2304] = tight.reshape(-1)
        refs[i, 2304:] = coarse(full[None])[0].reshape(-1)
    assert cells.hexdigest() == checked["visible"]

    def stats(a, b):
        delta = np.abs(a.astype("i2") - b)
        return dict(
            cells=len(a),
            pixels=int(a.size),
            distinct=int(np.sum(np.any(delta != 0, axis=1))),
            changed=int(np.count_nonzero(delta)),
            maximum=int(delta.max()),
        )

    details = dict(tight=stats(js[:, :2304], refs[:, :2304]), coarse=stats(js[:, 2304:], refs[:, 2304:]))
    pins = [
        Path(__file__).resolve().relative_to(web.ROOT),
        "radial/offline/pen_input.js",
        "radial/build_web_pen.py",
        "radial/stream_reading_pixels.py",
        "radial/stream_raster.py",
        "radial/stream_atlas.py",
        "radial/stream_typebank.py",
        str(DIR / "protocol.md"),
    ]
    signature = web.signature(refs.tobytes())
    return dict(
        coverage=details,
        typed=checked,
        recovered=web.signature(planes),
        expected=signature,
        exact=signature == web.signature(planes),
        inputs={k: web.signature(v) for k, v in files.items()},
        opencv=cv2.__version__,
        ipp=bool(cv2.ipp.useIPP()),
        numpy=np.__version__,
        bindings={str(k): sha(k) for k in pins},
    )


if __name__ == "__main__":
    report = run()
    print(report["coverage"], report["typed"], flush=True)
    if report["exact"]:
        f = DIR / "press.json"
        write(f, report)
        print(sha(f))
    else:
        raise ValueError("Different input views, inspect the image transforms")
