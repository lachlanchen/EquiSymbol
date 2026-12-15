"""Export the actual offline reader's image tapes for two fixed example keys."""

import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright
from radial.build_type import RECORD, SITE
from radial.stream_folio import Folio

DEST = RECORD / "examples"
PUBLIC = "21b62fefb6550d0f9aa92a1ff20e1f6694abd7cc776dab23c5a274b20f1a650c"

JS = """async ([key,style])=>{
 const eye=await TypeSpace.open(), orig=eye.text(key,style);
 const local=eye.read(orig), group=eye.read(orig,eye.collection(style));
 const frames={}, labels={};
 const save=async (tag,cells,s)=>{
 const blob=await eye.frame(cells);
 let text='';
 for (const c of new Uint8Array(await blob.arrayBuffer()))text+=String.fromCharCode(c)
 frames[tag]=btoa(text); labels[tag]=s;
 };
 await save("input",orig,key);
 await save("isolated",local.local.cells,local.local.text);
 await save("word",local.joint.cells,local.joint.text);
 await save("set",group.joint.cells,group.joint.text);
 return {frames,labels};
}"""


def sha(x):
    return sha256(x).hexdigest()


def strip(frame):
    cells = Folio.read(frame).cells
    w, h = cells[0].width, cells[0].height
    a = Image.new("RGBA", (len(cells) * w, h))
    for j, c in enumerate(cells):
        assert c.width == w and c.height == h
        a.paste(Image.frombytes("RGBA", (w, h), c.rgba), (j * w, 0))
    raw = BytesIO()
    a.save(raw, format="PNG")
    data = raw.getvalue()
    actual = Image.open(BytesIO(data))
    for j, c in enumerate(cells):
        assert actual.crop((j * w, 0, (j + 1) * w, h)).tobytes() == c.rgba
    return data, [w, h, len(cells)]


def main():
    paper = (RECORD / "interface.json").read_bytes()
    registry = json.loads(paper)
    assert sha(paper) == PUBLIC and sha(SITE.read_bytes()) == registry["page"]
    outputs = {}
    info = dict(
        interface=PUBLIC, source=sha(Path(__file__).read_bytes()), page=registry["page"], examples={}
    )
    with sync_playwright() as w:
        browser = w.chromium.launch(headless=True, args=["--disable-gpu", "--disable-dev-shm-usage"])
        p = browser.new_page(offline=True)
        p.goto(SITE.as_uri())
        p.wait_for_selector("html[data-loaded='1']")
        for r in registry["cases"][:2]:
            k = r["key"]
            rec = p.evaluate(JS, [k, r["face"]])
            assert rec["labels"] == dict(
                input=k,
                isolated=r["calibrated"]["localText"],
                word=r["plain"]["jointText"],
                set=r["calibrated"]["jointText"],
            )
            detail = info["examples"][k] = dict(face=r["face"], readings=rec["labels"], files={})
            for name, data in rec["frames"].items():
                frame = base64.b64decode(data)
                flat, shape = strip(frame)
                asset = f"type-{k}-{name}.png"
                if name in ("input", "set"):
                    assert sha(frame) == r["exports"][{"input": "raw", "set": "aligned"}[name]]
                detail["files"][asset] = dict(encoding=sha(frame), layout=shape, ribbon=sha(flat))
                outputs[asset] = flat
        browser.close()
    result = (json.dumps(info, indent=2) + "\n").encode()
    outputs["pixels.json"] = result
    if DEST.exists():
        for name, d in outputs.items():
            assert (DEST / name).read_bytes() == d
    else:
        DEST.mkdir()
        for name, d in outputs.items():
            (DEST / name).write_bytes(d)
    print(sha(result), len(outputs) - 1)


if __name__ == "__main__":
    main()
