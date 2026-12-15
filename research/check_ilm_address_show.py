"""Exercise the public visual locator with an independent, offline browser."""

from __future__ import annotations
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from PIL import Image
from playwright.sync_api import sync_playwright
from radial.ilm import spacing
from radial import build_address as web
from radial.stream_folio import Folio
from radial.stream_ink_sheet import unpack
from radial.stream_scroll import Address
from research import emit_book_point as book
from research.emit_book_point import check, sha, write
from research.grade_book_point import matches

HOME = book.HOME / "portable"
OUT = HOME / "example.json"
SITE = web.ROOT / "docs/address.html"

UI = """async () => {
 const r=window.ilmResult();
 const digest=async cells=>{const t=PocketEngine.unique(cells);return PocketSheet.fingerprint(t.bank,t.ids)};
 async function read(a){
   return {position:a.position,box:a.bounds,p:a.p,packet:a.packet?[...a.packet]:null,
     visual:a.cells.length?await digest(a.cells):null,absent:a.absent};
 }
 return {field:r.size, request:await digest(r.key), heading:await read(r.answer.first),
  date:await read(r.answer.second),reported:document.querySelector('#status').textContent};
}"""

REPLICA = """async (s) => {
  const lib=await AddressBook.open(),page=await lib.file(lib.page());
  const field=lib.install(page.cells);
  const original=lib.keys(s),a=field.ask(original);
  const visual=async v => v.cells.length?await lib.fingerprint(v.cells):null;
  const frame=await lib.frame(original),generated=await lib.file(frame,"key");
  const sheet=await lib.sheet(original);
  const html=await lib.file(new File([sheet],"key.html",{type:"text/html"}),"key");
  const asList=[...new TextEncoder().encode(s)];
  const tokens=[original, lib.tokens(lib.encode(s)), lib.tokens(asList,"utf8"),lib.tokens(asList.map(c=>btoa(String.fromCharCode(c))),"bytes"),generated.cells,html.cells];
  const keys=await Promise.all(tokens.map(q=>lib.fingerprint(q)));
  const all=tokens.map(x=>field.ask(x));
  const same=all.every(v=>["first","second"].every(k=>v[k].code===a[k].code&&v[k].p===a[k].p&&v[k].absent===a[k].absent));
  const glyph={width:6,height:7,rgba:Uint8Array.from({length:168},(_,i)=>((i*171+3)%256))};
  const rich=[glyph,...original,glyph];
  const b=await lib.frame(rich),c=await lib.file(b,"key");
  return {keys,methods:all.length,identical:same, rgb:await lib.fingerprint(c.cells)===await lib.fingerprint(rich),
    heading:await visual(a.first),date:await visual(a.second), response:[a.first.position,a.second.position],
    size:field.count,bytes:lib.weightBytes,wasm:lib.wasmBytes};
}"""


def digest(data):
    return sha256(data).hexdigest()


def ask(page, title):
    page.locator("#key").fill(title)
    page.locator("#submit").click()
    check(not page.locator("#status.error").count(), "browser declined input")
    return page.evaluate(UI)


def oracle(reply, src, boxes):
    chosen = reply["position"]
    if chosen is None:
        check(
            reply["packet"] is None and reply["visual"] is None and reply["box"] is None, "bad absence"
        )
        return
    wire = bytes(reply["packet"])
    edge, errors = Address.receive(wire)
    i, n = chosen
    check((edge.left, edge.length) == (i, n) and not any(errors) and wire == edge.pack(), "packet")
    cells = Folio(tuple(src[i : i + n]))
    check(
        cells.fingerprint == reply["visual"] and list(book.bounds(boxes[i : i + n])) == reply["box"],
        "reply provenance",
    )
    reply["packet"] = wire.hex()


def details(reply, box):
    if reply["position"] is None:
        return {"iou": 0.0, "match": False}
    x, y, r, d = reply["box"]
    a, b, c, e = box
    inter = max(0, min(c, r) - max(x, a)) * max(0, min(e, d) - max(y, b))
    return dict(
        iou=inter / ((r - x) * (d - y) + (c - a) * (e - b) - inter),
        match=bool(matches(reply["box"], box)),
    )


def setup(p, path, errors, lang="en"):
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.on("request", lambda r: errors.append(r.url) if r.url.startswith(("http:", "https:")) else None)
    p.goto(path.resolve().as_uri() + "?lang=" + lang)
    p.wait_for_function("() => window.ilmResult && window.ilmResult()")
    check(
        not p.evaluate("navigator.onLine")
        and p.evaluate("document.documentElement.scrollWidth <= innerWidth"),
        "offline viewport",
    )


def run(browser, path, layout, items, name, temp):
    p = browser.new_page(offline=True, viewport={"width": 1360, "height": 1110}, accept_downloads=True)
    errors = []
    setup(p, path, errors)
    initial = p.evaluate(UI)
    p.screenshot(path=temp / (name + ".png"), full_page=True)
    src = layout.stream().cells
    boxes = [q for b in layout.bands for q in b[0]]
    check(initial["field"] == len(src), "cuts")
    outputs = []
    for r in items + [dict(subject="entropy", boxes=None, year=None)]:
        q = r["subject"]
        a = ask(p, q)
        for key in ("heading", "date"):
            oracle(a[key], src, boxes)
        info = dict(**r, **a)
        if r["boxes"] is not None:
            info["metrics"] = [
                details(a[tag], b) for tag, b in zip(("heading", "date"), r["boxes"], strict=True)
            ]
            info["hit"] = all(v["match"] for v in info["metrics"])
        else:
            info["hit"] = a["heading"]["position"] is None and a["date"]["position"] is None
        outputs.append(info)
    check(len(items) == 12 and len(outputs) == 13, "census")
    api = p.evaluate(REPLICA, "prediction")
    pred = next(r for r in outputs if r["subject"] == "prediction")
    check(
        api["identical"]
        and api["rgb"]
        and set(api["keys"]) == {pred["request"]}
        and api["size"] == initial["field"],
        "glyph routes",
    )
    check(
        all(api[k] == pred[k]["visual"] == initial[k]["visual"] for k in ("heading", "date")),
        "same pixels",
    )
    key = ask(p, "prediction")
    p.locator(".result details summary").click()
    proof = {}
    for ext in ("png", "html"):
        with p.expect_download() as event:
            p.locator(".downloads").first.get_by_text(ext.upper(), exact=True).click()
        file = event.value.path()
        raw = Path(file).read_bytes()
        folio = Folio.read(raw) if ext == "png" else unpack(raw)
        check(folio.fingerprint == key["request"], "cross-runtime key")
        proof[ext] = digest(raw)
        if ext == "png":
            input_frame = raw
    p.locator("#query-image").set_input_files(
        dict(name="query.png", mimeType="image/png", buffer=input_frame)
    )
    p.wait_for_function("() => document.getElementById('key').value==='' && window.ilmResult()!==null")
    restored = p.evaluate(UI)
    for k in ("request", "heading", "date"):
        check(restored[k] == key[k], "uploaded key")
    check(not errors, "page error")
    p.close()
    return dict(
        page=sha(path),
        field=len(src),
        rows=len(layout.bands),
        outputs=outputs,
        api=api,
        query_download=proof,
        hits=sum(r["hit"] for r in outputs[:-1]),
        refused=outputs[-1]["hit"],
    )


def main(pin):
    start = book.begin()
    check(not OUT.exists() and sha(book.FREEZE) == pin, "frozen source")
    sample, items = web.specimen()
    check(
        digest(sample) == "e2e22d366abd09d0d8eb3dd7b6e348f2ff59687b58cd1ee2c10a1912d3c36c8e",
        "original example",
    )
    pair = spacing.analyze(Image.open(BytesIO(sample)).convert("RGBA"), both=True)
    a, parts = web.bundle(original=True)
    b, parts2 = web.bundle()
    check(parts == parts2 and sha(SITE) == digest(b), "common payload")
    with TemporaryDirectory() as name, sync_playwright() as w:
        folder = Path(name)
        baseline = folder / "original.html"
        baseline.write_bytes(a)
        check(
            sha(baseline) == "7533466f86fb32c81e1262d627b366d509f63028ec1fdbf8285bfb0cb85d3df6",
            "registered baseline",
        )
        c = w.chromium.launch(headless=True, args=["--disable-gpu", "--disable-dev-shm-usage"])
        old = run(c, baseline, pair.prior, items, "original", folder)
        new = run(c, SITE, pair.layout, items, "spacing", folder)
        mobile = c.new_page(viewport={"width": 390, "height": 844}, offline=True)
        issues = []
        setup(mobile, SITE, issues, "zh")
        check(mobile.evaluate("document.documentElement.lang") == "zh-CN" and not issues, "mobile")
        mobile.screenshot(path=folder / "mobile.png", full_page=True)
        version = c.version
        c.close()
        images = {}
        for f in folder.glob("*.png"):
            target = HOME / f.name
            target.write_bytes(f.read_bytes())
            images[f.name] = sha(target)
    improved = new["field"] > 14 and new["hits"] > old["hits"] and new["refused"] >= old["refused"]
    write(
        OUT,
        dict(
            pin=pin,
            images=images,
            version=version,
            plan=sha(HOME / "plan.md"),
            design=sha(HOME.parents[1] / "spacing/protocol.md"),
            example=digest(sample),
            checker=sha(Path(__file__)),
            bytes=len(b),
            assets=parts,
            spacing=pair.spacing,
            original=old,
            adaptive=new,
            improved=improved,
            cost=book.cost(start),
        ),
    )
    print(sha(OUT), old["hits"], new["hits"], improved)


if __name__ == "__main__":
    main(*sys.argv[1:])
