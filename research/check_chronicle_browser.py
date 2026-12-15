"""Check the portable illustrated reader, its original pictures and edited input streams."""

from __future__ import annotations
import base64
from zipfile import ZipFile
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image
from playwright.sync_api import sync_playwright

from radial import form_ink as ink
from radial.build_pocket import VOCAB
from radial.build_chronicle import DEFAULT, FONTS, ADDRESS
from radial.form_material import DATA, BASE, read
from radial.form_reader import Answer, layout, public_entries
from radial.form_link import Link
from radial.stream_codec import StreamCodec
from radial.stream_folio import Folio, Glyph, png
from radial.stream_ink_sheet import sheet, unpack

PROTOCOL = "ebfb725521733c2251e452a89c3841f36518ac5b1cf6402afe9fadc15526096e"
EDITION = "04e93f00b013ef56c5eedaadf4d188fa5b2eb81f743e90f57e6b39794c8b04bb"
ROOT = BASE / "reader"
DIR = DATA / "reader"
KEY = """<script type="application/json" id="pack">"""
CHINESE = "先看「水」的小篆，再看金文。"
ENGLISH = "Show 水 in seal script, then bronze."


def digest(raw):
    return sha256(raw.read_bytes() if isinstance(raw, Path) else raw).hexdigest()


def plate(h):
    return read(DATA / "plates" / (h + ".png"), h)


def record(x):
    return json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def all_plates(p, src, count=3476):
    """Restore just the shared illustrated data for an independent operator-level check."""
    p.evaluate("""() => {
        const x=document.createElement("input");
        x.type="file";x.hidden=true;x.id="editionUnderTest";document.body.append(x);
    }""")
    element = p.locator("#editionUnderTest")
    element.set_input_files(str(src.absolute()), timeout=90000)
    try:
        raw = element.evaluate_handle(
            """async (x,k)=>{
           const file=await x.files[0].text();
           const a=JSON.parse(file.split(k)[1].split("</script>")[0]);
           return ChronicleReader.restore({book:a.book,labels:a.labels,token:a.token,font:a.font,archive:!!a.archive});
        }""",
            KEY,
        )
    finally:
        element.evaluate("e=>e.remove()")
    verified = []
    start = perf_counter()
    try:
        for j in range(0, count, 96):
            rows = raw.evaluate(
                """async (m,start)=>{
               const out=[];
               for(let k=start;k<Math.min(m.refs.length,start+96);k++){
                 const g=await m.draw(k);
                 const match=await m.identify(g);
                 if(!match||match.ref!==k||m.rows[match.row].fields[match.stage]!==k)throw Error("digital entry "+k);
                 const changed={...g,rgba:g.rgba.slice()};
                 const i=(k*337%(g.width*g.height))*4;
                 if(k%3===0)changed.rgba[i+3]^=1;
                 if(k%3===1)changed.rgba[i+1]^=1;
                 if(k%3===2)for(let c=0;c<3;c++)changed.rgba[i+c]^=1;
                 if(await m.identify(changed)!==null)throw Error("uncaught mutation "+k);
                 out.push([match.row,match.stage,k,m.refs[k].png]);
               }
               return out;
            }""",
                j,
            )
            verified.extend(rows)
    finally:
        raw.dispose()
    assert len(verified) == count
    return verified, perf_counter() - start


def run(p, src, d, mode, material):
    a = material["book"]
    manual = mode == "preview"
    loc = p.locator
    codec = StreamCodec.load(VOCAB)
    board = layout(public_entries(json.loads(read(FONTS, EDITION))))
    channel = Link(board.keys)
    assert len(a["rows"]) == len(board.rows) == 1628
    assert material["labels"] == ink.TITLES
    for r, entry in zip(board.rows, a["rows"], strict=True):
        assert list(r) == [None if k is None else a["refs"][k]["png"] for k in entry["fields"]]
    for h, payload in a["art"].items():
        assert base64.b64decode(payload) == plate(h)
    screens = {}
    tests = {}

    def wait(problem=False):
        loc("body[data-ready=true] #read[aria-busy=false], #status.error").first.wait_for(
            state="attached"
        )
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth+1"), "horizontal scroll"
        assert loc("#status").evaluate("x=>x.classList.contains('error')") == problem, loc(
            "#status"
        ).text_content()

    def click(selector, problem=False):
        loc(selector).click()
        wait(problem)

    def upload(selector, name, data, typ="image/png", problem=False):
        loc(selector).set_input_files(dict(name=name, buffer=data, mimeType=typ))
        wait(problem)

    def inspect():
        if not loc("#inspect").evaluate("e=>e.open"):
            click("#inspect summary")

    def shot(label):
        wait()
        file = d / (label + ".png")
        p.mouse.move(6, 4)
        p.evaluate("document.fonts.ready.then(()=>true)")
        p.screenshot(path=file, full_page=True, animations="disabled")
        screens[file.name] = digest(file)

    emitted = {}
    bundled = set()
    files = []
    p.on("download", lambda f: files.append(f))

    def take(selector):
        loc(selector).focus()
        p.evaluate("""() => {
                window.qaPayload=new Promise((resolve,reject)=>{
                  document.addEventListener('equiform-export',async ({detail})=>{
                    const data=new Uint8Array(await detail.blob.arrayBuffer());
                    const link=document.getElementById("savedFile");
                    const pieces=[];
                    for(let i=0;i<data.length;i+=8192)
                       pieces.push(String.fromCharCode(...data.slice(i,i+8192)));
                    resolve([link.href,link.download,detail.filename,btoa(pieces.join(""))]);
                  },{once:true});
                  setTimeout(()=>reject(Error("no save payload")),5000);
                });
        }""")
        loc(selector).press("Enter")
        wait()
        url, name, filename, b64 = p.evaluate("window.qaPayload")
        assert name == filename and url not in emitted
        raw = base64.b64decode(b64, validate=True)
        emitted[url] = (name, digest(raw))
        return raw

    def deliveries():
        # Check the user-visible fallback separately. Chromium may throttle a dense
        # burst of automatic downloads. Compare every landed file with its blob.
        with p.expect_download(timeout=10000):
            click("#savedFile")
        received = set()
        for f in files:
            name = d / "temporary.download"
            f.save_as(name)
            key, expected = emitted[f.url]
            assert digest(name) == expected and f.suggested_filename == key
            received.add(f.url)
            name.unlink()
            f.delete()
        verified = {emitted[url][0] for url in received}
        assert verified == {n for n, _ in emitted.values()}
        return dict(
            exports=len(emitted),
            landed=len(received),
            files_verified=len(files),
            names=sorted(verified),
            fallback=files[-1].url in received,
        )

    def ask(q):
        click("[data-tab=ask]")
        loc("#q").fill(q)
        click("#read")

    def check(label, q=None, original=None, err=(0,) * 8, typed=False):
        """Independently decode the frames, visual keys and emitted packet."""
        question = take("#inputSheet")
        raw = unpack(question)
        if q is not None:
            assert ink.text_folio(q) == raw
        if original is not None:
            assert original == raw
        meta = take("[data-save=metadata]")
        desc = json.loads(meta)
        assert desc["schema"] == "equiform/1" and desc["pins"] == material["pins"]
        assert desc["stop"] and desc["zero_based"]
        channelout = desc["channel"]
        inspect()
        packet = take("#wireDownload")
        pos, order, errors = channel.decode(packet, len(raw))
        assert errors == tuple(channelout["corrected"]) == err and packet.hex() == channelout["hex"]
        if not any(errors):
            assert channel.encode(pos, order) == packet
        assert pos == desc["position"] and list(order) == desc["order"]
        ref = board.directory.find(ink.visible(raw.cells[pos]))
        if raw.cells[pos].width == raw.cells[pos].height == 32:
            assert ref == desc["page"]
        else:
            # Arbitrary pictures use the browser's projection to 32 px, not PIL's resizer.
            assert ref is None and desc["page"] is None
        sentence = Answer(pos, ref, order, True, None).return_stream(board, raw, plate)
        out = take("[data-save=sheet]")
        frame = take("[data-save=frame]")
        assert unpack(out) == sentence == Folio.read(frame)
        if label in {"zh", "wire-corrected", "anonymous", "reentry", "narrow"}:
            z = take("#bundle")
            with ZipFile(BytesIO(z)) as check_zip:
                expected = {
                    "ask.html": question,
                    "glyphs.html": out,
                    "glyphs.png": frame,
                    "selection.json": meta,
                    "address.bin": packet,
                }
                assert len(check_zip.namelist()) == 5 and check_zip.testzip() is None
                assert {n: check_zip.read(n) for n in check_zip.namelist()} == expected
                bundled.add(label)
        assert loc("#replyMarks button").count() == len(sentence)
        assert [(e["source"] or {}).get("png") for e in desc["fields"]] == (
            [] if ref is None else [board.rows[ref][j] for j in order]
        )
        assert loc("#figures .plate").count() == len(desc["fields"])
        if typed:
            click("#toTokens")
            projection = json.loads(loc("#outTokens").text_content())
            assert codec.decode(projection["ids"]) == projection["text"] == q[pos]
            assert projection["utf8"] == list(q[pos].encode())
            assert projection == desc["output"][0]["code"]
        else:
            assert loc("#toTokens").is_disabled()
            assert desc["output"][0]["code"] is None
        print(label, desc["heading"], order, pos, len(sentence), flush=True)
        tests[label] = dict(
            input=raw.fingerprint,
            outputs=sentence.fingerprint,
            png=digest(frame),
            html=digest(out),
            source=desc["source"],
            query=q,
            position=pos,
            fields=order,
            plate=desc["exact_plate"],
            heading=desc["heading"],
            channel=channelout,
            metadata=digest(meta),
            length=len(sentence),
            byte_projection=typed,
            alternatives=desc["alternatives"],
        )
        return raw, packet, sentence, frame, out

    start = perf_counter()
    p.goto(src.resolve().as_uri(), wait_until="domcontentloaded")
    wait()
    load_s = perf_counter() - start
    assert loc("#q").input_value() == "馬"
    shot("opening")
    click("#about")
    assert len(loc("#noticeText").text_content()) > 3000
    assert json.loads(loc("#receipts").text_content()) == material["pins"]
    click("#info [data-close]")
    click("#catalogue")
    assert loc("#list button").count() == 60
    click("#more")
    assert loc("#list button").count() == 120
    loc("#search").fill("魚")
    assert loc("#list button").count() == 1
    click("#list button")
    assert loc("#detailTitle").text_content().startswith("魚")
    shot("library")
    click("#detail .largeImages button:first-child")
    url = loc("#detail a").get_attribute("href")
    assert url.startswith("https://commons.wikimedia.org/wiki/File:")
    f = take("#detail .tools button:first-child")
    source = next(v for v in a["refs"] if v["page"] == url)
    assert plate(source["png"]) == f
    click("#details [data-close]")
    click("#browse [data-close]")
    click("#language")
    assert loc("html").get_attribute("lang") == "en"
    p.set_viewport_size(dict(width=393, height=852))
    click("#swatches button:nth-child(2)")
    shot("water-en")
    click("[data-tab=write]")
    assert loc("#pad").is_visible()
    click("[data-tab=ids]")
    assert codec.decode(json.loads(loc("#codes").input_value())) == "水"
    click("[data-tab=photo]")
    assert loc("#scope").input_value() == "auto"
    click("[data-tab=ask]")
    p.set_viewport_size(dict(width=1368, height=1010))
    click("#language")
    verification, seconds = all_plates(p, src)
    assert len({(r, t) for r, t, _, _ in verification}) == 3476
    for r, t, k, h in verification:
        assert board.rows[r][t] == h and a["rows"][r]["fields"][t] == k
    result = dict(
        digital=3476,
        mutants_rejected=3476,
        addresses=digest(record(verification).encode()),
        material_s=seconds,
        load_s=load_s,
        example=url,
        screenshots=screens,
        checks=tests,
    )
    print("verified all plates", seconds, flush=True)
    if manual:
        assert loc("#read").is_disabled()
        result["exports"] = deliveries()
        return result
    for key in ("馬", "魚", "水"):
        ask(key)
        check("entry-" + key, key, typed=True)
    click("#pair")
    q, word, pictures, framed, book = check("zh", CHINESE, typed=True)
    assert loc("#q").input_value() == CHINESE
    shot("two-forms")
    for kind in ("native", "utf8", "bytes"):
        click("[data-tab=ids]")
        loc("#format").select_option(kind)
        wait()
        supplied = json.loads(loc("#codes").input_value())
        actual = {
            "native": codec.encode(CHINESE),
            "utf8": list(CHINESE.encode()),
            "bytes": [base64.b64encode(t.encode()).decode() for t in CHINESE],
        }[kind]
        assert supplied == list(actual)
        click("#read")
        assert check("tokens-" + kind, CHINESE, typed=True)[:3] == (q, word, pictures)
    upload("#imageFile", "missing-labels.html", sheet(q), "text/html")
    assert check("question-sheet", CHINESE)[:3] == (q, word, pictures)
    inspect()
    upload("#wireFile", "channel.bin", word, "application/octet-stream")
    assert check("wire-exact", CHINESE)[:3] == (q, word, pictures)
    mask = (1 << 79) - 1
    for bit in range(319, 368, 7):
        mask |= 1 << bit
    bad = (int.from_bytes(word, "little") ^ mask).to_bytes(46, "little")
    assert word != bad
    upload("#wireFile", "damage.bin", bad, "application/octet-stream")
    assert check("wire-corrected", CHINESE, err=(79, 1, 1, 1, 1, 1, 1, 1))[:3] == (q, bad, pictures)
    upload("#wireFile", "truncated.bin", word[:-1], "application/octet-stream", True)
    assert loc("#status.error").is_visible()
    loc("#again").click()
    wait()
    inspect()
    click("#sendBack")
    from_buttons = check("reply-loop", original=pictures)
    upload("#imageFile", "delivered.png", framed)
    assert check("reply-frame", original=pictures)[:3] == from_buttons[:3]
    upload("#imageFile", "delivered.html", book, "text/html")
    assert check("reply-sheet", original=pictures)[:3] == from_buttons[:3]

    for label, query in [
        ("zh-reverse", "先看「水」的金文，再看小篆。"),
        ("zh-changed", CHINESE.replace("水", "魚")),
        ("en", ENGLISH),
        ("en-reverse", "Show 水 in bronze, then seal script."),
        ("en-changed", ENGLISH.replace("水", "魚")),
        ("unknown", "π"),
    ]:
        if label == "en":
            click("#language")
        ask(query)
        check(label, query, typed=True)
        if label == "en":
            shot("two-forms-en")
    # A two-cell stream can be changed without returning to the text.
    ask("馬魚")
    click("#questionMarks button:first-child")
    click("#later")
    assert loc("#answer").is_hidden()
    check_after = loc("#questionMarks .set")
    assert check_after.count() == 1
    click("#again")
    check("move", "魚馬", typed=True)
    click("#questionMarks button:first-child")
    click("#remove")
    click("#again")
    check("remove", "馬", typed=True)
    click("#restore")
    click("#again")
    check("restore", "馬魚", typed=True)
    ask("馬")
    click("#questionMarks button:first-child")
    image = Image.new("RGBA", (51, 47), (231, 25, 134, 0))
    mark = Image.open(BytesIO(f)).convert("L").resize(image.size, Image.Resampling.LANCZOS)
    image.putalpha(mark.point(lambda x: 255 - x))
    image.putpixel((3, 0), (12, 13, 14, 0))
    image.putpixel((14, 22), (20, 0, 30, 99))
    trans = png(image)
    upload("#cellFile", "anonymous.png", trans)
    click("#again")
    custom = Folio((Glyph.from_image(image),))
    r = check("anonymous", original=custom)
    assert r[2] == custom and tests["anonymous"]["plate"] is None
    shot("unnamed")
    # Exact digital source comparison is separate from the optical top five.
    upload("#imageFile", "plate.png", f)
    full = Folio((ink.addressed_picture(f),))
    assert check("reentry", original=full)[2] == full
    assert tests["reentry"]["plate"]["source"]["png"] == source["png"]
    assert loc("#provenance").is_visible()
    shot("original-plate")
    click("#provenance .strong")
    assert loc("#detailTitle").text_content().startswith("魚")
    click("#details [data-close]")
    click("[data-tab=write]")
    pad = loc("#pad")
    pad.scroll_into_view_if_needed()
    box = pad.bounding_box()
    for strokes in [
        ((0.49, 0.08), (0.32, 0.74), (0.12, 0.87)),
        ((0.40, 0.48), (0.75, 0.85)),
        ((0.64, 0.08), (0.73, 0.14)),
    ]:
        for k, (x, y) in enumerate(strokes):
            p.mouse.move(box["x"] + x * box["width"], box["y"] + y * box["height"], steps=7)
            if k == 0:
                p.mouse.down()
        p.mouse.up()
    click("#undo")
    click("#read")
    drawn = check("drawing")
    assert len(drawn[0]) == 1 and drawn[0] == drawn[2]
    assert tests["drawing"]["plate"] is None and tests["drawing"]["alternatives"]
    click("#clear")
    click("#read", True)
    # Try a photographed print with surrounding margin and non-native scale.
    photo = Image.new("L", (273, 250), "white")
    photo.paste(ink.text_folio("水", 1).cells[0].original().convert("L").resize((194, 194)), (46, 33))
    upload("#imageFile", "margin.jpg", jpeg(photo), "image/jpeg")
    check("photo")
    test = loc("#cutInfo").text_content()
    assert loc("#cuts").is_visible()
    result["photo_status"] = test
    result["bundles"] = sorted(bundled)

    click("[data-tab=ids]")
    loc("#format").select_option("utf8")
    wait()
    loc("#codes").fill("[999]")
    click("#read", True)
    ask("馬")
    assert check("recovered", "馬", typed=True)[2].fingerprint == tests["entry-馬"]["outputs"]
    ask("水")
    p.set_viewport_size(dict(width=360, height=760))
    check("narrow", "水", typed=True)
    result["bundles"] = sorted(bundled)
    assert len(bundled) == 5
    shot("narrow-en")
    p.set_viewport_size(dict(width=1368, height=1010))
    result["exports"] = deliveries()
    return result


def jpeg(image):
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=91)
    return buf.getvalue()


def main(mode):
    read(ROOT / "checks.md", PROTOCOL)
    src = DEFAULT if mode == "release" else DIR / (mode + ".html")
    d = DIR / ("verified-" + mode)
    assert mode in {"candidate", "preview", "release", "fixture"}
    d.mkdir(parents=True, exist_ok=True)
    content = src.read_text()
    assert content.count(KEY) == 1
    material = json.loads(content.split(KEY, 1)[1].split("</script>", 1)[0])
    assert material["receipt"] == EDITION and material["preview"] == (mode == "preview")
    if mode == "fixture":
        assert material["pins"] == {"fixture": "UNTRAINED / DO NOT DISTRIBUTE"}
        assert src.resolve().is_relative_to(DIR.resolve()) and b"PRIVATE UI FIXTURE" in src.read_bytes()
    elif not material["preview"]:
        assert material["pins"] == json.loads(ADDRESS.read_bytes())
    errors = []
    requests = []
    with sync_playwright() as api:
        browser = api.chromium.connect_over_cdp("http://127.0.0.1:9478")
        context = browser.new_context(
            accept_downloads=True, offline=True, viewport=dict(width=1368, height=1010)
        )
        try:
            p = context.new_page()
            p.set_default_timeout(17000)
            p.on("pageerror", lambda err: errors.append(str(err)))
            p.on(
                "console",
                lambda msg: print("browser", msg.type, msg.text[:146], flush=True)
                if msg.type in ["warning", "error"]
                else None,
            )
            p.on("request", lambda req: requests.append(req.url.split(":", 1)[0]))
            details = run(p, src, d, mode, material)
            assert not errors and set(requests) <= {"file", "blob", "data"}
            version = browser.version
        except Exception:
            print("browser errors", errors[:3], flush=True)
            try:
                p.screenshot(path=d / "problem.png", full_page=True)
            finally:
                raise
        finally:
            context.close()
    out = dict(
        mode=mode,
        protocol=PROTOCOL,
        reader=digest(src),
        bytes=src.stat().st_size,
        verifier=digest(Path(__file__)),
        edition=EDITION,
        bindings=material["pins"],
        browser=version,
        offline=True,
        network_attempts=0,
        **details,
    )
    file = d / "browser.json"
    file.write_text(record(out))
    print(digest(file), len(details["checks"]), len(details["screenshots"]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
