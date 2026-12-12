"""Exercise the live local workspace in a temporary tab of its existing browser.

Run from the repository root with a local scan-enabled studio. No attempt to
access the system clipboard. Private archives and scan screenshots stay local.
"""

from __future__ import annotations
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright, expect
from radial.stream_folio import Folio, Glyph, png

CARD = Path("evidence/stream-v1/desk/model.json")
ROOT = Path(".local/stream-v1/studio/replay")
FILE = CARD.parent / "browser.json"


def digest(data):
    return sha256(data).hexdigest()


def specimen():
    y, x = np.mgrid[:77, :81]
    inside = (
        (np.abs((x - 40) ** 2 + (y - 38) ** 2 - 27**2) < 115)
        | ((np.abs(y - 38) <= 2) & (x > 7) & (x < 70))
        | ((np.abs(x - 40) < 3) & (y > 4) & (y < 58))
        | ((np.abs(x - y + 13) < 3) & (x > 15) & (y < 54))
        | ((np.abs(x + y - 93) < 3) & (x < 65) & (y < 54))
    )
    canvas = np.empty((77, 81, 4), dtype="uint8")
    canvas[..., :3] = [18, 73, 91]
    canvas[..., 3] = np.where(inside, 175 + x % 80, 0)
    return Image.fromarray(canvas)


def bench(p, port, card, folder, public):
    host = f"http://127.0.0.1:{port}"
    data = p.request.get(host + "/api/model").json()
    assert data["fingerprint"] == card["bindings"][card["language"]["file"]]
    assert data["desk"]["samples"] and data["mode"] == "continuation"
    errors = []
    p.on("pageerror", lambda ev: errors.append(str(ev)))
    p.set_default_timeout(30000)
    p.goto(host)
    click, loc = p.click, p.locator

    def active():
        expect(loc("#locale")).to_be_enabled(timeout=30000)
        expect(loc("#alert")).to_be_hidden()

    def snap(name, release=False):
        p.wait_for_timeout(150)
        p.evaluate("scrollTo(0,0)")
        path = (public if release else folder) / name
        p.screenshot(path=str(path), full_page=True)
        return digest(path.read_bytes())

    def download(button, name):
        with p.expect_download() as job:
            click(button)
        out = folder / name
        job.value.save_as(out)
        return out.read_bytes()

    def text(s):
        loc("#question").fill(s)
        click("#inspect")
        active()
        expect(loc("#edit")).to_be_enabled()

    def put():
        loc("#verb").select_option("replace")
        loc("#art").set_input_files(
            dict(name="drawing.png", mimeType="image/png", buffer=png(specimen()))
        )
        expect(loc("#zoomInfo")).to_contain_text(g.digest[:16])
        active()

    def send():
        click("#submit")
        active()
        expect(loc("#download")).to_be_enabled()
        return json.loads(loc("#rawOut pre").text_content())

    def raw():
        return json.loads(loc("#rawIn pre").text_content())

    def reset():
        click("#reset")
        expect(loc("#question")).to_be_empty()

    def edit(i):
        loc("#inTiles .tile").nth(i).click()
        expect(loc("#editor")).to_be_visible()
        active()

    def exact(name):
        got = download("#getGlyph", name)
        actual = Image.open(BytesIO(got))
        assert actual.mode == "RGBA" and actual.size == (81, 77)
        assert actual.tobytes() == g.rgba
        return digest(got)

    def upload(name):
        loc("#file").set_input_files(folder / name)
        expect(loc("#edit")).to_be_enabled()
        active()

    g = Glyph.from_image(specimen())
    expect(loc("body.online")).to_be_visible()
    locale = loc("#locale").inner_text()
    if locale != "English":
        click("#locale")
    result = dict(shape=g.digest, bundle=data["bundle"], weights=data["fingerprint"], captures={})
    try:
        text("这行字中有一个○，它占一格。")
        edit(7)
        put()
        result["captures"]["intervention.png"] = snap("intervention.png", True)
        first = exact("inserted.png")
        for b in ["repeat", "prev", "remove", "undo", "apply"]:
            click("#" + b)
            active()
        check = raw()
        assert (
            check["variable"] == [[6, 0], [8, 0]]
            and check["addresses"][6] == check["addresses"][8] >= 16384
        )
        result["mixed"] = check
        result["mixed_file"] = digest(download("#inputFile", "mixed.eqg"))
        reset()
        upload("mixed.eqg")
        assert raw() == check
        for i in [6, 8]:
            edit(i)
            assert exact(f"g{i}.png") == first
            click("#closeEdit")
        click("#params summary")
        loc("#limit").select_option("32")
        sent = send()
        result["continuation"] = dict(
            raw=loc("#plain").text_content(),
            objects=loc("#outTiles .image").count(),
            addresses=sent.get("details", {}).get("visual_output"),
        )
        result["live_download"] = digest(download("#download", "read.json"))
        result["captures"]["mixed.png"] = snap("mixed.png")
        reset()
        click("#examples button:last-child")
        active()
        expect(loc("#route")).to_have_value("full")
        question = "小篆长什么样？"
        loc("#question").fill(question)
        old = send()
        # Use the selected position, without reading any edition target.
        assert old["status"] == "selected" and len(old["evidence"]) == 1
        chosen = old["evidence"][0]["index"]
        record = dict(
            question=question,
            original=old["evidence"],
            field=old["selection"]["field"],
            source=old["source"],
            drawings=loc("#inTiles .image").count(),
        )
        result["chart"] = record
        record["private_capture"] = snap("chart.png")
        edit(chosen)
        put()
        click("#attach")
        active()
        expect(loc("#readWarning")).to_be_visible()
        edited = send()
        assert edited["selection"]["field"] == record["field"]
        assert edited["intervention"]["changed"] == [chosen]
        assert edited["evidence"] == [dict(index=chosen, box=None, origin="edit", pixels=g.digest)]
        record.update(
            change=edited["intervention"], output=edited["carrier"], evidence=edited["evidence"]
        )
        click("#answer button")
        assert exact("answer.png") == first
        click("#closeEdit")
        carrier = download("#outFile", "answer.eqg")
        frame = download("#outImage", "frame.png")
        record.update(transport=digest(carrier), page=digest(frame), crop=first)
        assert Folio.read(frame) == Folio((g,))
        # Check the JS request to copy an image without touching a user's clipboard.
        p.evaluate("""() => {Object.defineProperty(navigator,'clipboard',{configurable:true,value:{
          async write(items){
            const file = await items[0].getType("image/png");
            const buf=await crypto.subtle.digest("SHA-256",await file.arrayBuffer());
            window.copyFile = Array.from(new Uint8Array(buf)).map(k=>k.toString(16).padStart(2,'0')).join("");
          }
        }});}""")
        click("#copyOutput")
        expect(loc("#copyOutput")).to_contain_text("已复制图像")
        assert p.evaluate("window.copyFile") == digest(frame)
        click("#sendBack")
        active()
        assert raw()["sha256"] == record["output"] and loc("#route").input_value() == "native"
        for file in ("answer.eqg", "frame.png"):
            reset()
            upload(file)
            assert raw()["sha256"] == record["output"]
            click("#inputPixels")
            expect(loc("#viewer")).to_be_visible()
            click("#closePic")
            edit(0)
            assert exact(file + "-again.png") == first
            click("#closeEdit")
        reset()
        click('[data-tab="library"]')
        loc("#entry").fill("山")
        click("#findSubmit")
        active()
        result["library"] = dict(head="山", images=loc("#sources .picButton").count())
        loc("#sources .picButton").first.click()
        click("#picUse")
        active()
        result["library"]["reading"] = raw()["reading"]["prediction"]
        reset()
        click('[data-tab="train"]')
        expect(loc("#legend")).not_to_be_empty()
        result["captures"]["training.png"] = snap("training.png", True)
        click('[data-tab="read"]')
        click("#locale")
        session = p.context.new_cdp_session(p)
        try:
            session.send(
                "Emulation.setDeviceMetricsOverride",
                dict(width=390, height=844, deviceScaleFactor=1, mobile=True),
            )
            text("The new mark is ○ in this line.")
            edit(16)
            put()
            result["captures"]["small.png"] = snap("small.png")
            result["mobile"] = p.evaluate("()=>[document.body.scrollWidth, innerWidth]")
            assert result["mobile"][0] <= 390 and result["mobile"][1] == 390
        finally:
            session.send("Emulation.clearDeviceMetricsOverride")
            session.detach()
        assert errors == []
        return result
    finally:
        if loc("#editor").is_visible():
            click("#closeEdit")
        if loc("#locale").inner_text() != locale:
            click("#locale")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cdp", type=int, default=9478)
    parser.add_argument("--port", type=int, default=8180)
    parser.add_argument("--release", action="store_true")
    args = parser.parse_args()
    if not __debug__ or args.release and FILE.exists():
        raise FileExistsError(FILE)
    ROOT.mkdir(parents=True, exist_ok=True)
    public = FILE.parent if args.release else ROOT
    card = json.loads(CARD.read_bytes())
    with sync_playwright() as w:
        b = w.chromium.connect_over_cdp(f"http://127.0.0.1:{args.cdp}")
        p = b.contexts[0].new_page()
        try:
            info = bench(p, args.port, card, ROOT, public)
            info["engine"] = b.version
        finally:
            p.close()
    info["files"] = {
        str(f): digest(f.read_bytes())
        for f in [
            CARD,
            Path("research/check_stream_desk.py"),
            Path("radial/stream_desk.py"),
            *sorted(Path("radial/desk").glob("*")),
        ]
        if f.is_file()
    }
    path = public / FILE.name
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(path, digest(path.read_bytes()))


if __name__ == "__main__":
    main()
