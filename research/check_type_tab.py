"""Exercise the local browser and read every exported frame independently."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from PIL import Image, ImageFont, ImageDraw
from playwright.sync_api import sync_playwright
from radial.build_type import SITE, RECORD, PIN, pack, digest
from radial.stream_folio import Folio
from radial.ilm.language import Input
from research.fit_ilm_palette import EXTRA, render

SCRIPT = """async () => {
 const a=await window.TypeSpace.open();
 const q=a.text("analysis","italic"), all=a.collection("italic"), f=x=>JSON.stringify(x);
 const p=a.read(q,all), shifted=a.read(q.slice().reverse(),all.slice().reverse());
 if (p.gap!==shifted.gap||p.total!==shifted.total||p.joint.text!==Array.from(shifted.joint.text).reverse().join(""))throw Error("order");
 if (a.read(a.tokens(a.encode("analysis"),"italic"),all).joint.text!==p.joint.text)throw Error("tokens");
 const blank={width:12,height:16,rgba:new Uint8Array(12*16*4).fill(255)};
 const raw=a.read([blank]);
 if(raw.joint.text!==null||f(raw.joint.cells[0].rgba)!==f(blank.rgba))throw Error("retention");
 const b=a.text("abc","mono");
 const changed=a.read([b[0],q[1],b[2]]);
 b[0].rgba[0]^=255;
 if(changed.input[0].rgba[0]===b[0].rgba[0])throw Error("mutable");
 let rejected;
 try{a.read(a.collection("italic"),a.collection("mono"))}catch(e){rejected=e.message}
 if(!rejected?.includes("Too many"))throw Error("oversized");
 return {reverse:true,ids:p.joint.ids,margin:p.gap,blank:true,editable:true,rejected};
}"""


def sha(path):
    return digest(path.read_bytes())


def controls(p):
    return {
        id: p.locator("#" + id).text_content() for id in ("size", "localText", "jointText", "summary")
    }


def check(p, width, lang, style, key, expected, example, work, track):
    p.set_default_timeout(5000)
    p.set_viewport_size({"width": width, "height": 850})
    p.goto(SITE.as_uri() + f"?lang={lang}&key={key}&style={style}")
    p.wait_for_selector("html[data-loaded='1']")
    assert p.evaluate("document.documentElement.scrollWidth") <= width
    before = controls(p)
    assert before["jointText"] == key and before["localText"] == expected, before
    path = RECORD / example
    p.screenshot(path=str(path), full_page=True)
    assert p.locator("#joint button").count() == len(key)
    p.locator("#local button").last.click()
    assert p.locator("#original button[aria-pressed=true]").get_attribute("data-at") == str(len(key) - 1)
    p.locator("#amount").press("Home")
    zero = controls(p)
    assert p.locator("#amount").input_value() == "0"
    p.locator("#amount").press("End")
    assert controls(p) == before
    p.click("[data-kind=tokens]")
    assert controls(p) == before
    p.fill("#key", "a, ?")
    assert p.is_visible("#notice") and p.is_disabled("#aligned") and not controls(p)["jointText"]
    ids = p.evaluate("async key=> (await TypeSpace.open()).encode(key)", key)
    p.fill("#key", json.dumps(ids))
    assert controls(p) == before
    p.click("summary")
    result = dict(
        view=width,
        lang=lang,
        face=style,
        key=key,
        example=sha(path),
        plain=zero,
        calibrated=before,
        input_ids=ids,
    )
    files = {}
    for b in ["raw", "aligned", "support", "save"]:
        with p.expect_download() as dl:
            p.click("#" + b)
        fn = work / dl.value.suggested_filename
        dl.value.save_as(str(fn))
        files[b] = fn
    result["exports"] = {k: sha(v) for k, v in files.items()}
    orig = Folio.read(files["raw"].read_bytes())
    assert orig.cells == tuple(render(c, *EXTRA[style]) for c in key)
    assert Folio.read(files["aligned"].read_bytes()) == Input("trained").stream(key).visual
    sample = Folio.read(files["support"].read_bytes()).cells
    assert len(sample) == 26 and set(c.rgba for c in sample) == set(
        render(chr(97 + i), *EXTRA[style]).rgba for i in range(26)
    )
    p.click("[data-kind=image]")
    p.set_input_files("#image", files["raw"])
    p.wait_for_selector("#original button")
    export = controls(p)
    assert "frame" in export["size"] and export["jointText"] == zero["jointText"]
    p.set_input_files("#extras", files["support"])
    assert controls(p)["jointText"] == key
    p.click("#clear")
    assert controls(p) == export
    p.set_input_files("#image", files["aligned"])
    p.wait_for_function(
        "document.getElementById('localText').textContent===arg", arg=key
    ) if False else None
    p.wait_for_function("k=>document.getElementById('localText').textContent===k", arg=key)
    result["aligned_read"] = controls(p)
    p.click("[data-kind=text]")
    assert p.locator("#key").input_value() == key
    p.select_option("#style", "native")
    assert controls(p)["jointText"] == controls(p)["localText"] == key
    p.fill("#key", "book")
    assert controls(p)["jointText"] == "book"
    p.goto(files["save"].as_uri() + "?lang=en")
    p.wait_for_selector("html[data-loaded='1']")
    assert controls(p)["jointText"] == "glyphs" and p.locator("#key").input_value() == "glyphs"
    if track:
        result["api"] = p.evaluate(SCRIPT)
        p.click("[data-kind=image]")
        p.set_input_files("#image", RECORD / "line.png")
        p.wait_for_selector("#original button")
        result["line"] = controls(p)
        p.screenshot(path=str(RECORD / "camera.png"), full_page=True)
        print(result["line"])
    return result


def main():
    start = perf_counter()
    assert SITE.read_bytes() == pack() and sha(RECORD / "letters.json") == PIN
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", 42)
    img = Image.new("RGB", (190, 78), "white")
    ImageDraw.Draw(img).text((95, 39), "glyphs", font=font, anchor="mm", fill="black")
    assert img.convert("L").point(lambda i: 255 - i).getbbox()[0] > 0
    img.save(RECORD / "line.png")
    logs = []
    with TemporaryDirectory() as d, sync_playwright() as w:
        b = w.chromium.launch(headless=True, args=["--disable-gpu", "--disable-dev-shm-usage"])
        out = dict(
            browser=b.version,
            page=sha(SITE),
            bytes=SITE.stat().st_size,
            engine=PIN,
            verifier=sha(Path(__file__)),
            cases=[],
        )
        for width, lang, style, key, err, file in [
            (1248, "en", "mono", "glyphs", "qtyphs", "glyphs.png"),
            (1248, "zh", "italic", "analysis", "nnnlvsis", "analysis.png"),
            (393, "zh", "italic", "analysis", "nnnlvsis", "phone.png"),
            (352, "en", "mono", "glyphs", "qtyphs", "small.png"),
        ]:
            p = b.new_page(offline=True)
            p.on("pageerror", lambda error: logs.append(str(error)))
            p.on("request", lambda req: logs.append(req.url) if req.url.startswith("http") else None)
            out["cases"].append(
                check(p, width, lang, style, key, err, file, Path(d), width == 1248 and lang == "en")
            )
            p.close()
            assert not logs, logs
        b.close()
    out.update(
        errors=logs,
        line=sha(RECORD / "line.png"),
        line_face="DejaVu Serif 42",
        line_input="glyphs",
        camera=sha(RECORD / "camera.png"),
        seconds=perf_counter() - start,
    )
    (RECORD / "interface.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(out["seconds"], out["page"])


if __name__ == "__main__":
    main()
