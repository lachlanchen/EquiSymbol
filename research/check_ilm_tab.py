"""Offline browser check for both registered prediction models. No network."""

from pathlib import Path
from base64 import b64decode, b64encode
import json
import sys
from tempfile import TemporaryDirectory
from playwright.sync_api import sync_playwright
from radial.stream_folio import Folio
from radial.stream_edges import Edges
from radial import build_next_reader as build
from research.check_pocket_browser import font_photo, sha

JS = r"""async (photo)=>{
 const a=window.ILM;
 const q="When does the ferry leave?",t="The ferry leaves at noon.";
 const text=a.text(t);
 const bytes=Array.from(new TextEncoder().encode(t));
 const p=a.tokens(a.project(text).ids), u=a.tokens(bytes,"utf8");
 const wrap=b=>new Promise((ok,fail)=>{
   const r=new FileReader(); r.onload=()=>ok(r.result.split(",")[1]);r.onerror=fail;r.readAsDataURL(b)
 });
 function check(c){if(!c)throw Error("Reading failed")}
 const code=r=>Array.from(r.code).join();
 const win=a.read(q,text);
 for(const variant of [p,u,t])check(code(a.read(q,variant))===code(win));
 const changed=a.stream(p);
 changed[2].rgba[0]^=1;
 check(a.project(changed)===null&&a.project(text).text===t);
 const mark={width:2,height:1,rgba:Uint8Array.of(10,24,88,0,131,33,200,222),label:"x"};
 const single=a.read("?",[mark]);
 check(single.projection===null&&single.length===1);
 const file=await a.frame(single.glyphs);
 const rerun=await a.image(file);
 check(rerun.route==="frame"&&a.project(rerun.cells)===null);
 check(Array.from(rerun.cells[0].rgba).join()===Array.from(mark.rgba).join());
 const combined=a.stream("A",p,rerun.cells);
 const again=await a.image(await a.frame(combined));
 check(again.cells.length===p.length+2&&a.project(again.cells)===null);
 const source=new Blob([Uint8Array.from(atob(photo),c=>c.charCodeAt(0))],{type:"image/png"});
 const picture=await a.image(source);
 check(picture.cells.length>2);
 const r=a.read("What orbits the Earth?",picture.cells),s=a.address(r.code);
 check(s.start===r.start&&s.length===r.length&&r.projection===null);
 const slots=[9,10,1,0];
 const base=a.inspect(q,text,slots);
 const missing=a.inspect(q,text.map((x,i)=>slots.includes(i)?null:x),slots);
 check(JSON.stringify(base)===JSON.stringify(missing));
 const decoded=a.inspect(q,text,slots,true);
 check(decoded.every((v,j)=>Number.isFinite(v.cosine)&&v.i===slots[j]&&v.predicted.length===64));
 check(decoded.every((x,j)=>x.predicted.every((v,i)=>base[j].predicted[i]===v)));
 const faults=[()=>a.inspect(q,p,[0,0]),()=>a.inspect(q,p,[-1]),()=>a.inspect(q,p,[p.length]),()=>a.read(q,[]),()=>a.stream({...mark,width:3}),()=>a.tokens([-1])];
 for(let f of faults){let fail=false;try{f()}catch{fail=true}check(fail)}
 async function retain(cells,v){return {source:await wrap(await a.frame(cells)),answer:await wrap(await a.frame(v.glyphs)),code:Array.from(v.code),text:v.projection?.text??null}}
 return {checkpoint:a.checkpoint,holes:slots,cosines:decoded.map(x=>x.cosine),rejections:faults.length,cases:[await retain(text,win),await retain(picture.cells,r),await retain([mark],single)]}
}"""


def run(p, entry, pin, folder):
    page = build.HERE / "edition.json"
    data = json.loads(page.read_bytes())
    assert sha(page) == pin and sha(entry) == data["sha256"] and __debug__
    p.set_default_timeout(6500)
    issues = []
    kinds = []
    p.on("pageerror", lambda e: issues.append(str(e)))
    p.on("request", lambda request: kinds.append(request.url.split(":")[0]))
    rows = []
    outputs = {}
    images = {}
    photo = font_photo()

    def note(tag, shot=None):
        p.wait_for_selector("#lens[data-offset]", state="attached")
        assert not p.evaluate("navigator.onLine") and p.locator("#warning").is_hidden() and not issues
        s = p.evaluate("""()=>{
           const $=id=>document.getElementById(id);
           return {width:innerWidth,overflow:document.documentElement.scrollWidth-innerWidth,checkpoint:ILM.checkpoint,
           reader:$('variant').value,offset:Number($('lens').dataset.offset),
           seen:$('lens').dataset.visible==='true',cells:document.querySelectorAll('#pstrip canvas').length,
           selected:$('status').textContent,cosine:$('match').textContent,masked:document.querySelectorAll('#sampleInk .hide').length,
           unmasked:document.querySelectorAll('#sampleInk .disclose').length};
        }""")
        assert s["overflow"] <= 1 and s["checkpoint"] == data["variants"][s["reader"]]["checkpoint"]
        assert (s["unmasked"] > 0) == s["seen"] and (s["masked"] > 0) != s["seen"]
        if shot:
            file = folder / (shot + ".png")
            p.mouse.move(1, 1)
            p.screenshot(path=file, full_page=True, animations="disabled")
            images[file.name] = sha(file)
        rows.append(dict(tag=tag, **s))

    p.goto(entry.resolve().as_uri() + "?lang=zh&sample=river")
    note("default")
    p.click("#see")
    p.wait_for_selector("#lens[data-visible=true]", state="attached")
    note("revealed", "river")
    for name in ("effect", "detached"):
        p.select_option("#variant", name)
        output = p.evaluate(JS, b64encode(photo).decode())
        assert output["checkpoint"] == data["variants"][name]["checkpoint"]
        cases = []
        for v in output.pop("cases"):
            orig = Folio.read(b64decode(v["source"]))
            reply = Folio.read(b64decode(v["answer"]))
            wire = bytes(v["code"])
            edge, errors = Edges.receive(wire)
            assert not any(errors) and edge.subset(orig) == reply and edge.pack() == wire
            cases.append(
                dict(
                    source=orig.fingerprint,
                    answer=reply.fingerprint,
                    cells=len(orig),
                    left=edge.left,
                    length=edge.length,
                    text=v["text"],
                )
            )
        outputs[name] = dict(**output, cases=cases)
        note("model")
        for demo in ["traditional", "orbit", "chinese", "story", "ferry"]:
            p.click("#" + demo)
            note(demo)
    p.click("#language")
    p.select_option("#variant", "effect")
    note("ferry", "ferry")
    p.select_option("#breadth", "4")
    p.evaluate(
        "() => {let s=document.getElementById('offset');s.value=1;s.dispatchEvent(new Event('input'))}"
    )
    p.wait_for_function(
        "document.getElementById('lens').dataset.offset==='0' && document.querySelectorAll('.hide,.disclose').length===4"
    )
    note("manual")
    with p.expect_download() as blob:
        p.click("#numbers")
    path = folder / "vectors.json"
    blob.value.save_as(path)
    vector = json.loads(path.read_bytes())
    assert vector["checkpoint"] == data["variants"]["effect"]["checkpoint"]
    assert [v["i"] for v in vector["rows"]] == list(range(4))
    assert all(len(r[k]) == 64 for r in vector["rows"] for k in ("predicted", "erased", "difference"))
    p.set_viewport_size(dict(width=375, height=859))
    p.click("#orbit")
    p.locator("#pFile").set_input_files(dict(name="orbit.png", buffer=photo, mimeType="image/png"))
    p.wait_for_selector("#pDisplay:not([hidden])")
    p.wait_for_function(
        "document.querySelectorAll('#pstrip canvas').length==="
        + str(outputs["effect"]["cases"][1]["cells"])
    )
    note("camera", "phone")
    p.click("#pstrip button:first-child")
    assert p.locator("#cell").is_visible()
    p.keyboard.press("Escape")
    assert not issues and set(kinds) <= {"file", "blob"} and kinds.count("file") == 1
    return dict(
        page=sha(entry),
        edition=pin,
        script=sha(Path(__file__)),
        tests=rows,
        photo=sha(photo),
        api=outputs,
        downloads=sha(path),
        navigation=kinds,
        images=images,
    )


def main(pin):
    folder = Path(".local/stream-v1/jepa")
    with TemporaryDirectory(dir=folder, prefix="tab-") as work, sync_playwright() as w:
        browser = w.chromium.launch(headless=True, args=["--disable-gpu", "--disable-dev-shm-usage"])
        try:
            p = browser.new_page(offline=True, viewport=dict(width=1332, height=911))
            try:
                doc = dict(browser=browser.version, **run(p, Path("docs/ilm.html"), pin, Path(work)))
            except BaseException:
                p.screenshot(path=folder / "failure.png", full_page=True)
                print(p.locator("#warning").text_content())
                raise
            output = folder / "screens"
            output.mkdir(exist_ok=True)
            for name in doc["images"]:
                path = Path(work) / name
                (output / name).write_bytes(path.read_bytes())
            receipt = output / "tab.json"
            receipt.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
            print(sha(receipt), len(doc["tests"]), doc["images"])
        finally:
            browser.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
