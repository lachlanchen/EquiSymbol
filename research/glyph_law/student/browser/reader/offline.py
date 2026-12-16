"""Exercise the automatic reader, a typed question with a source, and cancellation."""

from __future__ import annotations
from research.glyph_law.student.browser import verification as web
from research.glyph_law.student.browser.reader import sheets

WAIT = """()=>document.querySelector('#scanViews summary')!==null &&
   document.querySelectorAll('#incoming canvas').length>0 && !document.querySelector('#run').classList.contains("interrupt")"""


def read_view(page):
    page.wait_for_function(WAIT)
    assert not page.locator("#warning").is_visible()
    return [
        web.mark(w, h, web.decode(b))
        for w, h, b in page.locator("#incoming canvas").evaluate_all(web.READ_CANVAS)
    ]


ACTION = r"""async page=>{
 const w=window.EquiSymbolWriter;
 const image=document.querySelector("#question-file").files[0];
 const bytes=a=>{let s="";for(let j=0;j<a.length;j+=8192)s+=String.fromCharCode(...a.subarray(j,j+8192));return btoa(s)};
 if(page!==image.name) throw Error("Unexpected image");
 const data=await w.scan(image);
 const tile=g=>[g.width,g.height,bytes(g.rgba)];
 const a=await w.write(data.cells,{maximum:192});
 const reply={stop:a.stop,events:a.events.map(e=>({action:e.action,begin:e.begin??null,end:e.end??null,cells:e.cells.map(tile)}))};
 const history=a.events.slice(0,Math.min(3,a.events.length)).filter(e=>e.action!=="halt");
 let draft=false;
 if(history.length) {
   const blob=await w.saveDraft({question:data.cells,history});
   const loaded=await w.openDraft(blob);
   draft=JSON.stringify(data.cells.map(tile))===JSON.stringify(loaded.question.map(tile)) &&
     history.length===loaded.history.length &&
     history.every((h,i)=>h.action===loaded.history[i].action&&
       JSON.stringify(h.cells.map(tile))===JSON.stringify(loaded.history[i].cells.map(tile)));
 }
 const framed=await w.scan(await w.save(data.cells));
 if(framed.route!=="frame"||JSON.stringify(framed.cells.map(tile))!==JSON.stringify(data.cells.map(tile)))
    throw Error("Frame mismatch");
 return {reply,raw:data.cells.map(tile),draft,steps:history.length,frame:framed.cells.length};
}"""

CANCEL = r"""async()=>{
 const w=window.EquiSymbolWriter;
 const image=document.querySelector("#question-file").files[0];
 const first=await w.restore();
 const pending=w.scan(image);
 w.cancel();
 let name="";
 try {await pending}catch(e){name=e.name}
 if(name!=="AbortError") throw Error("A stale image survived cancellation");
 const next=await w.restore();
 const scan=await w.scan(image);
 if (first.sha256!==next.sha256 || !scan.hits.length)throw Error("Could not restore");
 return {cancelled:true,restored:true,n:scan.cells.length};
}"""


def review(browser, html, folder, width, height, lang, key):
    page, errors, network, boot = web.fresh(browser, html, width, height, lang)
    page.click('[data-tab="page"]')
    page.click(f'[data-scan-file="{key}"]')
    first = read_view(page)
    original = next(g for name, g in sheets.pictures() if name == key)
    supplied = page.evaluate(
        """async()=>Array.from(new Uint8Array(await document.querySelector('#question-file').files[0].arrayBuffer()))"""
    )
    assert bytes(supplied) == original
    page.locator(".scanSheet canvas").click()
    slider = page.locator(".scanReport input")
    assert int(slider.input_value()) > 1
    label = page.locator(".scanPairs span").inner_text()
    slider.fill("3")
    assert label != page.locator(".scanPairs span").inner_text()
    page.click("#run")
    stop = web.complete(page)
    image = key + ".png"
    action = page.evaluate(ACTION, image)
    assert first == [web.mark(w, h, web.decode(b)) for w, h, b in action["raw"]]
    answer = web.output(action["reply"])
    assert stop == web.LABELS[lang][answer["stop"]]
    held = [m for e in answer["events"] for m in e["cells"]]
    visible = page.locator("#events canvas").evaluate_all(web.READ_CANVAS)
    assert held == [web.mark(w, h, web.decode(b)) for w, h, b in visible]
    shot = web.screenshot(page, folder / f"{lang}-scan.png")
    for value in ("flat", "cuts"):
        page.select_option("#scanMode", value)
        captured = read_view(page)
        if value == "flat":
            assert len(captured) + 1 == len(first)
        if value == "cuts":
            assert len(captured) == len(first) and captured != first
    page.select_option("#scanMode", "geometry")
    page.locator("#scanViews p").wait_for(state="visible")
    page.check("#whole")
    page.wait_for_function(
        "()=>document.querySelectorAll('#incoming canvas').length===1 && document.querySelector('#scanControls').hidden"
    )
    page.uncheck("#whole")
    page.select_option("#scanMode", "lines")
    assert read_view(page) == first
    restored = page.evaluate(CANCEL)
    assert restored["n"] == len(first)
    page.click('[data-tab="text"]')
    page.fill("#q", "Read")
    page.set_input_files("#source-file", dict(name=image, mimeType="image/png", buffer=original))
    other = read_view(page)
    assert len(other) == len(first) + 4 and other[4:] == first
    page.click("#language")
    assert page.locator("#scanMode").input_value() == "lines"
    web.finish_tab(page, errors, network)
    return dict(
        key=key,
        page=web.sha(sheets.HOME / ("line_" + image)),
        boot=boot,
        view=[width, height],
        cells=len(first),
        restored=restored,
        raw=answer,
        draft_steps=action["steps"],
        draft=action["draft"],
        frame=action["frame"],
        shot=shot,
        network=0,
        typed_source=True,
    )


def check_layouts(browser, html, folder):
    folder.mkdir(parents=True, exist_ok=False)
    samples = {}
    for w, h, lang, key in [(1280, 920, "en", "hill"), (390, 844, "zh", "noon")]:
        samples[lang] = dict(
            scan=review(browser, html, folder, w, h, lang, key),
            original=web.ui(browser, folder, w, h, lang, html=html),
        )
    return samples
