"""Compare a standalone HTML writer with CPU and the untouched GPU ledger.

No target translations. Only digest and decision information leaves the
private replay directory. One thread, no accelerator, one offline browser.
"""

from __future__ import annotations
import base64
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
from playwright.sync_api import sync_playwright
import torch

from radial import build_web_pen as web, stream_written_log as record, stream_written_page as native
from radial.ilm.tokens import vocabulary
from research.glyph_law.student import emit
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write

PUB = emit.engine.PUBLIC / "browser"
LOCAL = emit.engine.LOCAL / "browser"
SOURCE = LOCAL / "candidate"
ART = SOURCE / "writer.html"
ARM = "guided"
TASK = emit.EXTRA
PRESS = "2574d54b0a5946441cec9dad48dfb5c1c9f460efe4a336cdd9d83635c378d422"
VOCAB = ("draw", "lift", "halt", "find", "break")
CAP = 192


def request_list(arm_pin, freeze):
    reg, reports = emit.check(TASK, freeze)
    registry = emit.reserve.verify(emit.engine.PANEL)
    assert registry["counts"] == dict(opus=112, flores=112)
    assert reports[ARM]["release"] == arm_pin
    answers = load_rows(emit.raw(TASK, ARM, TASK), reports[ARM]["outputs"][TASK]["file"])
    requests = []
    for i, (case, response) in enumerate(zip(reg[TASK], answers, strict=True)):
        assert case["id"] == response["id"]
        if i % 224 >= 16:
            continue
        corpus = ("opus", "flores")[i // 224]
        language = ("en", "zh")[i % 2]
        assert case["prompt"].split("\n", 1)[0] == (
            "Translate into English." if language == "en" else "请翻译成中文。"
        )
        item = emit.external.page(case)
        answer = record.read(item.page, response["reply"])
        requests.append((i, corpus, language, case, item.page, answer))
    assert len(requests) == 32 and len(set(p[3]["id"] for p in requests)) == 32
    return requests


def mark(w, h, pixels):
    if len(pixels) != 4 * w * h:
        raise ValueError("Invalid RGBA payload")
    return [w, h, sha256(pixels).hexdigest()]


def physical(answer):
    stream = []
    it = iter(answer.cells.cells)
    for e in answer.decisions.events:
        present = []
        for _ in range(e.size):
            g = next(it)
            present.append(mark(g.width, g.height, g.rgba))
        stream.append(dict(action=VOCAB[e.verb], begin=e.begin, end=e.end, cells=present))
    assert next(it, None) is None
    return dict(stop=answer.stop, events=stream)


def compare(reference, other):
    es = reference["events"]
    fs = other["events"]
    shared = 0
    for a, b in zip(es, fs):
        if a != b:
            break
        shared += 1
    why = None
    if shared < len(es) or shared < len(fs):
        if shared >= min(len(es), len(fs)):
            why = "length"
        else:
            a, b = es[shared], fs[shared]
            why = next(key for key in ("action", "begin", "end", "cells") if a[key] != b[key])
    elif reference["stop"] != other["stop"]:
        why = "stop"
    return dict(exact=why is None, common=shared, steps=len(es), received=len(fs), cause=why)


def decode(encoded):
    return base64.b64decode(encoded, validate=True)


def output(result):
    stream = []
    for e in result["events"]:
        cells = [mark(w, h, decode(b)) for w, h, b in e["cells"]]
        assert e["action"] in VOCAB
        stream.append(dict(action=e["action"], begin=e["begin"], end=e["end"], cells=cells))
    return dict(stop=result["stop"], events=stream)


def observe(result, writer, page):
    true, roles = native.observe(writer.camera, [page], "cpu")
    n = len(page.positions)
    measured = np.frombuffer(decode(result["pixels"]), "<f4").reshape(n, 384)
    expected = true[0, :n].numpy()
    assert list(roles[0, :n].numpy()) == result["roles"]
    assert np.isfinite(measured).all()
    return dict(
        coarse=int(np.count_nonzero(measured[:, 128:] != expected[:, 128:])),
        diff=int(np.count_nonzero(measured[:, :128] != expected[:, :128])),
        max_abs=float(np.max(np.abs(measured[:, :128] - expected[:, :128]))),
        count=n * 128,
    )


JS = r"""async ({prompt,history=[],maximum=192,source=null,measure=true})=>{
  const w=window.EquiSymbolWriter;
  const start=performance.now();
  const q=await w.prepare(prompt);
  const src=source===null?null:await w.prepare(source);
  const r=await w.write(q,{source:src,maximum,inspect:measure,history});
  const elapsed=performance.now()-start;
  const b64=bytes=>{
    let out="";
    for(let k=0;k<bytes.length;k+=8192)out+=String.fromCharCode(...bytes.subarray(k,k+8192));
    return btoa(out);
  };
  const tile=g=>[g.width,g.height,b64(g.rgba)];
  const events=r.events.map(e=>({action:e.action,begin:e.begin??null,end:e.end??null,
                          cells:e.cells.map(tile),logits:e.logits}));
  const p=r.probe;
  return {events,stop:r.stop,question:q.map(tile),source:src?.map(tile)??null,
          views:r.cache, ms:{...r.ms,elapsed},
          roles:p?Array.from(p.roles):[], pixels:p?b64(new Uint8Array(p.pixels.buffer)):null};
}"""


def draw_compare(offline, writer, request):
    index, corpus, language, case, page, gpu = request
    prompt = case["prompt"]
    start = perf_counter()
    cpu = writer.write(page, maximum=CAP, width=4096, cache=True)
    native_ms = (perf_counter() - start) * 1000
    browser = offline.evaluate(JS, dict(prompt=prompt, maximum=CAP))
    actual = [mark(w, h, decode(raw)) for w, h, raw in browser["question"]]
    expected = [mark(g.width, g.height, g.rgba) for g in page.cells.cells]
    assert actual == expected and browser["source"] is None
    displayed = output(browser)
    row = dict(
        index=index,
        id=case["id"],
        corpus=corpus,
        language=language,
        cpu=compare(physical(cpu), displayed),
        gpu=compare(physical(gpu), displayed),
        observations=observe(browser, writer, page),
        ms=browser["ms"],
        cpu_ms=native_ms,
        stop=displayed["stop"],
        counts=dict(Counter(e["action"] for e in displayed["events"])),
        cache=browser["views"],
    )
    detail = browser.copy()
    detail.pop("pixels")
    return row, dict(row=row, browser=detail, cpu=record.write(page, cpu), gpu=record.write(page, gpu))


def totals(rows, key):
    cases = [r[key] for r in rows]
    first = next((r for r in rows if not r[key]["exact"]), None)
    return dict(
        samples=len(cases),
        exact=sum(c["exact"] for c in cases),
        shared_prefix=sum(c["common"] for c in cases),
        events=sum(c["steps"] for c in cases),
        output_events=sum(c["received"] for c in cases),
        first_difference=None if first is None else dict(index=first["index"], **first[key]),
        reasons=dict(Counter(c["cause"] for c in cases if c["cause"] is not None)),
    )


def fresh(browser, html, width=1280, height=900, lang="en"):
    errors = []
    events = []
    page = browser.new_page(viewport={"width": width, "height": height}, offline=True)
    page.set_default_timeout(45_000)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: events.append(r.url) if r.url.startswith(("http:", "https:")) else None)
    url = html.resolve().as_uri() + "?lang=" + lang
    begin = perf_counter()
    page.goto(url)
    loaded = page.evaluate("async () => window.EquiSymbolWriter.restore()")
    loaded["navigation_ms"] = (perf_counter() - begin) * 1000
    return page, errors, events, loaded


ROUTES = r"""async ({prompt,ids,strip})=>{
 const writer=window.EquiSymbolWriter;
 const check=(b,msg)=>{if(!b)throw Error(msg)};
 const same=(a,b)=>a.length===b.length&&a.every((x,i)=>x===b[i]);
 const eq=(a,b)=>a&&b&&a.width===b.width&&a.height===b.height&&same(a.rgba,b.rgba);
 const equal=(a,b)=>a.length===b.length&&a.every((x,i)=>eq(x,b[i]));
 const anon=g=>({width:g.width,height:g.height,rgba:g.rgba.slice()});
 const eqReply=(a,b)=>a.stop===b.stop&&a.events.length===b.events.length&&a.events.every(
  (e,i)=>{const d=b.events[i];return e.action===d.action&&e.begin===d.begin&&e.end===d.end&&
     equal(e.cells,d.cells)&&same(e.logits,d.logits)});
 const question=await writer.prepare(prompt);
 const tokens=await writer.prepare({tokens:ids});
 const original=question.map(anon);
 const frame=await writer.cut(await writer.save(original));
 check(equal(question,tokens)&&equal(question,frame.cells)&&frame.route==="frame","Ink identity");
 const once=await writer.write(prompt,{maximum:32,inspect:true});
 for(const view of [{tokens:ids},original,frame.cells]){
   const other=await writer.write(view,{maximum:32,inspect:true});
   check(eqReply(once,other)&&same(once.probe.pixels,other.probe.pixels)&&
         same(once.probe.roles,other.probe.roles),"Reroute mismatch");
 }
 const open=Uint8Array.from(atob(strip),s=>s.charCodeAt(0));
 const raw=await writer.cut(new Blob([open],{type:"image/png"}));
 const [alien]=await writer.cut(new Blob([open],{type:"image/png"}),"mark").then(r=>r.cells);
 const unknown=(await writer.read({events:[{cells:[alien]}]})).cells[0];
 check(unknown.reason==="unknown","Unseen image had an exact name");
 const novel=await writer.prepare([alien],raw.cells);
 const withSource=await writer.write(question,{source:novel,maximum:8,inspect:true});
 check(withSource.probe.roles.length===question.length+novel.length+6,"Hidden dimensions");
 const offset=question.length+4;
 const view=withSource.probe.pixels.slice(offset*384,(offset+1)*384);
 check(view.length===384&&view.some(x=>x!==0),"Invisible source");
 const a=await writer.write(original,{history:[{action:"ink",cells:[original[0]]}],maximum:8,inspect:true});
 const b=await writer.write(original,{history:[{action:"ink",cells:[alien]}],maximum:8,inspect:true});
 check(!same(a.probe.states[0],b.probe.states[0]),"Edited prefix ignored");
 const measure=(a,b)=>Math.max(...a.map((x,j)=>Math.abs(x-b[j])));
 const delta=measure(a.events[0].logits,b.events[0].logits);
 check(delta>0,"Hidden change did not reach actions");
 let continuation=null;
 const first=once.events.findIndex(e=>e.cells.length);
 if(first>=0&&first+1<once.events.length){
  const held=once.events.slice(0,first+1);
  const suffix=await writer.write(original,{history:held,maximum:32-held.length});
  continuation=eqReply({...once,events:once.events.slice(first+1)},suffix);
  check(continuation,"Continuation mismatch");
 }
 const stopped=writer.write(original,{maximum:256}).then(()=>false,e=>e.name==="AbortError");
 writer.cancel();
 check(await stopped,"Expected a cancellation");
 const again=await writer.restore();
 const replay=await writer.write(original,{maximum:32});
 check(eqReply(once,replay),"Recovery after cancellation");
 return {cells:question.length,views:4,steps:once.events.length,stop:once.stop,bit_exact:true,
    identical_prefix_reentry:continuation,context:novel.length,source_stop:withSource.stop,
    source_steps:withSource.events.length,cut:{count:raw.cells.length,route:raw.route,lines:raw.lines},
    arbitrary_image:[alien.width,alien.height],label:unknown.reason,edit_logit_difference:delta,
    maximum_state_difference:measure(a.probe.states[0],b.probe.states[0]),
    aborted:true,recovered:true,sha256:again.sha256};
}"""


def source_strip(dest):
    """Print an ordinary line, without cell borders, frame metadata or text chunks."""
    from PIL import Image, ImageDraw, ImageFont

    path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font = ImageFont.truetype(str(path), 38, index=3)
    img = Image.new("L", (238, 58), 255)
    d = ImageDraw.Draw(img)
    for i, k in enumerate("江河山水"):
        d.text((35 + 56 * i, 27), k, fill=0, font=font, anchor="mm")
    img.save(dest)
    return dict(font=sha(path), size=38, ink=sha(dest), expected=4)


def routes(offline, dest):
    prompt = "Translate into English.\n这是一张图片。"
    info = source_strip(dest)
    res = offline.evaluate(
        ROUTES,
        dict(
            prompt=prompt,
            ids=vocabulary().encode(prompt),
            strip=base64.b64encode(dest.read_bytes()).decode(),
        ),
    )
    return dict(original=info, results=res)


def finish_tab(page, errors, network):
    page.close()
    if network or errors:
        raise RuntimeError((network, errors))


READ_CANVAS = r"""els=>els.map(el=>{
 const {width,height}=el;
 const a=el.getContext("2d").getImageData(0,0,width,height).data;
 return [width,height,btoa(Array.from(a,v=>String.fromCharCode(v)).join(""))];
})"""

LABELS = dict(
    en=dict(eos="Ended", limit="Step limit", width="Width limit"),
    zh=dict(eos="主动结束", limit="达到步数上限", width="达到宽度上限"),
)


def screenshot(page, path):
    page.evaluate("window.scrollTo(0,0)")
    layout = page.evaluate("()=>[document.documentElement.scrollWidth,window.innerWidth]")
    assert layout[0] == layout[1], layout
    page.screenshot(path=path, full_page=True, animations="disabled")
    return sha(path)


def complete(page):
    page.locator("#stop:not(:empty), #warning:not(:empty)").first.wait_for(state="attached")
    if issue := page.locator("#warning").text_content():
        raise RuntimeError(issue)
    return page.locator("#stop").text_content()


def ui(browser, folder, width, height, lang, html=ART):
    page, problems, network, stats = fresh(browser, html, width, height, lang)
    calls = {}
    shots = {}
    modified = False
    for k in ("picture", "passage", "sum"):
        page.click(f'[data-sample="{k}"]')
        prompt, source = [page.input_value("#" + s) for s in ("q", "source")]
        page.select_option("#limit", "192")
        began = perf_counter()
        page.click("#run")
        stop = complete(page)
        elapsed = (perf_counter() - began) * 1000
        api = page.evaluate(JS, dict(prompt=prompt, source=source or None, measure=False))
        actual = output(api)
        expected = [c for e in actual["events"] for c in e["cells"]]
        assert LABELS[lang][actual["stop"]] == stop
        observed = page.locator("#events canvas").evaluate_all(READ_CANVAS)
        assert expected == [mark(w, h, decode(x)) for w, h, x in observed]
        original = dict(
            prompt=prompt,
            source=source or None,
            steps=len(actual["events"]),
            cells=len(expected),
            stop=actual["stop"],
            elapsed_ms=elapsed,
            physical=actual["events"],
        )
        if expected:
            assert not page.locator("#codes").is_visible()
            page.click("#reveal")
            page.locator("#codes:not([hidden])").wait_for(state="attached")
            original["display"] = page.locator("#words").text_content()
        else:
            original["display"] = None
        file = folder / f"{lang}-{k}.png"
        shots[file.name] = screenshot(page, file)
        calls[k] = original
        if expected and not modified:
            page.locator("#events button").first.click()
            page.fill("#replace", "火")
            page.click("#continue")
            held = page.locator("#events .held.ink")
            held.first.wait_for(state="visible")
            complete(page)
            raw = held.first.locator("canvas").evaluate_all(READ_CANVAS)
            edited = page.evaluate("""async () => {
              const [g]=await window.EquiSymbolWriter.prepare("火");
              return [[g.width,g.height,btoa(Array.from(g.rgba,b=>String.fromCharCode(b)).join(""))]];
            }""")
            assert raw == edited
            modified = True
            f = folder / f"{lang}-edit.png"
            shots[f.name] = screenshot(page, f)
    finish_tab(page, problems, network)
    return dict(
        view=[width, height], loaded=stats, requests=0, calls=calls, shots=shots, edited=modified
    )


def package(arm_pin, decision_pin):
    path = emit.engine.PUBLIC / "decision.json"
    if not __debug__ or not decision_pin or not arm_pin or sha(path) != decision_pin:
        raise ValueError("Finish the student comparison before the browser replay")
    decision = read(path)
    assert decision["training"][ARM]["sha256"] == arm_pin
    assert sha(PUB / "protocol.md") == web.PROTOCOL and sha(PUB / "press.json") == PRESS
    data, card = web.build(arm_pin)
    assert card["model"]["sha256"] == decision["training"][ARM]["source"]
    if SOURCE.exists():
        assert sha(ART) == card["html_sha256"] and read(SOURCE / "browser.json") == card
    else:
        SOURCE.mkdir(parents=True)
        ART.write_bytes(data)
        write(SOURCE / "browser.json", card)
    return card


def cpu_description():
    rows = Path("/proc/cpuinfo").read_text().splitlines()
    return next(row.split(":")[1].strip() for row in rows if row.startswith("model name"))


def summary(rows):
    assert [r["index"] for r in rows] == list(range(16)) + list(range(224, 240))
    assert all(r["language"] == ("en", "zh")[i % 2] for i, r in enumerate(rows))
    views = [r["observations"] for r in rows]
    cameras = dict(
        coarse=sum(v["coarse"] for v in views),
        detail=sum(v["diff"] for v in views),
        maximum=max(v["max_abs"] for v in views),
        measurements=sum(v["count"] for v in views),
    )
    return dict(
        cpu=totals(rows, "cpu"),
        gpu=totals(rows, "gpu"),
        camera=cameras,
        first_browser_ms=rows[0]["ms"],
        first_cpu_ms=rows[0]["cpu_ms"],
        following_cpu_median=median(r["cpu_ms"] for r in rows[1:]),
        following_browser_median={k: median(r["ms"][k] for r in rows[1:]) for k in rows[0]["ms"]},
        stops=dict(Counter(r["stop"] for r in rows)),
        groups={
            f"{corpus}-{lang}": {
                k: totals([r for r in rows if (r["language"], r["corpus"]) == (lang, corpus)], k)
                for k in ("cpu", "gpu")
            }
            for corpus in ("opus", "flores")
            for lang in ("en", "zh")
        },
    )


def complete_views(facts, checks, screens):
    for s in screens.values():
        if s["requests"] != 0 or not s["edited"] or len(s["calls"]) != 3:
            return False
    p = checks["results"]
    return bool(
        facts["cpu"]["exact"] >= 30
        and facts["camera"]["coarse"] == 0
        and p["bit_exact"]
        and p["edit_logit_difference"] > 0
        and p["label"] == "unknown"
        and p["aborted"]
        and p["recovered"]
        and p["cut"]["count"] == checks["original"]["expected"]
        and p["cut"]["route"] == "lines"
    )


def run(arm_pin, freeze, decision):
    start = perf_counter()
    torch.set_num_threads(1)
    bounds = emit.src.bounds(8, False)
    assert CAP == emit.external.registry.CAP
    result = PUB / "result.json"
    if result.exists():
        raise FileExistsError(result)
    card = package(arm_pin, decision)
    sources = request_list(arm_pin, freeze)
    writer = web.small_pen.SmallPen(ARM, arm_pin).writer
    review = SOURCE / "screens"
    review.mkdir(parents=True, exist_ok=True)
    rows, records = [], []
    args = ["--disable-gpu", "--disable-background-networking"]
    with sync_playwright() as play:
        browser = play.chromium.launch(headless=True, args=args)
        try:
            page, errors, traffic, boot = fresh(browser, ART)
            version = browser.version
            assert boot["sha256"] == card["binary"]["sha256"]
            for req in sources:
                row, detail = draw_compare(page, writer, req)
                rows.append(row)
                records.append(detail)
                print(
                    row["index"],
                    row["stop"],
                    row["cpu"]["common"],
                    row["gpu"]["common"],
                    row["cpu"]["exact"],
                    row["gpu"]["exact"],
                    flush=True,
                )
            checks = routes(page, review / "raw.png")
            finish_tab(page, errors, traffic)
            screens = {
                lang: ui(browser, review, w, h, lang)
                for w, h, lang in [(1344, 912, "en"), (390, 844, "zh")]
            }
            assert all(s["loaded"]["sha256"] == boot["sha256"] for s in screens.values())
            assert checks["results"]["sha256"] == boot["sha256"]
        finally:
            browser.close()
    facts = summary(rows)
    for k in screens["en"]["calls"]:
        a, b = (s["calls"][k] for s in screens.values())
        assert a["physical"] == b["physical"] and a["stop"] == b["stop"]
    private = SOURCE / "comparison.jsonl.gz"
    if not private.exists():
        signature = save_rows(private, records)
    else:
        signature = sha(private)
        for old, replayed in zip(load_rows(private, signature), records, strict=True):
            for key in ("cpu", "gpu"):
                assert old[key] == replayed[key]
            assert output(old["browser"]) == output(replayed["browser"])
    assert sha(ART) == card["html_sha256"]
    cost = emit.src.receipt(bounds, start)
    assert cost["seconds"] <= 3600 and cost["swap_bytes"] == 0
    status = complete_views(facts, checks, screens)
    write(
        result,
        dict(
            code=sha(__file__),
            protocol=web.PROTOCOL,
            press=PRESS,
            training=arm_pin,
            freeze=freeze,
            decision=decision,
            raw_archive=signature,
            package=card,
            threads=1,
            hardware=cpu_description(),
            chromium=version,
            options=args,
            network_requests=0,
            boot=boot,
            rows=rows,
            summary=facts,
            routes=checks,
            layouts=screens,
            research_demo=status,
            cost=cost,
        ),
    )
    print("terminal", sha(result), facts["cpu"]["exact"], facts["gpu"]["exact"], status, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
