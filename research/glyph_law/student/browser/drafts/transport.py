"""Round-trip anonymous drafts and replay each native suffix, offline."""

from collections import Counter
from itertools import zip_longest
from pathlib import Path
import base64
from hashlib import sha256
import json
import sys
from time import perf_counter

from playwright.sync_api import sync_playwright
import torch

from equisymbol.draft import Draft, Glyph, Folio, History
from research.glyph_law.student.browser import verification as v

PUBLIC = v.PUB / "drafts"
LOCAL = v.LOCAL / "drafts"
PIN = "66ea902a853f4655c17276548d149333ee77db60d3f7ea9a253c47e6891d11d0"
N = 4
CAP = 16

# original is the in-memory reference and never passes through the PNG reader.
# No camera state or model cache survives the call to write().
TRANSFER = r"""async ({original,png})=>{
 const api=window.EquiSymbolWriter;
 const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
 const b64=a=>{let out="";for(let i=0;i<a.length;i+=16384)out+=String.fromCharCode(...a.subarray(i,i+16384));return btoa(out)};
 const pack=async b=>b64(new Uint8Array(await b.arrayBuffer()));
 const unpack=s=>api.openDraft(new Blob([bytes(s)],{type:"image/png"}));
 const send=g=>[g.width,g.height,b64(g.rgba)];
 const recv=([width,height,b])=>({width,height,rgba:bytes(b)});
 const encode=d=>({
   question:d.question.map(send),source:d.source?.map(send)??null,
   history:d.history.map(e=>({action:e.action,cells:e.cells.map(send)}))});
 const raw={
   question:original.question.map(recv),source:original.source?.map(recv)??null,
   history:original.history.map(e=>({action:e.action,cells:e.cells.map(recv)}))};
 async function suffix(x){
  await api.clear();
  const r=await api.write(x.question,{source:x.source,history:x.history,maximum:16});
  return {events:r.events.map(e=>({action:e.action,begin:e.begin??null,end:e.end??null,
                             cells:e.cells.map(send),logits:e.logits})),stop:r.stop};
 }
 const old=await suffix(raw);
 const received=await unpack(png);
 const packed=await pack(await api.saveDraft(received));
 const fresh=await suffix(received);
 return {old,fresh,received:encode(received),packed};
}"""

ENCODE = r"""async original=>{
 const api=window.EquiSymbolWriter;
 const unpack=([width,height,b])=>({width,height,rgba:Uint8Array.from(atob(b),c=>c.charCodeAt(0))});
 const out=await api.saveDraft({question:original.question.map(unpack),
   source:original.source?.map(unpack)??null,
   history:original.history.map(e=>({action:e.action,cells:e.cells.map(unpack)}))});
 let b=new Uint8Array(await out.arrayBuffer()),s="";
 for(let i=0;i<b.length;i+=16384)s+=String.fromCharCode(...b.subarray(i,i+16384));
 return btoa(s);
}"""


def encode(raw):
    return base64.b64encode(raw).decode("ascii")


def pin(x):
    return sha256(
        json.dumps(x, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def glyph(g):
    return [g.width, g.height, encode(g.rgba)]


def wire(x):
    blocks = []
    at = 0
    for key in x.history.events:
        n = key if isinstance(key, int) else int(key == "stamp")
        action = {"stamp": "draw", "lookup": "find", "field": "break"}.get(key, "ink")
        blocks.append(dict(action=action, cells=list(map(glyph, x.history.visual.cells[at : at + n]))))
        at += n
    assert at == len(x.history.visual)
    return dict(
        question=list(map(glyph, x.question.cells)),
        source=None if x.source is None else list(map(glyph, x.source.cells)),
        history=blocks,
    )


def prefixes(page, item):
    cpu = v.record.read(page, item["cpu"])
    assert v.record.write(page, cpu) == item["cpu"]
    data = item["browser"]
    assert [glyph(g) for g in page.cells.cells] == data["question"] and data["source"] is None
    cells = page.cells
    h = History(cpu.cells, tuple(v.native.boundary(cpu.parts)["events"]))
    yield "python", Draft(cells, None, h.through(min(N, len(h.events))))
    groups = []
    tiles = []
    for i, e in enumerate(data["events"]):
        name = e["action"]
        series = [Glyph(w, h, v.decode(b)) for w, h, b in e["cells"]]
        if name == "halt":
            assert not series and i == len(data["events"]) - 1
            break
        if name == "lift":
            assert tuple(series) == page.positions[e["begin"] : e["end"] + 1] and series
            groups.append(len(series))
        else:
            groups.append({"draw": "stamp", "find": "lookup", "break": "field"}[name])
            assert len(series) == int(name == "draw")
        tiles.extend(series)
    hist = History(Folio(tuple(tiles)), tuple(groups))
    yield "browser", Draft(cells, None, hist.through(min(N, len(hist.events))))


def native(writer, x):
    src = v.native.Page.query(x.question, passage=x.source)
    prefix = v.native.reenter(x.history.visual, x.history.boundaries)
    ans = writer.write(src, prefix=prefix, maximum=CAP, width=4096, cache=True)
    return v.physical(ans), v.record.write(src, ans)


def transfer(view, writer, name, x):
    before = wire(x)
    clock = perf_counter()
    native_before, pre = native(writer, x)
    if name == "browser":
        raw = v.decode(view.evaluate(ENCODE, before))
        m = Draft.load(raw)
        outward = m.png()
    else:
        raw = outward = x.png()
        m = Draft.load(raw)
    js = view.evaluate(TRANSFER, dict(original=before, png=encode(outward)))
    end = v.decode(js["packed"])
    y = Draft.load(end)
    native_after, post = native(writer, y)
    old = v.output(js["old"])
    new = v.output(js["fresh"])
    detail = dict(
        origin=name,
        reference=before,
        python=dict(before=pre, after=post),
        browser=js,
        input_png=encode(raw),
        to_browser=encode(outward),
    )
    comp = v.compare(native_before, old)
    different = [
        dict(position=i, python=pin(a), browser=pin(b))
        for i, (a, b) in enumerate(zip_longest(native_before["events"], old["events"]))
        if a != b
    ]
    observations = dict(
        origin=name,
        steps=len(x.history.events),
        cells=len(x.history.visual),
        roles=x.history.events,
        question=x.question.fingerprint,
        input=sha256(raw).hexdigest(),
        outward=sha256(outward).hexdigest(),
        returned=sha256(end).hexdigest(),
        same_input=(x == m == y and before == js["received"] == wire(y)),
        same_browser=old == new and js["old"] == js["fresh"],
        same_python=native_before == native_after and pre == post,
        native=pin(native_before),
        web=pin(old),
        cost=perf_counter() - clock,
        cross=comp,
        stop=[native_before["stop"], old["stop"]],
        different=different,
    )
    return observations, detail


def invented():
    camera = Glyph(5, 1, bytes(range(19)) + bytes([255]))
    empty = Glyph(2, 1, bytes([24, 44, 124, 0, 55, 122, 33, 173]))
    mark = v.native.square(bytes(range(256)))
    q, source = Folio((camera, empty)), Folio((empty, mark))
    past = History(Folio((mark, empty, mark, camera, camera, empty)), ("stamp", "lookup", 3, "field", 2))
    return Draft(q, source, past)


def capture(tab, path):
    with tab.expect_download() as pending:
        tab.click("#save-draft")
    pending.value.save_as(path)
    return Draft.load(path.read_bytes())


def upload(tab, path, count):
    tab.click("#reset")
    tab.click("[data-tab=draft]")
    tab.set_input_files("#draft-file", path)
    tab.locator("#save-draft:enabled").wait_for()
    assert tab.input_value("#through") == str(count)
    assert tab.locator("#warning").is_hidden()
    assert tab.evaluate("document.documentElement.scrollWidth<=innerWidth")


def surface(locator):
    return [Glyph(w, h, v.decode(data)) for w, h, data in locator.evaluate_all(v.READ_CANVAS)]


def ui(browser, path, html=v.ART):
    tab, errors, traffic, _ = v.fresh(browser, html, width=390, height=844, lang="zh")
    answers = {}
    path.mkdir(parents=True, exist_ok=True)
    tab.select_option("#limit", "32")
    for k in ("picture", "passage", "sum"):
        tab.click("[data-tab=text]")
        tab.click('[data-sample="' + k + '"]')
        tab.click("#run")
        v.complete(tab)
        strip = tab.locator("#events canvas")
        original = surface(strip)
        output = path / (k + ".png")
        visual = capture(tab, output)
        assert original == list(visual.history.visual.cells)
        complete = len(visual.history.events)
        prior_marks = visual.history.visual.cells
        assert (k == "passage") == bool(visual.source)
        prior_inputs = surface(tab.locator("#incoming canvas"))
        assert prior_inputs == list(visual.question.cells) + (
            [] if not visual.source else list(visual.source.cells)
        )
        upload(tab, output, complete)
        assert surface(strip) == original
        assert prior_inputs == surface(tab.locator("#incoming canvas"))
        restored = capture(tab, path / (k + "-returned.png"))
        assert restored == visual
        entry = dict(
            image=v.sha(output),
            events=complete,
            marks=len(original),
            question=visual.question.fingerprint,
            source=None if not visual.source else visual.source.fingerprint,
            restored=restored == visual,
        )
        if original:
            step = int(tab.locator("#events button").first.get_attribute("data-index")) + 1
            tab.locator("#events button").first.click()
            expected = tab.evaluate("""async () => {const api=window.EquiSymbolWriter;
              const [x]=await api.prepare("火");
              return [x.width,x.height,btoa(Array.from(x.rgba,v=>String.fromCharCode(v)).join(""))];}""")
            w, h, rgba = expected
            edited = Glyph(w, h, v.decode(rgba))
            tab.fill("#replace", "火")
            tab.click("#continue")
            v.complete(tab)
            branch = capture(tab, path / (k + "-branch.png"))
            retained = surface(tab.locator("#events .held canvas"))
            assert branch.history.visual.cells[0] == edited and retained[0] == edited
            assert retained[1:] == list(visual.history.through(step).visual.cells)[1:]
            assert branch.question == visual.question and branch.source == visual.source
            assert branch.history.through(step).visual.cells == tuple(retained)
            entry.update(
                edited=edited != prior_marks[0],
                held=len(retained),
                through=step,
                branch=branch.history.visual.fingerprint,
            )
            if k == "passage":
                entry["screen"] = v.screenshot(tab, path / (k + "-screen.png"))
        else:
            entry.update(edited=None, held=0)
        answers[k] = entry
    v.finish_tab(tab, errors, traffic)
    return answers


def stats(rows):
    return dict(
        n=len(rows),
        returned=sum(x["same_input"] for x in rows),
        python=sum(x["same_python"] for x in rows),
        browser=sum(x["same_browser"] for x in rows),
        cross=sum(x["cross"]["exact"] for x in rows),
        changed=[i for i, x in enumerate(rows) if not x["cross"]["exact"]],
        causes=dict(Counter(x["cross"]["cause"] for x in rows if not x["cross"]["exact"])),
        seconds=sum(x["cost"] for x in rows),
    )


def passed(checks, example):
    return all(h["n"] == h["returned"] == h["python"] == h["browser"] for h in checks.values()) and (
        len(example) == 3
        and all(h["restored"] for h in example.values())
        and any(h.get("edited") for h in example.values())
    )


def binding():
    return {
        p: v.sha(Path(p))
        for p in (
            "research/glyph_law/student/browser/drafts/transport.py",
            "equisymbol/draft.py",
            "equisymbol/continuation.py",
            "radial/stream_folio.py",
            "radial/offline/frame.js",
            "radial/offline/pen_bridge.js",
            "radial/offline/pen_ui.js",
            "radial/offline/pen.html",
            "radial/offline/pen.css",
            "radial/ilm/small_pen.py",
            "research/glyph_law/student/browser/verification.py",
        )
    }


@torch.inference_mode()
def main(release, fit, freeze):
    start = perf_counter()
    torch.set_num_threads(1)
    bounds = v.emit.src.bounds(8, False)
    assert v.sha(PUBLIC / "protocol.md") == PIN and v.sha(v.PUB / "result.json") == release
    result = PUBLIC / "result.json"
    if result.exists() or (PUBLIC / "transfers.jsonl.gz").exists() or LOCAL.exists():
        raise FileExistsError("Preserve earlier evidence")
    base = v.read(v.PUB / "result.json")
    assert base["training"] == fit and base["freeze"] == freeze and base["code"] == v.sha(v.__file__)
    assert v.sha(v.ART) == base["package"]["html_sha256"]
    code = binding()
    for path, stamp in base["package"]["bindings"].items():
        assert v.sha(Path(path)) == stamp
    prior = list(v.load_rows(v.SOURCE / "comparison.jsonl.gz", base["raw_archive"]))
    sources = v.request_list(fit, freeze)
    writer = v.web.small_pen.SmallPen(v.ARM, fit).writer
    cases = []
    ledger = []
    with sync_playwright() as tools:
        browser = tools.chromium.launch(headless=True, args=base["options"])
        try:
            view, errors, network, boot = v.fresh(browser, v.ART)
            assert boot["sha256"] == base["package"]["binary"]["sha256"]
            assert browser.version == base["chromium"]
            for req, item, original in zip(sources, prior, base["rows"], strict=True):
                i, corpus, language, question, page, _ = req
                assert (
                    original == item["row"]
                    and original["id"] == question["id"]
                    and original["index"] == i
                )
                if i % 224 >= 8:
                    continue
                for direction, sample in prefixes(page, item):
                    info, private = transfer(view, writer, direction, sample)
                    cases.append(dict(index=i, corpus=corpus, language=language, **info))
                    ledger.append(private)
            assert len(cases) == 32
            for direction in ("python", "browser"):
                info, private = transfer(view, writer, direction, invented())
                cases.append(dict(index=None, corpus="unnamed", language=None, **info))
                ledger.append(private)
            v.finish_tab(view, errors, network)
            example = ui(browser, LOCAL / "ui")
        finally:
            browser.close()
    checks = {
        name: stats([r for r in cases if r["origin"] == name and r["index"] is not None])
        for name in ("python", "browser")
    }
    checks["unnamed"] = stats([r for r in cases if r["index"] is None])
    assert checks["python"]["n"] == checks["browser"]["n"] == 16 and checks["unnamed"]["n"] == 2
    archive = v.save_rows(LOCAL / "proofs.jsonl.gz", ledger)
    rows = v.save_rows(PUBLIC / "transfers.jsonl.gz", cases)
    assert binding() == code and v.sha(v.ART) == base["package"]["html_sha256"]
    cost = v.emit.src.receipt(bounds, start)
    assert cost["seconds"] < 3600 and cost["swap_bytes"] == 0
    allow = passed(checks, example)
    v.write(
        result,
        dict(
            protocol=PIN,
            release=release,
            training=fit,
            extra=freeze,
            software=code,
            html=base["package"]["html_sha256"],
            raw=archive,
            transfers=rows,
            cost=cost,
            results=checks,
            interface=example,
            transport=allow,
            network=0,
        ),
    )
    print("terminal", v.sha(result), allow, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
