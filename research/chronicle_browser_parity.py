"""Compare the portable illustrated edition with the original GPU ledger.

The installed page receives the prompts and returns a visible carrier, a stopped list
and optional projection. Saved classifier scores are read only in Python.
"""

from __future__ import annotations
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import statistics
import sys
import time
import numpy as np
from playwright.sync_api import sync_playwright

from radial import form_ink as ink
from radial.build_chronicle import DEFAULT, ADDRESS
from radial.form_material import BASE, DATA, read, sha
from radial.form_link import Link
from research.check_chronicle_browser import KEY, PROTOCOL, EDITION, DIR, ROOT
from research.chronicle_requests import PRIVATE, RESERVE
from research.chronicle_sources import save

RESERVATION = "7c6f3d4d489979b0ca4227275a9b14071ab80a1a39723449d86790af10b061de"


def open_page(p, src):
    p.goto(src.resolve().as_uri(), wait_until="domcontentloaded")
    p.locator("body[data-ready=true] #read[aria-busy=false]").wait_for(state="attached")
    p.evaluate("""() => {const x=document.createElement("input"); x.type="file";x.hidden=true;x.id="rotor";
                               document.body.append(x);}""")
    item = p.locator("#rotor")
    item.set_input_files(str(src.resolve()), timeout=90000)
    endpoint = item.evaluate_handle(
        """async (x,k)=>{
       const file=await x.files[0].text();
       const a=JSON.parse(file.split(k)[1].split("</script>")[0]);
       const m=await ChronicleReader.restore(a);
       const hex=v=>Array.from(v,b=>b.toString(16).padStart(2,"0")).join("");
       async function hash(g){
         const u=new Uint8Array(g.rgba.length+8);
         const f=new DataView(u.buffer);
         f.setUint32(0,g.width,true);f.setUint32(4,g.height,true);
         u.set(g.rgba,8);
         return PocketEngine.sha(u);
       }
       async function request(q){
         const t0=performance.now();
         const glyphs=m.convert(q);
         if(glyphs.some(i=>i.external))throw Error("Unexpected system font");
         const frames=glyphs.map(({width,height,rgba})=>({width,height,rgba}));
         const r=await m.answer(frames,true);
         const delay=performance.now()-t0;
         const ids=frames.map((_,i)=>i);
         const h=await PocketSheet.fingerprint(frames,ids);
         const response=await Promise.all(r.reply.map(hash));
         return {position:r.position,page:r.row,slots:r.plan,stop:true,shortcut:r.early,
                 returned:r.items.map(t=>t.ref===null?null:m.refs[t.ref].png),cells:response,
                 question:h,wire:hex(r.wire),pointer:r.location,logits:Array.from(r.logits),ms:delay};
       }
       return {request};
    }""",
        KEY,
    )
    item.evaluate("x=>x.remove()")
    return endpoint


def exercise(page, cases, d, src=DEFAULT):
    start = time.perf_counter()
    reader = open_page(page, src)
    restore = time.perf_counter() - start
    begin = time.perf_counter()
    try:
        with gzip.GzipFile(str(d), "xb", mtime=0) as z:
            for i in range(0, len(cases), 48):
                batch = cases[i : i + 48]
                outputs = reader.evaluate(
                    """async (m,Q)=>{
                    const out=[];
                    for(const q of Q)out.push(await m.request(q));
                    return out;
                 }""",
                    [c["question"] for c in batch],
                )
                for c, r in zip(batch, outputs, strict=True):
                    z.write(
                        (
                            json.dumps(dict(id=c["id"], **r), allow_nan=False, separators=(",", ":"))
                            + "\n"
                        ).encode()
                    )
                if i % 960 == 0:
                    print(i + len(batch), round(time.perf_counter() - begin, 2), flush=True)
    finally:
        reader.dispose()
    return dict(startup_s=restore, operator_and_hash_s=time.perf_counter() - begin)


def compare(cases, browser, native):
    link = Link(tuple(ink.print_cell(k) for k in ink.TITLES))
    source = {c["id"]: c for c in cases}
    byid = {}
    with gzip.open(native) as f:
        for row in map(json.loads, f):
            who = row["id"].removeprefix("serif/original/")
            if row["face"] == "serif" and row["view"] == "original" and who in source:
                assert row["id"] == "serif/original/" + who and who not in byid
                byid[who] = row
    assert len(byid) == len(cases) == len(source)
    keys = ("position", "page", "slots", "stop", "shortcut", "returned", "cells")
    total = Counter()
    summary = defaultdict(Counter)
    failures = []
    timing = []
    worst = Counter()
    replies = Counter()
    seen = set()
    with gzip.open(browser) as g:
        for c, r in zip(cases, map(json.loads, g), strict=True):
            name = c["id"]
            native_row = byid[name]
            assert name == r["id"] and name not in seen
            seen.add(name)
            L = len(c["question"])
            assert r["question"] == native_row["question"] == ink.text_folio(c["question"]).fingerprint
            selected, order, correction = link.decode(bytes.fromhex(r["wire"]), L)
            assert selected == r["position"] and list(order) == r["slots"] and not any(correction)
            assert link.encode(selected, order).hex() == r["wire"]
            out = native_row["joint"]
            ref = out["legal"]
            drift = {}
            for field, n in [("pointer", L), ("logits", 49)]:
                before = np.frombuffer(bytes.fromhex(out[field]), "<f4").astype("float64")
                after = np.asarray(r[field], dtype="float64")
                assert (
                    before.size == after.size == n
                    and np.isfinite(before).all()
                    and np.isfinite(after).all()
                )
                drift[field] = float(np.max(np.abs(before - after)))
                worst[field] = max(worst[field], drift[field])
                replies[field] += n
            replies["cells"] += len(ref["cells"])
            replies["wire"] += len(r["wire"]) // 2
            matched = {k: int(r[k] == ref[k]) for k in keys}
            matched["total"] = 1
            matched["delivered"] = int(all(matched[k] for k in keys if k != "shortcut"))
            matched["all"] = int(all(matched.values()))
            if not matched["all"]:
                failures.append(
                    dict(
                        id=name,
                        drift=drift,
                        changed=[k for k in keys if not matched[k]],
                        native={k: ref[k] for k in keys},
                        browser={k: r[k] for k in keys},
                    )
                )
            total.update(matched)
            summary[c["split"]].update(matched)
            timing.append(r["ms"])
    assert seen == set(source)
    return dict(
        counts=total,
        scope=summary,
        different=failures,
        max_abs_error=worst,
        checks=replies,
        in_page_median_ms=statistics.median(timing),
        in_page_p95_ms=float(np.percentile(timing, 95)),
    )


def main(html, receipt):
    if not __debug__:
        raise RuntimeError("Run without -O")
    read(ROOT / "checks.md", PROTOCOL)
    data = read(DEFAULT, html)
    spec = json.loads(data.split(KEY.encode(), 1)[1].split(b"</script>", 1)[0])
    ui = json.loads(read(ROOT / "browser.json", receipt))
    assert ui["mode"] == "release" and ui["reader"] == html and ui["protocol"] == PROTOCOL
    pins = json.loads(ADDRESS.read_bytes())
    assert pins == ui["bindings"] == spec["pins"] and pins["plates"] == EDITION
    assert not spec["preview"]
    verdict = json.loads(read(BASE / "result.json", pins["result"]))
    assert verdict["source"] == RESERVATION and verdict["freeze"] == pins["emissions"]
    frozen = json.loads(read(BASE / "freeze.json", pins["emissions"]))
    assert frozen["bindings"][str(RESERVE)] == RESERVATION
    conf = json.loads(read(RESERVE, RESERVATION))
    all_cases = json.loads(read(PRIVATE, conf["source"]))
    cases = [c for c in all_cases if c["split"] not in ("legacy", "direct")]
    assert len(cases) == 6882 and len(all_cases) == 7074
    del data, spec
    directory = DIR / "portable-parity"
    directory.mkdir()
    path = directory / "deliveries.jsonl.gz"
    requests = []
    errors = []
    with sync_playwright() as t:
        b = t.chromium.connect_over_cdp("http://127.0.0.1:9478")
        c = b.new_context(offline=True, accept_downloads=False)
        try:
            p = c.new_page()
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.on("request", lambda r: requests.append(r.url.partition(":")[0]))
            cost = exercise(p, cases, path)
            assert not errors and set(requests) <= {"blob", "file", "data"}
            version = b.version
        finally:
            c.close()
    digest = sha(path.read_bytes())
    original = DATA / "deliveries/responses.jsonl.gz"
    native_pin = frozen["files"][original.name]
    read(original, native_pin)
    result = compare(cases, path, original)
    assert digest == sha(path.read_bytes()) and sha(DEFAULT.read_bytes()) == html
    out = dict(
        protocol=PROTOCOL,
        script=sha(Path(__file__).read_bytes()),
        page=html,
        reader=receipt,
        native=native_pin,
        roster=RESERVATION,
        emissions=pins["emissions"],
        responses=digest,
        chromium=version,
        offline=True,
        excluded_old=len(all_cases) - len(cases),
        timing=cost,
        **result,
    )
    save(ROOT / "parity.json", out)
    print(result["counts"], result["max_abs_error"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
