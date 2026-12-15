"""Verify the two addresses in the complete offline passage-to-picture path."""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

from radial import build_chronicle as c
from radial import form_ink as ink
from radial.stream_ink_sheet import sheet, unpack
from radial.stream_folio import Folio, Glyph
from radial.stream_scroll import Address
from radial.form_reader import Answer, layout, public_entries
from radial.form_link import Link
from research import check_chronicle_browser as test

FRESH = "20415eae00fa393e15cd84273440d4eb5ed5669714ea062f226d97cc775516fd"
NATIVE = "8935d06efcdfe03b9bec38d2af743fe3b2274f1220c92a39a08f3d83da585042"
PLAN = "2e11f9c0b7d9da584f570646b31864dbfce5ee5e802ce1f2ae83ff00fc86c234"
G = Path("evidence/stream-v1/page-encoder/glance/")
SCRIPT = Path("research/relay_browser.mjs")
PRIVATE = test.DIR / "relay"
READ = test.ROOT / "relay"


def typed(s):
    return Folio(tuple(ink.as_glyph(ink.print_cell(ch)) for ch in s))


def unpack_result(q, p, r, board, channel):
    assert r["schema"] == "equiform-passage/1"
    for k, t in [("question", q), ("page", p)]:
        assert r[k] == {"ink": t.fingerprint, "size": len(t)}
    d, a = r["address"], r["atlas"]
    packet = bytes.fromhex(d["hex"])
    v, errors = Address.receive(packet)
    assert not any(errors) and v == Address(d["start"], d["length"]) and v.pack() == packet
    span = v.cells(p)
    assert span.fingerprint == d["ink"]
    wire = bytes.fromhex(a["hex"])
    pos, order, errors = channel.decode(wire, len(span))
    assert not any(errors) and order == tuple(a["plan"]) and pos == a["position"]
    assert channel.encode(pos, order) == wire and a["page_index"] == pos + v.left
    ref = board.directory.find(ink.visible(span.cells[pos]))
    if "page_id" in r:
        if (span.cells[pos].width, span.cells[pos].height) == (32, 32):
            assert r["page_id"] == ref
        # Chrome scales non-square marks in a canvas before seeking the entry.
        ref = r["page_id"]
    ans = Answer(pos, ref, order, True, None).return_stream(board, span, test.plate)
    assert ans.fingerprint == a["ink"] and ans.cells[0] == p.cells[pos + v.left]
    return v, span, ans


def connection(p, src):
    # Capture the complete original payload as the application releases it.
    # Read the second copy from the same document in a separate JS handle.
    assert src.absolute().as_uri() == p.url.partition("?")[0]
    return p.evaluate_handle(
        "() => (" + SCRIPT.read_text().rstrip().removesuffix(";") + ")(window.verifiedPack)"
    )


def integration(p, src, board, channel, fixture):
    def controls():
        for i, row in enumerate(["甲乙丙乙甲", "山水", "water is here", "木月"]):
            q = typed("水")
            a = typed(row)
            info = {"index": i, "language": "control"}
            yield info, q, a

    if fixture:
        seq = controls()
        before = {}
    else:
        # Load only the current entries. No reserved articles are scored.
        from research.reserve_stream_glance import read_source

        seq = read_source(FRESH)
        native = json.loads(c.read(G / "cpu/parity.json", NATIVE))
        raw = c.read(G / "cpu/checks.jsonl.gz", native["ledger"])
        existing = [
            v for v in map(json.loads, gzip.decompress(raw).splitlines()) if v["section"] == "new"
        ]
        # emit_stream_glance.roster numbers the CURRENT rows consecutively.
        # Their source indices include holes for the reserved extension.
        current = [
            v for v in json.loads(c.read(G / "fresh.json", FRESH))["pages"] if v["panel"] == "current"
        ]
        before = {}
        for i, (info, previous) in enumerate(zip(current, existing, strict=True)):
            assert previous["index"] == i and previous["cells"] == sum(info["sizes"])
            before[info["index"]] = previous
        assert len(before) == len(existing) == 903
    tool = connection(p, src)
    groups = Counter()
    marks = {}
    rows = []
    groupsizes = Counter()

    def group(v):
        return [marks.setdefault((x.width, x.height, x.rgba), len(marks)) for x in v.cells]

    try:
        tick = perf_counter()
        cases = []
        for info, q, page in seq:
            lang = info["language"]
            groupsizes[lang] += 1
            cases.append((info, q, page, dict(q=group(q), p=group(page), sheet=groupsizes[lang] <= 16)))
        pixels = list(marks)
        for i in range(0, len(pixels), 128):
            cells = [[w, h, base64.b64encode(v).decode()] for w, h, v in pixels[i : i + 128]]
            assert tool.evaluate("(t,v)=>t.add(v)", cells) == i + len(cells)
        for i in range(0, len(cases), 8):
            batch = cases[i : i + 8]
            replies = tool.evaluate("(t,v)=>t.run(v)", [v[3] for v in batch])
            for (info, q, page, job), r in zip(batch, replies, strict=True):
                lang, index = info["language"], info["index"]
                a, span, answer = unpack_result(q, page, r, board, channel)
                assert ("sheet" in r) == job["sheet"]
                if job["sheet"]:
                    assert r["sheet"]["ink"] == span.fingerprint
                flags = dict(
                    index=index,
                    language=lang,
                    rerouted=job["sheet"],
                    cells=len(page),
                    selected=len(span),
                    with_entry=r["page_id"] is not None,
                    delivered=len(answer),
                    passage_ms=r["measured"]["passage_ms"],
                    both_ms=r["measured"]["both_ms"],
                )
                if not fixture:
                    prior = before[index]
                    assert prior["index"] == len(rows) and info["panel"] == "current"
                    assert prior["cells"] == len(q) + len(page)
                    flags["cpu_index"] = prior["index"]
                    flags.update(
                        interval=[a.left, a.right] == prior["selected"],
                        pixels=span.fingerprint == prior["picture"],
                    )
                    if flags["interval"] and flags["pixels"]:
                        flags["earlier_exact"] = prior["cpu_exact"]
                rows.append(flags)
                groups[lang] += 1
            if i % 128 == 0:
                print("passages", len(rows), flush=True)
        wall = perf_counter() - tick
    finally:
        tool.dispose()
    assert groups == groupsizes
    if not fixture:
        assert groups == {"en": 374, "zh": 529}
    table = {}
    for lang in groups:
        block = [x for x in rows if x["language"] == lang]

        def summary(k):
            v = sorted(x[k] for x in block)
            return {"median_ms": median(v), "p95_ms": v[(95 * len(v) + 99) // 100 - 1]}

        table[lang] = dict(
            n=len(block),
            same_after_relabel=len(block),
            same_packet_receiver=len(block),
            separate_inference_agreed=len(block),
            second_read=sum(x["rerouted"] for x in block),
            printed_entry=sum(x["with_entry"] for x in block),
            passage=summary("passage_ms"),
            both=summary("both_ms"),
        )
        if not fixture:
            table[lang].update(
                same_interval=sum(x["interval"] for x in block),
                same_pixels=sum(x["pixels"] for x in block),
                both_same=sum("earlier_exact" in x for x in block),
                reused_exact=sum(x.get("earlier_exact", 0) for x in block),
            )
    return table, rows, wall


def interface(p, board, channel, d):
    tests = {}
    loc = p.locator

    def idle(fail=False):
        loc("body[data-ready=true] #read[aria-busy=false]").wait_for(state="attached")
        assert not loc("#status.error").count(), loc("#status").text_content()
        msg = loc("#pMessage").text_content()
        assert bool(loc("#pMessage.p-error").count()) == fail, msg
        assert p.evaluate("""()=>{
            const d=document.querySelector('#pageRoom');
            return document.documentElement.scrollWidth<=innerWidth+1 && d.scrollWidth<=d.clientWidth+1;
        }""")

    def click(e, fail=False):
        loc(e).click()
        idle(fail)

    def take(e):
        p.evaluate("""() => {
          window.takeNext=new Promise(resolve=>document.addEventListener("equiform-export",async ({detail})=>{
           const raw=new Uint8Array(await detail.blob.arrayBuffer());
           const s=[];
           for(let i=0;i<raw.length;i+=4096)s.push(String.fromCharCode(...raw.slice(i,i+4096)));
           resolve([detail.filename,btoa(s.join(""))]);
          },{once:true}));
        }""")
        click(e)
        filename, body = p.evaluate("window.takeNext")
        assert loc("#savedFile").get_attribute("download") == filename
        return base64.b64decode(body, validate=True)

    def source(id, name, data, mime="text/html"):
        loc(id).set_input_files(dict(buffer=data, name=name, mimeType=mime))
        idle()

    def capture(name, q=None, page=None, all_files=False):
        click("#pSubmit")
        if not loc("#pJson").is_visible():
            click("#pResult summary")
        r = json.loads(take("#pJson"))
        if q is None or all_files:
            body = unpack(take("#pSaveQ"))
            assert q is None or q == body
            q = body
        if page is None or all_files:
            body = unpack(take("#pFull"))
            assert page is None or page == body
            page = body
        addr, v, ans = unpack_result(q, page, r, board, channel)
        if all_files:
            assert unpack(take("#pOut")) == ans and unpack(take("#pSave")) == v
        tests[name] = dict(
            source=page.fingerprint,
            selected=v.fingerprint,
            atlas=ans.fingerprint,
            extent=[addr.left, addr.right],
            entry_position=r["atlas"]["page_index"],
            views=len(r["selector"]["views"]),
        )
        return q, page, v, ans

    def screenshot(name):
        p.screenshot(path=d / (name + ".png"), animations="disabled", full_page=False)

    idle()
    assert loc("#pageRoom").is_visible()
    zq, zp = typed(loc("#pQuestion").input_value()), typed(loc("#pPage").input_value())
    q, page, span, plates = capture("typed-zh", zq, zp, True)
    click("#pResult summary")
    screenshot("ink")
    click("#pFollow")
    assert unpack(take("#inputSheet")) == span
    assert unpack(take("[data-save=sheet]")) == plates
    assert not loc("#q").input_value()
    click("#returnPage")
    for field, kind in [("pPage", "native"), ("pQuestion", "utf8")]:
        loc("#" + field + "Mode").select_option(kind)
        idle()
        assert isinstance(json.loads(loc("#" + field).input_value()), list)
    assert capture("tokens", q, page)[2:] == (span, plates)
    source("#pPageFile", "page.html", sheet(page))
    source("#pQuestionFile", "question.html", sheet(q))
    assert capture("returned", q, page)[2:] == (span, plates)
    assert "标签" in loc("#pBack").text_content()
    click("#pEn")
    eq, ep = typed(loc("#pQuestion").input_value()), typed(loc("#pPage").input_value())
    capture("typed-en", eq, ep, True)
    loc("#pQuestion").fill("What did Lee write on the board?")
    capture("changed-question", typed("What did Lee write on the board?"), ep)
    replacement = "Lee wrote 土 on the board. Tom wrote 日 on the board."
    loc("#pPage").fill(replacement)
    capture("changed-page", typed("What did Lee write on the board?"), typed(replacement))
    loc("#pPage").fill("")
    click("#pSubmit", True)
    click("#pZh")
    # A small anonymous picture with both invisible RGB and partial alpha.
    image = Image.new("RGBA", (51, 47), (211, 19, 51, 0))
    draw = ImageDraw.Draw(image)
    draw.line([(8, 9), (25, 40), (38, 5), (9, 22), (40, 34)], (10, 20, 17, 255), 3)
    image.putpixel((6, 28), (41, 142, 80, 107))
    anon = Folio((Glyph.from_image(image),))
    source("#pPageFile", "unencoded.html", sheet(anon))
    assert capture("unencoded", q, anon, True)[2:] == (anon, anon)
    screenshot("unencoded")
    click("#pZh")
    photo = Image.new("L", (518, 166), 255)
    for i, g in enumerate(ink.text_folio("水山水", 1).cells):
        photo.paste(g.original().convert("L").resize((140, 140)), (24 + i * 158, 13))
    jpg = test.jpeg(photo)
    loc("#pPage").evaluate(
        """(x,raw)=>{
      const dt=new DataTransfer();
      dt.items.add(new File([Uint8Array.from(atob(raw),c=>c.charCodeAt(0))],"input.jpg",{type:"image/jpeg"}));
      x.dispatchEvent(new DragEvent('drop',{dataTransfer:dt,bubbles:true,cancelable:true}));
    }""",
        base64.b64encode(jpg).decode(),
    )
    idle()
    assert loc("#pPage").is_hidden()
    q, received, *_ = capture("photograph", zq, None, True)
    tests["photograph"].update(original=test.digest(jpg), cuts=len(received))
    click("#pEn")
    long = ("The valley has pine and bamboo. " * 42) + "水山"
    loc("#pPage").fill(long)
    result = capture("long", eq, typed(long))
    assert tests["long"]["views"] >= 2
    loc("#pRaw button").first.click()
    idle()
    assert unpack(take("#inputSheet")) == Folio((result[2].cells[0],))
    click("#language")
    p.set_viewport_size(dict(width=375, height=812))
    click("#openPage")
    click("#pEn")
    capture("narrow", eq, ep)
    assert tests["narrow"] == tests["typed-en"]
    click("#pResult summary")
    loc("#pResult").scroll_into_view_if_needed()
    screenshot("narrow")
    return tests


def main(pin=None):
    fixture = not pin
    if not __debug__:
        raise ValueError("assertions required")
    c.read(READ / "protocol.md", PLAN)
    src = test.DIR / "fixture.html" if fixture else c.DEFAULT
    raw = src.read_bytes() if fixture else c.read(src, pin)
    data = json.loads(raw.split(test.KEY.encode())[1].split(b"</script>")[0])
    assert not data["preview"] and data["passage"] == c.passage() and data["passage_sha256"] == c.PASSAGE
    if fixture:
        assert set(data["pins"]) == {"fixture"} and b"PRIVATE UI FIXTURE" in raw
    else:
        assert data["pins"] == json.loads(c.ADDRESS.read_bytes())
    d = PRIVATE / ("fixture" if fixture else "checked")
    d.mkdir(parents=True, exist_ok=True)
    board = layout(public_entries(json.loads(c.read(c.FONTS, test.EDITION))))
    channel = Link(board.keys)
    errors = []
    requests = []
    start = perf_counter()
    with sync_playwright() as api:
        b = api.chromium.connect_over_cdp("http://127.0.0.1:9478")
        ctx = b.new_context(offline=True, viewport=dict(width=1380, height=990), accept_downloads=True)
        try:
            p = ctx.new_page()
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.on("request", lambda r: requests.append(r.url.split(":")[0]))
            p.set_default_timeout(24000)
            p.add_init_script("""(()=>{
            const watch=new MutationObserver(list=>{for(const entry of list)
              for(const node of entry.removedNodes) if(node.id==='pack'){
               window.verifiedPack=node.textContent; watch.disconnect();return;
              }});
            watch.observe(document,{childList:true,subtree:true});
            })()""")
            p.goto(src.absolute().as_uri() + "?mode=page")
            checks = interface(p, board, channel, d)
            print("interactive", len(checks), flush=True)
            table, rows, wall = integration(p, src, board, channel, fixture)
            assert not errors and set(requests).issubset({"file", "blob", "data"}), (
                errors,
                set(requests),
            )
            version = b.version
        except Exception:
            p.screenshot(path=d / "failure.png")
            raise
        finally:
            ctx.close()
    summary = dict(
        prototype=fixture,
        source=test.digest(raw),
        protocol=PLAN,
        reader=c.PASSAGE,
        bytes=len(raw),
        chromeversion=version,
        offline=sorted(set(requests)),
        folio=FRESH if not fixture else None,
        native=NATIVE if not fixture else None,
        controls=checks,
        tables=table,
        passage_wall=wall,
        seconds=perf_counter() - start,
        code={str(f): test.digest(f) for f in [Path(__file__).relative_to(Path.cwd()), SCRIPT]},
    )
    report = gzip.compress(
        ("\n".join(json.dumps(x, allow_nan=False) for x in rows) + "\n").encode(), mtime=0
    )
    summary["rows"] = test.digest(report)
    summary["pictures"] = {
        f.name: test.digest(f) for f in (d / (k + ".png") for k in ("ink", "unencoded", "narrow"))
    }
    (d / "rows.jsonl.gz").write_bytes(report)
    (d / "result.json").write_text(test.record(summary))
    print(json.dumps(table), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument("--fixture", action="store_true")
    arg.add_argument("--release")
    main(parser.parse_args().release)
