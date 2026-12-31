"""Archive deployment parity with original reports. All private pixels stay local."""

from __future__ import annotations
from base64 import b64decode
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from PIL import Image
from research.day import browser as ui, tasks
from research.visible_page import study as lv, data as ledger
from research.visible_volume import study as vv
from research.visual_dialogue import common as c

HOME = c.BASE / "file-desk"
WORK = c.HOME / "file-desk"
PROTOCOL = "4c2d08a555a3491bd0c62bdb1b3ce37e3c34e878f441dd240b7483e7fd9bacc4"
MAX_SIZE = 16 << 20


def selection(lcheck, vcheck):
    vc = vv.read("verification", vcheck)
    volume = vv.read("result", vc["result"])
    items, ranked = vv.ranks(volume["rank"])
    lc = lv.read("verification", lcheck)
    report = lv.read("result", lc["result"])
    release = lv.read("answers", report["answers"])
    _, roster = ledger.dataset(report["panel"])
    emitted = list(c.consume(lv.NATIVE, release["replies"]))
    pages = []
    taken = set()
    for a, b in zip(roster, emitted, strict=True):
        assert a["ordinal"] == b["ordinal"]
        if a["source"] not in taken and len(pages) < 4:
            pages.append((a, b))
            taken.add(a["source"])
    docs = []
    for a, b in zip(items, ranked, strict=True):
        if not (a["bytes"] <= MAX_SIZE and a["count"] <= 256):
            continue
        docs.append((a, b))
        if len(docs) == 4:
            break
    assert len(docs) == len(pages) == 4
    ok = report["eligible"]
    option = dict(
        find="available" if volume["decision"]["suggest"] else "experimental",
        calculate="available" if ok["both"] or ok["expression"] else "experimental",
        arm="expression" if ok["expression"] and not ok["both"] else "both",
    )
    return pages, docs, option


def fit(tab):
    limits = tab.evaluate("""()=>{
        let m=document.querySelector('#modal'),s=document.body.getBoundingClientRect();
        return [s.right-innerWidth,document.body.scrollWidth-innerWidth,
          m.open?m.scrollWidth-m.clientWidth:0,m.open?m.getBoundingClientRect().right-innerWidth:0];
    }""")
    assert max(limits) <= 2, limits


def capture(tab, root, name, shots):
    fit(tab)
    tab.evaluate("()=>document.fonts.ready")
    raw = tab.screenshot(animations="disabled")
    (root / (name + ".png")).write_bytes(raw)
    shots[name] = c.digest(raw)


def perform(tab, action, trigger):
    start = perf_counter()
    with tab.expect_response(ui.ORIGIN + "/files") as hold:
        trigger()
    resp = hold.value
    assert resp.ok and resp.headers["cache-control"] == "no-store"
    blocks = [json.loads(row) for row in resp.body().splitlines()]
    assert "result" in blocks[-1], blocks[-1].get("error")
    item = blocks[-1]["result"]
    assert item["action"] == action
    assert all("progress" in v for v in blocks[:-1])
    tab.wait_for_selector("#file-pick:enabled")
    fit(tab)
    return item, round(perf_counter() - start, 4)


def enter(tab, path):
    tab.click("#find-pdf")
    item, wall = perform(tab, "open", lambda: tab.set_input_files("#file-pick", path))
    assert item["number"] == 1 and item["pdf"] == c.sha(path)
    return item, wall


def close(tab):
    tab.click("#close")
    tab.wait_for_selector("#file-pick", state="detached")


def enter_search(tab, doc, raw, first):
    src = vv.d.document(doc)
    orig, wall = enter(tab, src)
    assert orig["pages"] == doc["count"] and orig["pdf"] == doc["sha"]
    q = doc["questions"][0]
    tab.fill("#file-query", q["text"])
    if first:
        with tab.expect_response(ui.ORIGIN + "/files"):
            tab.click("#file-find")
        tab.click("#file-stop")
        tab.wait_for_function(
            """()=>['Stopped','已停止'].includes(document.querySelector('.file-status').textContent)"""
        )
        tab.wait_for_function(
            """async()=> {
           let r=await fetch('/answer',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
           await r.text();return r.status!==409;
        }""",
            polling=150,
        )
    result, clock = perform(tab, "find", lambda: tab.click("#file-find"))
    assert result["summary"] == raw["summary"] and result["pdf"] == doc["sha"]
    observed = result["hits"]
    expected = raw["queries"][0]["ranks"]["match"][:5]
    assert [
        int(n)
        for n in tab.locator(".file-hit").evaluate_all("ns=>ns.map(n=>n.dataset.page)")
    ] == [x["page"] for x in expected]
    for a, b in zip(observed, expected, strict=True):
        for k in ("window", "page", "start", "end"):
            assert a[k] == b[k]
    if observed:
        view, _ = perform(tab, "open", lambda: tab.locator(".file-hit").first.click())
        assert view["number"] == expected[0]["page"] and view["pdf"] == result["pdf"]
        head = raw["headers"][view["number"] - 1]
        assert all(head[k] == v for k, v in view["render"].items())
    close(tab)
    print(
        "book",
        doc["group"],
        "pages",
        orig["pages"],
        "hits",
        len(expected),
        "seconds",
        clock,
        flush=True,
    )
    return dict(
        source=doc["sha"],
        group=doc["group"],
        row=q["row"],
        found=[a["page"] for a in observed],
        open_wall=wall,
        rank_wall=clock,
        pages=orig["pages"],
        searched=result["summary"]["searched"],
    )


def calculate(tab, z, pair, option, root, shots):
    q, ref = pair
    raw = ledger.original(z, q["document"])
    assert len(raw) <= MAX_SIZE and c.digest(raw) == q["pdf"]
    path = root / "report.pdf"
    path.write_bytes(raw)
    x, start = enter(tab, path)
    assert x["render"] == ref["view"]["page"] and x["marks"]
    key = x["marks"]["sha"]
    assert (
        key
        == ref["view"]["ink"]["sha"]
        == c.digest(b64decode(x["marks"]["eqg"], validate=True))
    )
    tab.fill("#file-query", q["text"])
    calc, wall = perform(tab, "calculate", lambda: tab.click("#file-calc"))
    assert (
        calc["pdf"] == q["pdf"]
        and calc["render"] == x["render"]
        and calc["arm"] == option["arm"]
    )
    old = ref["arms"][option["arm"]]
    assert (
        calc["response"] == old["response"]
        and calc["calculation"] == old["calculation"]
    )
    if old["response"]["answer"]:
        stream = b64decode(calc["images"]["answer"]["eqg"], validate=True)
        assert c.digest(stream) == old["response"]["answer"]["sha"]
    else:
        assert calc["images"]["answer"] is None
    parsed = calc["calculation"]["status"] == "parsed"
    assert bool(tab.locator("#file-total").count()) == parsed
    if parsed:
        trace = calc["calculation"]["result"]
        assert len(tab.locator(".file-matches").all()) == len(trace["operands"])
        assert tab.locator("#file-total").inner_text().startswith(trace["rounded"])
    capture(tab, root, "trace-" + str(q["ordinal"]), shots)
    close(tab)
    print("calculation", q["ordinal"], parsed, wall, flush=True)
    return dict(
        source=q["pdf"],
        ordinal=q["ordinal"],
        render=q["render"],
        glyph_stream=key,
        query=q["prompt"],
        parsed=parsed,
        complete=old["response"]["stop"] == "eos",
        returned=old["response"]["answer"]["sha"]
        if old["response"]["answer"]
        else None,
        open_wall=start,
        wall=wall,
    )


def daily(tab, root, shots, size):
    def ask(i, name):
        question, _, _ = tasks.QA[i][2][0]
        raw, v = ui.ask(tab, question)
        assert raw["mode"] == "ask" and v["stop"] == "eos"
        s = v["answer"]
        accept = all(tasks.test_reply(tasks.QA[i][0], 0, s, tasks.QA[i][2][0]))
        capture(tab, root, size + "-" + name, shots)
        return dict(
            ok=accept, photos=v["images"], answer=v["stream"]["sha"], seconds=v["wall"]
        )

    clean = ask(0, "send")
    ui.reset(tab)
    img = c.BASE / "day" / "library.png"
    with Image.open(img) as data:
        data.save(root / "scan.pdf", resolution=144, quality=95)
    x, _ = enter(tab, root / "scan.pdf")
    assert x["marks"] is None and not x["render"]["positions"]
    tab.fill("#file-query", tasks.QA[11][2][0][0])
    sr, _ = perform(tab, "find", lambda: tab.click("#file-find"))
    assert not sr["summary"]["windows"] and not sr["hits"]
    perform(tab, "open", lambda: tab.click("#file-open"))
    assert not tab.locator("#file-marks").is_visible()
    capture(tab, root, size + "-scan", shots)
    tab.click("#file-take")
    tab.wait_for_selector("#attachments .chip")
    assert tab.input_value("#mode") == "ask"
    attachment = ask(11, "scan-answer")
    assert clean["photos"] == 0 and attachment["photos"] == 1
    ui.reset(tab)
    return dict(text=clean, attachment=attachment, scan=x["pdf"])


def visit(br, size, root, pages, docs, option):
    mobile = size == "phone"
    ctx = br.new_context(
        viewport=dict(width=390, height=844)
        if mobile
        else dict(width=1440, height=935),
        locale="zh-CN" if mobile else "en-US",
        device_scale_factor=1,
    )
    errors = []
    network = []
    ctx.set_default_timeout(320000)
    ctx.on(
        "request",
        lambda r: network.append(r.url)
        if not r.url.startswith(("blob:", "data:", ui.ORIGIN + "/"))
        else None,
    )
    tab = ctx.new_page()
    tab.on("pageerror", lambda err: errors.append(str(err)[:64]))
    who = ui.enroll(tab)
    assert who["writer"] == "8b" and who["files"] == option
    shots = {}
    capture(tab, root, size + "-start", shots)
    real = daily(tab, root, shots, size)
    with ZipFile(lv.PAGES) as z:
        costs = [calculate(tab, z, pair, option, root, shots) for pair in pages]
    found = [
        enter_search(tab, d, r, not mobile and j == 0) for j, (d, r) in enumerate(docs)
    ]
    assert not network and not errors, (len(network), errors)
    ctx.close()
    return dict(general=real, search=found, math=costs, private_screens=shots)


def main(pid, lp, vp):
    os.umask(0o077)
    assert int(pid) == ui.pid()
    time = c.start()
    path = HOME / "browser.json"
    assert not path.exists()
    rules = c.check(HOME / "protocol.md", PROTOCOL)
    application = Path("equisymbol/day")
    bindings = c.pins(
        [
            rules,
            Path("research/file_desk/browser.py"),
            "tools/ilm-documents",
            lv.file("verification"),
            vv.file("verification"),
            c.BASE / "day/library.png",
            "equisymbol/visible_book.py",
            "equisymbol/visible_pdf.py",
            "equisymbol/page_arithmetic.py",
            "equisymbol/visible_math.py",
            "research/day/tasks.py",
            "research/day/browser.py",
            *sorted(application.glob("*.py")),
            *sorted((application / "static").glob("*")),
        ]
    )
    pages, docs, option = selection(lp, vp)
    WORK.mkdir(mode=0o700, exist_ok=True)
    with TemporaryDirectory(dir=WORK) as folder, ui.browser() as br:
        root = Path(folder)
        checks = {
            k: visit(br, k, root, pages[a::2], docs[a::2], option)
            for a, k in enumerate(("desktop", "phone"))
        }
        version = br.version
        for p in root.glob("*.png"):
            assert c.sha(p) == next(
                v["private_screens"][p.stem]
                for v in checks.values()
                if p.stem in v["private_screens"]
            )
            p.replace(WORK / p.name)
    assert int(pid) == ui.pid()
    cost = c.cost(time)
    assert cost["wall_s"] <= 5400 and not int(cost["memory.swap.peak"])
    n = sum(x.stat().st_size for x in WORK.rglob("*") if x.is_file())
    assert n < 750 << 20
    c.verify(bindings)
    pin = c.save(
        path,
        dict(
            bindings=bindings,
            version=version,
            policy=option,
            arithmetic=lp,
            search=vp,
            checks=checks,
            cost=cost,
            private_bytes=n,
            cancelled=True,
            network_requests_outside_origin=0,
            layout_overflow=False,
        ),
    )
    print("browser", pin, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
