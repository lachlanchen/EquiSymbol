"""Turn off the network and compare the saved reading against the original model record."""

from __future__ import annotations

from base64 import b64decode
from pathlib import Path
import json
import os
import sys
from time import perf_counter
from playwright.sync_api import sync_playwright

from .browser import ROOT, TARGET, URL, PINS, PRACTICE, Probe, information, sha, unpack

PARTS = [
    Path(__file__),
    TARGET / "reading-file.md",
    Path("equisymbol/day/visual.py"),
    Path("research/visual_desk/browser.py"),
    *(
        Path("equisymbol/day/static") / f
        for f in ("leaf.js", "lens.js", "lens.css", "lens.html")
    ),
]


def save(path, doc):
    with path.open("x") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    return sha(path)


def capture(probe, result, folder):
    folder.mkdir(mode=0o700)
    unpack(result)
    with probe.tab.expect_download() as event:
        probe.click("leaf")
    doc = folder / "reading.html"
    event.value.save_as(doc)
    assert doc.stat().st_size <= 48 * 1024 * 1024
    assert event.value.suggested_filename == "EquiSymbol-reading.html"
    probe.check()
    return dict(
        trace=save(folder / "return.json", result),
        page=sha(doc),
        language=probe.box("leaf").inner_text(),
        bytes=doc.stat().st_size,
    )


def expected(record):
    out = {}
    r = record
    for label, x in r["strips"].items():
        prefix = "decline" if label == "answer" and r["action"] == "declined" else label
        for suffix, key in [
            (".eqg", "packet"),
            (".png", "png"),
            ("-framed.png", "framed"),
        ]:
            if x.get(key):
                out[prefix + suffix] = b64decode(r["blobs"][x[key]], validate=True)
        if x["text"] is not None:
            out[prefix + ".txt"] = x["text"].encode()
        if x["addresses"] is not None:
            out[prefix + "-ids.json"] = x["addresses"]
    if r.get("book"):
        out["prompt.png"] = b64decode(r["blobs"][r["book"]["prompt"]], validate=True)
    if r.get("bookmark"):
        out["memory.eqm"] = r["bookmark"]
        out["focus.png"] = b64decode(r["bookmark"]["focus"], validate=True)
    out["reading.json"] = {k: v for k, v in r.items() if k != "blobs"}
    return out


def inspect(browser, folder, hashes, phone):
    file = folder / "reading.html"
    assert (
        sha(file) == hashes["page"] and sha(folder / "return.json") == hashes["trace"]
    )
    record = json.loads((folder / "return.json").read_bytes())
    blobs, ink = unpack(record)
    content = expected(record)
    proc = browser.new_context(
        accept_downloads=True,
        offline=True,
        viewport=dict(width=390 if phone else 1240, height=844 if phone else 947),
        is_mobile=phone,
        has_touch=phone,
    )
    tab = proc.new_page()
    outside = []
    errors = []
    tab.set_default_timeout(9500)
    tab.on("pageerror", lambda e: errors.append(str(e)))
    tab.on(
        "request",
        lambda q: outside.append(q.url.split(":")[0])
        if not q.url.startswith(("file:", "data:"))
        else None,
    )
    try:
        tab.goto(file.resolve().as_uri())
        assert not tab.locator(
            "script,iframe,object,embed,form,base,link,style[src],a:not([download])"
        ).count()
        assert tab.locator("html").get_attribute("lang") == (
            "zh-Hans" if "保存" in hashes["language"] else "en"
        )
        assert tab.locator("html").evaluate("n=>n.clientWidth===n.scrollWidth")
        assert tab.locator(".primary").count() == int("answer" in ink)
        imgs = tab.locator("img")
        assert imgs.count() == len(ink) + int("book" in record)
        for img in imgs.all():
            img.evaluate("n=>n.decode()")
            src = img.get_attribute("src")
            assert src.startswith("data:image/png;base64,")
            name = img.evaluate("n=>n.closest('section').dataset.role||'prompt'")
            assert (
                b64decode(src.split(",", 1)[1], validate=True) == content[f"{name}.png"]
            )
        overlay = []
        for region in record["locations"]:
            overlay.extend(
                (i, region["kind"]) for i in range(region["start"], region["stop"])
            )
        marks = tab.locator(".box")
        assert marks.count() == len(overlay)
        if overlay:
            lines = marks.evaluate_all("""all=>all.map(e=>{
                const p=e.parentElement, im=p.querySelector('img');
                const sx=im.naturalWidth/100, sy=im.naturalHeight/100;
                const v=key=>parseFloat(e.style[key]);
                return [Number(e.dataset.index),e.classList[1],[
                v('left')*sx,v('top')*sy,(v('left')+v('width'))*sx,
                (v('top')+v('height'))*sy].map(Math.round)]})""")
            for (i, k), (j, y, box) in zip(overlay, lines, strict=True):
                assert (i, k) == (j, y) and record["strips"]["page"]["boxes"][i] == box
            tab.locator("#marks").check()
            assert not marks.first.is_visible()
            tab.locator("#marks").uncheck()
            assert marks.first.is_visible()
        tab.locator("#size").check()
        assert tab.locator("html").evaluate("n=>n.clientWidth===n.scrollWidth")
        tab.locator("#size").uncheck()
        tab.evaluate("()=>window.scrollTo(0,0)")
        screen = folder / ("phone.png" if phone else "desktop.png")
        tab.screenshot(path=screen, full_page=True)
        tab.locator("summary").click()
        links = tab.locator("a[download]")
        assert links.count() == len(content)
        receipt = {}
        out = {}
        for i, link in enumerate(links.all()):
            # Ten rapid downloads triggered Chromium's burst limiter. Pace
            # requests in the verifier so every original link is still clicked.
            if i and i % 8 == 0:
                tab.wait_for_timeout(1200)
            with tab.expect_download() as event:
                link.click()
            download = event.value
            name = download.suggested_filename
            assert name in content and name not in receipt
            payload = download.path().read_bytes()
            if isinstance(content[name], bytes):
                assert payload == content[name]
            else:
                fields = json.loads(payload)
                if name == "reading.json":
                    assert fields.pop("format") == "EquiSymbol/Lens/1"
                    assert fields.pop("indexing").startswith("zero-based")
                assert fields == content[name]
            receipt[name] = sha(payload)
            out[name] = payload
        assert not outside and not errors
        return dict(
            files=receipt,
            marks=sum(map(len, ink.values())),
            highlights=len(overlay),
            screen=sha(screen),
            download_bytes=sum(map(len, out.values())),
            offline=True,
            phone=phone,
        ), out
    finally:
        proc.close()


def pick_calc(d):
    from . import held

    (
        _,
        page,
        q,
        row,
        expected,
    ) = next(x for x in held.numbers() if x[0] == "pictured_hit")
    held.start(d, "math", page)
    held.source(d, "askbox", q)
    result, _ = d.send("number")
    assert result["strips"]["answer"]["packet"] == expected["packet"]
    assert result["action"] == row["answers"]["ordinary"]["operation"]
    return result


def pick_decline(d):
    from . import bilingual, held

    row, page, q = next(
        (row, p, q)
        for name, row, p, q in bilingual.specimens()
        if name.startswith("zh-")
        and not row["failure"]
        and row["native"]["action"] == "declined"
    )
    held.start(d, "bilingual", page)
    held.source(d, "askbox", q)
    with d.tab.expect_response(lambda r: r.url == URL + "/answer") as event:
        d.click("submit")
    result = json.loads(d.body(event.value).splitlines()[-1])["result"]
    d.box("result").wait_for()
    assert (
        "answer" not in result["strips"]
        and not result["locations"]
        and result["action"] == "declined"
    )
    assert {
        k: v
        for k, v in result.items()
        if k not in ("seconds", "warm_s", "restore_s", "blobs")
    } == row["native"]
    return result


def pick_history(d):
    from . import books
    from zipfile import ZipFile
    from equisymbol.visible_reply import Carrier
    from radial.ilm.tokens import lexicon

    cases, path = books.ordered()
    with ZipFile(path) as archive:
        for (i, scope, form), (task, ref, _) in cases.items():
            choice = ref["selections"][scope]
            if not choice["answer"]:
                continue
            packet = archive.read(choice["packet"] + "/history.eqg")
            if not Carrier.receive(lexicon(), packet).unidentified:
                continue
            call, _ = books.send(d, task, scope, form)
            d.box("result").wait_for()
            out = call["result"]
            assert (
                out["strips"]["answer"]["packet"] == sha(packet)
                and out["book"]["number"] == choice["answer"]["page"]
            )
            return out
    raise AssertionError("No published pointer to an unencoded drawing")


def capture_live(browser, pid, root):
    root.mkdir(mode=0o700)
    base = information(pid)
    start = perf_counter()
    seals = {}
    d = Probe(browser, False)
    try:
        d.click("example")
        d.box("next").wait_for()
        for i, k in enumerate(("first", "second")):
            if i:
                d.click("next")
            r, _ = d.send(k)
            assert (
                r["strips"]["answer"]["packet"] == PINS[i]
                and r["strips"]["page"]["packet"] == PRACTICE
            )
            seals[k] = capture(d, r, root / k)
        data, downloads = inspect(browser, root / "first", seals["first"], False)
        d.click("clear")
        d.attach("paper", downloads["answer.eqg"])
        d.type("askbox", "How many?")
        repeat, _ = d.send("repeat")
        assert repeat["strips"]["page"]["packet"] == PINS[0]
        d.click("clear")
        from .browser import EXAMPLE

        d.box("model").select_option("english")
        d.attach("paper", (EXAMPLE / "page.eqg").read_bytes())
        d.attach("askbox", (EXAMPLE / "001/question.eqg").read_bytes())
        r, _ = d.send("focus")
        assert r["strips"]["page"]["packet"] == PRACTICE and r["bookmark"]
        seals["focus"] = capture(d, r, root / "focus")
    finally:
        d.close()
    d = Probe(browser, False, True)
    try:
        for fn, k in (
            (pick_calc, "numbers"),
            (pick_decline, "refusal"),
            (pick_history, "drawings"),
        ):
            r = fn(d)
            d.click("lang")
            seals[k] = capture(d, r, root / k)
            d.click("lang")
    finally:
        d.close()
    evidence = dict(
        initial=base,
        terminal=information(pid),
        rows=seals,
        return_packet=repeat["strips"]["page"]["packet"],
        seconds=perf_counter() - start,
        files={str(p): sha(p) for p in PARTS},
    )
    print(len(seals), save(root / "result.json", evidence))


def verify_saved(browser, pin, root):
    import socket

    with socket.socket() as test:
        assert test.connect_ex(("127.0.0.1", 8269)) != 0
    assert sha(root / "result.json") == pin
    seals = json.loads((root / "result.json").read_bytes())
    assert seals["files"] == {str(p): sha(p) for p in PARTS}
    assert seals["return_packet"] == PINS[0] and len(seals["rows"]) == 6
    all_checks = []
    for key, row in seals["rows"].items():
        before = None
        for phone in (False, True):
            data, returned = inspect(browser, root / key, row, phone)
            if before is not None:
                assert before == data["files"]
            before = data["files"]
            all_checks.append(dict(key=key, **data))
            print(
                key, phone, data["marks"], data["highlights"], len(returned), flush=True
            )
    result = dict(
        inputs=pin,
        n=len(all_checks),
        files=sum(len(x["files"]) for x in all_checks),
        marks=sum(x["marks"] for x in all_checks),
        highlights=sum(x["highlights"] for x in all_checks),
        bytes=sum(x["download_bytes"] for x in all_checks),
        checks=all_checks,
    )
    print(result["files"], save(root / "checked.json", result))


def main(task, pin, name):
    assert __debug__ and name.isalnum()
    os.umask(0o077)
    root = ROOT / name
    with sync_playwright() as pw:
        app = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            if task == "live":
                capture_live(app, int(pin), root)
            else:
                assert task == "offline"
                verify_saved(app, pin, root)
        finally:
            app.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
