"""Save, display and resubmit an actual visual reply with no text sidecar."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from playwright.sync_api import expect, sync_playwright

from radial.stream_ink_sheet import unpack
from research.audit_stream_ink_sheet import independent
from research.check_stream_visible_drawing import Page, test

OUT = Path("evidence/stream-v1/visible-law/sheets")
PARENT = test.questions.OUT / "visible-browser.json"


def render(offline, f):
    assert offline.locator("script, [src], link").count() == 0
    assert offline.locator("main use").count() == len(f)
    assert not offline.locator("main").inner_text().strip()
    assert f.fingerprint in offline.locator("footer").inner_text()
    for checkbox in ("zoom", "cells"):
        offline.locator("label[for=" + checkbox + "]").click()
        expect(offline.locator("#" + checkbox)).to_be_checked()
    assert offline.locator("main svg").evaluate_all(
        "(els)=>els.every(elem=>elem.getBoundingClientRect().width>0 && elem.getBoundingClientRect().height>0)"
    )


def obtain(pg, key, lang, x, raw, source, joint, folder, offline):
    response, summary = test.check(pg, key, lang, x, raw, source, joint, "png")
    params, events = pg.last()
    r = events[-1]
    pre = bool(pg.policy and summary["linked"])
    src = r["pre"] if pre else r["output"]
    wire = test.eqg(src)
    if pre:
        assert params["ink_sheet"] is True and src["paper"]
        assert test.download(pg, "markFile", "before-text.eqg") == wire
    else:
        assert response == wire
    f = joint.read(test.loads(wire, joint)).cells
    assert f.fingerprint == src["fingerprint"]
    pg.locator("#sheetToggle").check()
    expect(pg.locator("#sheetInAnswer")).to_be_visible()
    expect(pg.locator("#answer")).to_be_hidden()
    expect(pg.locator("#pureInk > *")).to_have_count(len(f))
    pg.wait_for_function(
        "()=>Array.from(document.querySelectorAll('#pureInk img')).every(im=>im.complete && im.naturalWidth && im.naturalHeight)"
    )
    pg.evaluate("window.saved=null")
    pg.locator("#saveSheet").click()
    pg.wait_for_function("()=>!!window.saved")
    filename, data = pg.evaluate("window.saved")
    doc = bytes(data)
    assert filename == "glyphs.html"
    if pre:
        assert src["paper"].encode() == doc
    assert unpack(doc) == independent(doc) == f.strip_labels()
    root = folder / ((pg.policy or "ordinary") + "-" + key)
    root.mkdir()
    (root / "original.eqg").write_bytes(wire)
    sheet = root / filename
    sheet.write_bytes(doc)
    offline.goto(sheet.resolve().as_uri())
    render(offline, f)
    pg.locator("#sheetToggle").uncheck()
    expect(pg.locator("#sheetInAnswer")).to_be_hidden()
    ret = test.upload(pg, "file", filename, doc)
    expect(pg.locator("#inputFile")).to_be_enabled()
    stored = test.eqg(ret["data"])
    assert test.download(pg, "inputFile", "input.eqg") == stored
    (root / "reloaded.eqg").write_bytes(stored)
    g = joint.read(test.loads(stored, joint)).cells
    assert g.strip_labels() == f.strip_labels()
    # The page has no transcription. On a new request, exact native tiles
    # acquire their canonical reading from pixels as usual.
    assert all(c.text is None for c in independent(doc).cells)
    assert all(c.text == joint.known(c) == prev.text for c, prev in zip(g.cells, f.cells, strict=True))
    assert stored == wire
    return dict(
        kind=key,
        policy=pg.policy or "ordinary",
        language=lang,
        tap="before" if pre else "output",
        cells=len(g),
        unlabelled=sum(c.text is None for c in g.cells),
        ink=g.fingerprint,
        untouched=stored == wire,
        page=test.fingerprint(doc),
        bytes=len(doc),
        reloaded=test.fingerprint(stored),
        emitted=test.fingerprint(wire),
        same_as_evaluation=summary.get("gpu_replay"),
    )


def main(parent):
    start = perf_counter()
    cg = test.cpu()
    out = OUT / "browser.json"
    dest = test.questions.LOCAL / "ink-sheets"
    assert __debug__ and not dest.exists() and not out.exists() and test.sha(PARENT) == parent
    release = test.read(PARENT)
    data = [
        c for c in test.records(release["score"], release["recount"], release["readings"]) if c[1] == 0
    ]
    assert len(data) == 3
    joint = test.native()
    rows, errors = [], []
    with TemporaryDirectory(dir=test.questions.LOCAL) as name, sync_playwright() as pw:
        folder = Path(name)
        browser = pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        ctx = browser.new_context(offline=False)
        remote = ctx.new_page()
        sandbox = browser.new_context(offline=True)
        offline = sandbox.new_page()
        try:
            for page in (remote, offline):
                page.set_default_timeout(30000)
                page.on("pageerror", lambda e: errors.append(type(e).__name__))
            remote.add_init_script(test.HOOK)
            sample = remote.goto(test.URL + "/ink")
            assert sample.ok and sample.body() == (OUT / "ink-only.html").read_bytes()
            render(remote, unpack(sample.body()))
            for policy in ("path", "mass", ""):
                page = Page(remote, policy)
                try:
                    for record in data:
                        row = obtain(page, *record, joint, folder, offline)
                        rows.append(row)
                        print(row["policy"], row["kind"], row["tap"], row["cells"], flush=True)
                finally:
                    page.close()
        finally:
            sandbox.close()
            ctx.close()
        assert not errors and len(rows) == 9
        folder.rename(dest)
    dependencies = (
        "radial/stream_desk.py",
        "radial/stream_visible_desk.py",
        "radial/stream_ink_sheet.py",
        "radial/desk/desk.js",
        "radial/desk/index.html",
        "radial/desk/desk.css",
        "research/check_stream_absent_browser.py",
        "research/check_stream_drawing_desk.py",
        "research/check_stream_visible_drawing.py",
        "research/check_stream_ink_browser.py",
        "research/audit_stream_ink_sheet.py",
        str(OUT / "ink-only.html"),
    )
    test.write(
        out,
        dict(
            parent=parent,
            files={p: test.sha(p) for p in dependencies},
            cases=rows,
            total=sum(c["cells"] for c in rows),
            driver=test.receipt(cg, start),
        ),
    )
    print(test.sha(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
