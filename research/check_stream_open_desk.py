"""Test the live reader, in-page swaps, PNG-only re-entry, and independent CLI."""

from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json

from playwright.sync_api import sync_playwright
from radial.stream_selection_base import lexicon
from radial.stream_open_desk import DECISION, BIND
from radial.stream_folio import Folio
from radial.stream_ink_sheet import unpack
from radial.stream_intermediate import open_observations
from radial.stream_exchange import loads
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import write, sha
from research.check_stream_reading_desk import ui, SITE, data, digest, recover, wait, snap

BASE = Path("evidence/stream-v1/open-print")
PUBLIC = BASE / "interface"
HOME = Path(".local/stream-v1/open-print/interface")
EXAMPLES = BASE.parent / "visual-selection/attention/transfer/examples"
BODY = Path("research/check_stream_open_desk.py")
FILES = [
    BODY,
    *(
        Path("radial") / k
        for k in (
            "stream_open_desk.py",
            "stream_reading_desk.py",
            "stream_desk.py",
            "stream_open_print.py",
            "read_glyphs.py",
            "desk/reading.html",
            "desk/reading.css",
            "desk/reading.js",
        )
    ),
]


def step(pg, use):
    with pg.expect_response(ui.URL + "/api/glyph") as event:
        use()
    r = event.value
    rows = [json.loads(s) for s in r.body().splitlines()]
    assert r.ok and rows and rows[0].get("event") == "glyphs", str(rows[-1])[:400]
    assert all(it["event"] != "error" for it in rows), str(rows[-1])[:300]
    wait(pg)
    d = rows[0]["details"]
    slots = d["layout"]["characters"] if d.get("layout") else d["assigned"]
    assert pg.locator("#spelling").text_content() == "".join(c for c in slots if c is not None)
    assert pg.locator("#spelling img").count() == slots.count(None)
    if len(rows) > 1:
        assert rows[-1]["event"] == "answer"
        assert pg.locator("#returned > img").count() == rows[-1]["data"]["answer"]["cells"]
    return rows


def original(pg, joint, label, packet):
    raw = data(packet["eqg"])
    recovered = joint.read(loads(raw, joint)).cells
    assert len(recovered) == packet["cells"]
    recover(pg, label + ".eqg", raw)
    html = data(packet["html"])
    recover(pg, label + ".html", html)
    assert unpack(html).strip_labels() == recovered.strip_labels()
    return recovered


def threshold(pg, value):
    pg.locator("#lineMinimum").evaluate(
        "(e,k)=>{e.value=k;e.dispatchEvent(new Event('change'))}", str(value)
    )


def verify(pg, joint, d):
    expected = original(pg, joint, "source", d["capture"])
    mat = data(d["observation"])
    assert digest(mat) == d["matrix"]
    recover(pg, "source.eqr", mat)
    tensor = open_observations(expected, BIND, mat)
    assert tensor.shape == (len(expected), 384)
    view = d["layout"]
    values = joint.read(loads(data(view["eqg"]), joint)).cells
    recover(pg, "reading.eqg", data(view["eqg"]))
    assert len(values) == len(view["positions"]) == len(view["characters"])
    for cell, i, c in zip(values.cells, view["positions"], view["characters"], strict=True):
        if c is None:
            assert cell.anonymous() == expected.cells[i].anonymous()
        else:
            assert joint.known(cell) == c
    return expected, tensor


def panels(pg, joint, folder):
    print("paper", flush=True)
    d = step(pg, lambda: pg.goto(SITE + "?example=paper&sensor=scalar&lang=zh"))[0]["details"]
    assert d["policy"] == "scalar" and not d["changed"]
    page, tensor = verify(pg, joint, d)
    pg.evaluate("window.saved=null")
    pg.locator("#savePaper").evaluate("a=>a.click()")
    filename, bytes_ = pg.evaluate("window.saved")
    assert filename == "page.png"
    paper = bytes(bytes_)
    (folder / "page.png").write_bytes(paper)
    snap(pg, folder / "read.png", (1330, 918))
    snap(pg, folder / "mobile.png", (408, 852))
    pg.locator("#edit > summary").click()
    pg.locator("#from").fill("2")
    x = step(pg, pg.locator("#replace").click)[0]["details"]
    assert x["changed"] == [0] and x["capture"] == d["capture"] and x["used"] != d["used"]
    _, edited = verify(pg, joint, x)
    assert edited[0].equal(tensor[1]) and edited[1:].equal(tensor[1:])
    initial = step(pg, pg.locator("#revert").click)[0]["details"]
    assert initial == d
    payload = dict(name="swap.eqr", mimeType="application/octet-stream", buffer=data(x["observation"]))
    imported = step(pg, lambda: pg.locator("#matrixFile").set_input_files(payload))[0]["details"]
    assert imported == x
    assert step(pg, pg.locator("#revert").click)[0]["details"] == d
    pics = step(pg, lambda: threshold(pg, 100))[0]["details"]
    q, _ = verify(pg, joint, pics)
    assert q == page and pics["layout"]["image_only"] and pics["matrix"] == d["matrix"]
    snap(pg, folder / "raw.png", (1366, 925))
    assert step(pg, lambda: threshold(pg, 0))[0]["details"] == d
    aug = step(pg, lambda: pg.locator("#rule").select_option("illustrated"))[0]["details"]
    verify(pg, joint, aug)
    assert aug["policy"] == "illustrated" and aug["threshold"] == 0.0
    return dict(
        input=digest(paper),
        initial=page.fingerprint,
        slot_count=len(page),
        estimates=digest(json.dumps(d["layout"]["characters"], ensure_ascii=False).encode()),
        layout=page.take(d["layout"]["positions"]).strip_labels().fingerprint,
        only_images=len(pics["layout"]["image_only"]),
        matrix=d["matrix"],
        after_swap=x["matrix"],
        edited_first_only=True,
        imported=True,
        reverted=True,
        illustrated=digest(json.dumps(aug["layout"]["characters"], ensure_ascii=False).encode()),
    )


def opaque(pg, joint, folder):
    print("unencoded", flush=True)
    view = step(pg, lambda: pg.goto(SITE + "?example=ink&lang=zh"))[0]["details"]
    witness = original(pg, joint, "source", view["capture"])
    original_html = pg.request.get(ui.URL + "/ink").body()
    assert witness.strip_labels() == unpack(original_html).strip_labels()
    if view["policy"] != "exact":
        view = step(pg, lambda: pg.locator("#rule").select_option("exact"))[0]["details"]
    assert view["exact"].count(None) > 0
    assert view["assigned"].count(None) == view["exact"].count(None)
    snap(pg, folder / "anonymous.png", (1372, 940))
    return dict(
        count=len(witness),
        unlisted=view["exact"].count(None),
        file=digest(original_html),
        observed=witness.fingerprint,
    )


def answer(pg, joint, folder, tag, reader):
    print("request", tag, reader, flush=True)
    url = SITE + "?example=" + tag + "&pointer=" + reader + "&lang=" + ("en" if tag == "solar" else "zh")
    pg.goto(url)
    wait(pg)
    assert pg.locator("#pointer").input_value() == reader and not pg.locator("#reply").is_visible()
    rows = step(pg, pg.locator("#run").click)
    d = rows[-1]["data"]
    v = rows[0]["details"]
    origin = original(pg, joint, "source", v["capture"])
    expected = Folio.join([(EXAMPLES / (tag + "-source-000.png")).read_bytes()])
    assert origin.strip_labels() == expected.strip_labels()
    assert d["reader"] == reader
    result = original(pg, joint, "answer", d["answer"])
    ids = d.get("original_positions") or list(range(d["left"], d["right"]))
    assert result.strip_labels() == origin.take(ids).strip_labels()
    edge = recover(pg, "answer.edge", data(d["edges"]))
    out = tag + "-" + reader
    if reader == "glyphs":
        expected = Folio.join([(EXAMPLES / (tag + "-answer-000.png")).read_bytes()])
        assert result.strip_labels() == expected.strip_labels()
    snap(pg, folder / (out + ".png"), (1340, 922))
    reentry = step(pg, pg.locator("#again").click)[0]["details"]
    loop = original(pg, joint, "source", reentry["capture"])
    assert result.strip_labels() == loop.strip_labels()
    return dict(
        task=tag,
        reader=reader,
        edge=digest(edge),
        indices=ids,
        count=len(result),
        answer=result.strip_labels().fingerprint,
        source=origin.strip_labels().fingerprint,
        reentry=True,
    )


def main():
    start = perf_counter()
    cg = cpu()
    if (
        not __debug__
        or sha(BASE / "verification.json") != DECISION
        or HOME.exists()
        or (PUBLIC / "browser.json").exists()
    ):
        raise ValueError("Need the original decision and a new run")
    (_, joint) = lexicon()
    errors = []
    pins = {str(p): sha(p) for p in FILES}
    with TemporaryDirectory(dir=HOME.parent) as tmp:
        p = Path(tmp)
        with sync_playwright() as pw:
            browser = pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
            context = browser.new_context(
                accept_downloads=False, viewport={"width": 1340, "height": 964}
            )
            try:
                pg = context.new_page()
                pg.add_init_script(ui.HOOK)
                pg.set_default_timeout(20000)
                pg.on("pageerror", lambda e: errors.append(str(e)))
                ext = pg.request.get(ui.URL + "/api/model").json()["desk"]["extensions"]
                assert ext["reading_layer"]["open_print"]["evidence"] == DECISION
                report = dict(bindings=pins, decision=DECISION, version=browser.version)
                report["requests"] = [
                    answer(pg, joint, p, tag, m)
                    for m in ("glyphs", "complete")
                    for tag in ("solar", "river")
                ]
                report["raw"] = opaque(pg, joint, p)
                report["page"] = panels(pg, joint, p)
                assert not errors, errors
            finally:
                context.close()
        assert pins == {str(f): sha(f) for f in FILES}
        report["files"] = {f.name: sha(f) for f in sorted(p.iterdir())}
        report["cost"] = receipt(cg, start)
        p.rename(HOME)
    dst = PUBLIC / "browser.json"
    write(dst, report)
    print("live", sha(dst), report["page"]["slot_count"], report["raw"], flush=True)


if __name__ == "__main__":
    main()
