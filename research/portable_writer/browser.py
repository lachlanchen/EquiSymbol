"""Verify the installed file in an offline browser, with no inference helper."""

from io import BytesIO
from pathlib import Path
from time import perf_counter
import json
import sys

from PIL import Image
from radial.ilm.tokens import vocabulary
from playwright.sync_api import sync_playwright
from equisymbol.paired_stream import PairedStrip
from research.open_reading import browser as optical
from research.ink_translation import book, browser as previous
from equisymbol.ink_translation.reading import Input
from . import study as s, site, emit
from .study import c, trained


def wait(pg):
    pg.wait_for_function(
        "() => !document.getElementById('run').disabled", timeout=90000
    )


def pull(pg, name):
    with pg.expect_download() as res:
        pg.locator("#" + name).click()
    value = res.value
    raw = Path(value.path()).read_bytes()
    value.delete()
    return raw


def operate(pg, cmd, button="run", reject=False):
    if cmd:
        pg.locator("[data-op='" + cmd + "']").click()
    start = perf_counter()
    pg.locator("#" + button).click()
    wait(pg)
    elapsed = perf_counter() - start
    if reject:
        assert (
            pg.locator("#status").get_attribute("role") == "alert"
            and not pg.locator("#buttons").is_visible()
        )
        return dict(rejected=True), None, None
    assert pg.locator("#status").get_attribute("role") == "status", pg.locator(
        "#status"
    ).inner_text()[:70]
    assert pg.locator("#out").is_visible() and pg.locator("#buttons").is_visible()
    v = json.loads(pg.locator("#trace").text_content())
    if cmd:
        assert v["operation"] == cmd
    source = pull(pg, "saveInput")
    output = pull(pg, "save")
    a, b = PairedStrip.loads(source), PairedStrip.loads(output)
    assert len(a) == v["source"]["marks"] and len(b) == v["glyphs"]
    assert (a.original.fingerprint, a.reading.fingerprint) == (
        v["source"]["pixels"],
        v["source"]["reading"],
    )
    assert b.reading.fingerprint == v["answer_pixels"]
    assert pg.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    return (
        dict(
            v,
            source_eqr=c.digest(source),
            response_eqr=c.digest(output),
            wall_s=elapsed,
        ),
        source,
        output,
    )


def add(pg, name, buf, target="file"):
    pg.locator("#" + target).set_input_files(optical.named(name, buf))
    wait(pg)
    field = "#file_name" if target == "file" else "#question"
    pg.wait_for_function(
        "([id,label])=>{let e=document.querySelector(id);return (e.value||e.textContent)===label}",
        arg=[field, name],
    )


def shots(pg, label, pipe, assets):
    result = {}

    def capture(key):
        pg.evaluate("window.scrollTo(0,0)")
        assets[label + "-" + key + ".png"] = pg.screenshot(full_page=True)

    pg.locator("#example").click()
    pg.locator("#preview").wait_for()
    wait(pg)
    z, packet, out = operate(pg, "translate")
    assert z["complete"] and len(z["parts"]) == 1 and not z["parts"][0]["edits"]
    assert pg.locator("#plain").inner_text().strip() == pipe.ink.display(out).strip()
    result["printed_note"] = z
    capture("note")
    assets[label + "-note.eqr"] = packet
    assets[label + "-written.eqr"] = out
    png = pull(pg, "savePNG")
    assets[label + "-result.png"] = png
    with Image.open(BytesIO(png)) as p:
        raw = p.convert("RGBA")
    for i, tile in enumerate(PairedStrip.loads(out).reading.cells):
        x = 12 + (i % 28) * 36
        y = 12 + (i // 28) * 40
        assert tile.rgba == raw.crop((x, y, x + 32, y + 32)).tobytes()
    command = "图书馆星期天几点关门？"
    pg.locator("#reuse").click()
    pg.locator("#question").fill(command)
    answer, reopened, reply = operate(pg, "answer")
    assert PairedStrip.loads(reopened) == PairedStrip.loads(out)
    first, end = answer["first"], answer["end"]
    for name in ("original", "reading"):
        assert (
            getattr(PairedStrip.loads(out), name).cells[first:end]
            == getattr(PairedStrip.loads(reply), name).cells
        )
    result["question"] = answer | dict(asked=command, reply=pipe.ink.display(reply))
    assets[label + "-quotation.eqr"] = reply
    capture("question")
    pg.locator("#clear").click()
    add(pg, "written.eqr", out)
    z, _, again = operate(pg, "read")
    assert PairedStrip.loads(out) == PairedStrip.loads(again)
    result["saved"] = z

    # Images, saved readings and token addresses must enter through the same glyph layer.
    pg.locator("#clear").click()
    add(pg, "note.eqr", packet)
    k, _, second = operate(pg, "translate")
    assert PairedStrip.loads(out) == PairedStrip.loads(second)
    result["packet"] = k
    stream = pull(pg, "saveReading")
    input_ink = PairedStrip.loads(packet)
    pg.locator("#clear").click()
    add(pg, "note.eqg", stream)
    k, _, third = operate(pg, "translate")
    assert PairedStrip.loads(out) == PairedStrip.loads(third)
    result["glyphs"] = k
    pg.locator("#clear").click()
    pg.locator("#text").fill(site.NOTE)
    k, typed, typed_out = operate(pg, "translate")
    result["typed"] = k
    seq = PairedStrip.loads(typed)
    if seq.reading.fingerprint == input_ink.reading.fingerprint:
        assert PairedStrip.loads(typed_out) == PairedStrip.loads(out)
    pg.locator("#clear").click()
    add(pg, "addresses.json", json.dumps(vocabulary().encode(site.NOTE)).encode())
    k, encoded, reply = operate(pg, "translate")
    assert seq == PairedStrip.loads(encoded)
    assert PairedStrip.loads(typed_out) == PairedStrip.loads(reply)
    result["tokens"] = k
    pg.locator("#clear").click()
    pg.locator("#text").fill(previous.PASSAGE)
    k, _, _ = operate(pg, "translate")
    assert len(k["parts"]) > 1
    result["long"] = k
    pg.locator("#clear").click()
    pg.locator("#text").fill("Tome and date")
    k, e, _ = operate(pg, "read")
    pg.locator("#inspect").click()
    pg.locator("#slot").evaluate(
        "(node)=>{node.value=2;node.dispatchEvent(new Event('input'));}"
    )
    pg.locator("#newCell").fill("i")
    z, z1, z2 = operate(pg, None, "apply")
    assert pg.locator("#readback").text_content() == "Time and date"
    a, b = PairedStrip.loads(e), PairedStrip.loads(z1)
    assert a.original.fingerprint == b.original.fingerprint and b == PairedStrip.loads(
        z2
    )
    assert [
        i
        for i, (x, y) in enumerate(zip(a.reading.cells, b.reading.cells, strict=True))
        if x != y
    ] == [1]
    result["edit"] = z
    pg.locator("#clear").click()
    odd = optical.custom()
    add(pg, "shape.eqr", odd.eqr)
    k, _, readback = operate(pg, "read")
    assert PairedStrip.loads(readback) == odd
    result["shape"] = k
    add(pg, "broken.eqr", out[:-1] + bytes([out[-1] ^ 1]))
    operate(pg, "read", reject=True)
    pg.locator("#clear").click()
    return result


def real(pg, doc, ex):
    captured = []
    used = {}
    for (row, raw, _), output in zip(
        emit.sources(ex), s.rows(doc, emit.RECORDS), strict=True
    ):
        panel = row["panel"]
        if used.get(panel, 0) >= 4:
            continue
        used[panel] = used.get(panel, 0) + 1
        pg.locator("#clear").click()
        add(pg, "img.png", raw)
        target = output["fresh"]
        proof, source, reply = operate(
            pg, "translate", reject=target["status"] != "ready"
        )
        if target["status"] == "ready":
            assert (
                c.digest(source) == target["source"]
                and c.digest(reply) == target["output"]
            )
            assert all(
                proof[key] == target[key] for key in ("parts", "unknown", "complete")
            )
        captured.append(
            dict(
                panel=panel,
                photo=row["photo"],
                index=row["order"],
                expected=target.get("output"),
                source=proof.get("source_eqr"),
                response=proof.get("response_eqr"),
                rejected=proof.get("rejected", False),
            )
        )
    assert len(captured) == 8
    return captured


def main(pin):
    t, b = s.begin(
        "browser",
        c.check(s.path("site"), pin),
        s.R / "browser.py",
        s.R / "site.py",
        s.R / "emit.py",
        trained.R / "browser.py",
        trained.R / "book.py",
        "research/open_reading/browser.py",
        "radial/ilm/tokens.py",
        *emit.SOURCE,
        "equisymbol/paired_stream.py",
    )
    release = s.read("site", pin)
    path = s.file(release, site.NAME).resolve()
    summary = s.read("audit", release["audit"])
    doc = s.read("outputs", summary["outputs"])
    ex = s.read("export", release["export"])
    pipe = Input(c.read(trained.file(trained.read("book", ex["book"]), book.FILE)))
    assets = {}
    checks = {}
    with sync_playwright() as runner:
        browser = runner.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-extensions",
                "--disable-background-networking",
            ],
        )
        try:
            version = browser.version
            for phone in (False, True):
                tag = "phone" if phone else "desktop"
                context = browser.new_context(
                    accept_downloads=True,
                    offline=True,
                    viewport=dict(
                        width=390 if phone else 1440, height=844 if phone else 1020
                    ),
                    device_scale_factor=1,
                    is_mobile=phone,
                    has_touch=phone,
                    service_workers="block",
                )
                try:
                    pg = context.new_page()
                    errors = []
                    traffic = []
                    pg.on("pageerror", lambda v: errors.append(str(v)))
                    pg.on("request", lambda x: traffic.append(x.url.split(":", 1)[0]))
                    pg.set_default_timeout(45000)
                    t0 = perf_counter()
                    pg.goto(path.as_uri(), timeout=90000)
                    wait(pg)
                    opened = perf_counter() - t0
                    print(tag, "ready", round(opened, 3), flush=True)
                    demos = shots(pg, tag, pipe, assets)
                    actual = real(pg, doc, ex)
                    assert not errors and not (set(traffic) - {"file", "blob", "data"})
                    checks[tag] = dict(
                        demos=demos, originals=actual, transport=traffic, load_s=opened
                    )
                    print(tag, len(demos), len(actual), flush=True)
                finally:
                    context.close()
        finally:
            browser.close()
    assert checks["desktop"]["originals"] == checks["phone"]["originals"]
    for k in ("note.eqr", "written.eqr", "quotation.eqr"):
        assert assets["desktop-" + k] == assets["phone-" + k]
    emitdir = s.A / "examples"
    emitdir.mkdir(exist_ok=True)
    released = {}
    for k, raw in assets.items():
        where = emitdir / k
        if not where.exists():
            c.install(where, lambda g: g.write(raw))
        released[k] = c.sha(c.check(where, c.digest(raw)))
    gate = release["decision"]
    s.finish(
        "browser",
        t,
        b,
        site=pin,
        export=release["export"],
        audit=release["audit"],
        browsers=checks,
        version=version,
        install=gate["pending_application"],
        screens=all(
            gate[k] for k in ("pending_application", "coverage", "interaction")
        ),
        original_cases=len(checks["desktop"]["originals"]),
        assets=released,
        external=0,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
