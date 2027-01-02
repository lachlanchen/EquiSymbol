"""A reader answers two ordinary questions in the public page and the offline download."""

from __future__ import annotations

from pathlib import Path
import sys
import json
import os
from time import perf_counter
from tempfile import TemporaryDirectory
from urllib.request import urlopen
import fitz
from playwright.sync_api import sync_playwright
from radial.stream_folio import Folio
from equisymbol.paired_stream import PairedStrip
from research.open_reading import browser as ui
from research.visual_dialogue import common as c

PDF = "78fa3d67468a544ef39e56a4d5f1721c6976c9c786996b4f1954fecd4730b3f4"
RULE = "6c8b24357781c028a8eac4f51cab3bbf48e2d3834a00126ea78056cc208c0c60"
SITE = "e736cd095bfacb5ab89cf73558ee0e61471fa980852e6228c7c1ccc7c6968e70"
URL = "https://lachlan.lazying.art/EquiSymbol/"
D = c.BASE / "paper-caption"
CODE = Path("research/paper_caption")
W = c.HOME / "paper-caption"
CASES = ("image", "text", "picture_stream", "typed_stream", "counterfactual")


def caption(path):
    with fitz.open(c.check(path, PDF)) as doc:
        assert len(doc) == 63
        sheet = doc[5]
        hits = [
            b
            for b in sheet.get_text("blocks")
            if b[4].startswith("Table 1:") and "24 GPUs" in b[4] and "96 GPUs" in b[4]
        ]
        assert len(hits) == 1
        box = fitz.Rect(hits[0][:4]) + (-2, -2, 2, 2)
        image = sheet.get_pixmap(matrix=fitz.Matrix(3, 3), clip=box, alpha=False)
        lines = hits[0][4].splitlines()
        assert len(lines) == 4
        return " ".join(lines), image.tobytes("png"), list(box)


def reversed_counts(pair, text):
    assert text.count("24 GPUs") == text.count("96 GPUs") == 1
    a, b = text.index("24 GPUs"), text.index("96 GPUs")
    assert 0 <= a < a + 2 < b <= len(pair) - 2 and len(pair) == len(text)
    seq = list(range(len(pair)))
    seq[a : a + 2], seq[b : b + 2] = seq[b : b + 2], seq[a : a + 2]
    output = PairedStrip(
        *(Folio(tuple(v.cells[i] for i in seq)) for v in (pair.original, pair.reading))
    )
    assert output.select(a, a + 2) == pair.select(b, b + 2)
    assert output.select(b, b + 2) == pair.select(a, a + 2)
    return output


def ask(index):
    return f"How many GPUs did they use for Phase {index}?"


def correct(value, phase, case):
    k = phase - 1
    assert k in (0, 1)
    if case == "counterfactual":
        k = 1 - k
    target = ("24", "96")[k]
    return value in (target, target + " GPUs")


def prepare(pg, page, question=None):
    ui.click(pg, "clear")
    if pg.locator("html").get_attribute("lang") != "en":
        ui.click(pg, "language")
    if pg.locator("#check").is_checked():
        ui.click(pg, "check")
    if isinstance(page, str):
        ui.click(pg, "p-mode-text")
        pg.locator("#p-text").fill(page)
    elif isinstance(page, bytes):
        ui.deposit(pg, "p", ui.named("source.png", page))
    else:
        ui.deposit(pg, "p", ui.named("reading.eqr", page.read_bytes()))
    if question:
        ui.click(pg, "q-mode-text")
        pg.locator("#q-text").fill(question)


def receive(pg, button, archive):
    t = perf_counter()
    ui.click(pg, button)
    pg.wait_for_function("""()=>!document.getElementById('ask').disabled &&
      (!document.getElementById('reading').hidden || document.getElementById('note').classList.contains('error'))""")
    dt = perf_counter() - t
    msg = pg.locator("#note.error")
    if msg.count():
        return {"error": msg.inner_text()[:100], "seconds": dt}, None, ""
    info = json.loads(pg.locator("#stats").text_content())
    data = ui.download(pg, "pair").path().read_bytes()
    item = PairedStrip.loads(data)
    assert info["marks"] == len(item)
    assert (
        info["original_sha256"] == item.original.fingerprint
        and info["reading_sha256"] == item.reading.fingerprint
    )
    record(archive.parent, archive.name, data)
    ui.same(item, PairedStrip.loads(item.eqr))
    text = pg.locator("#written").text_content()
    assert text == "".join(
        ui.lexicon().known(mark) or "\ufffc" for mark in item.reading.cells
    )
    bounds = [info.get(k) for k in ("from_zero", "end_exclusive")]
    return (
        dict(
            seconds=dt,
            marks=len(item),
            packet=c.digest(data),
            same_serialization=data == item.eqr,
            original=item.original.fingerprint,
            reading=item.reading.fingerprint,
            bounds=bounds,
        ),
        item,
        text,
    )


def record(dir, name, raw):
    if not raw:
        return
    path = dir / name
    if path.exists():
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)


def test_view(pg, folder, values):
    scanned = {}
    manifests = {}
    for source, req in values.items():
        prepare(pg, req)
        rec, stream, seen = receive(pg, "scan", folder / (source + ".eqr"))
        if stream is None:
            manifests[source] = rec
            continue
        scanned[source] = stream
        rec.update(identical=seen == values["text"], visible=c.digest(seen.encode()))
        manifests[source] = rec
    assert scanned.get("text") and manifests["text"]["identical"]
    changed = reversed_counts(scanned["text"], values["text"])
    record(folder, "changed.eqr", changed.eqr)
    outcomes = []
    for case in CASES:
        view = {
            "counterfactual": folder / "changed.eqr",
            "typed_stream": folder / "text.eqr",
            "picture_stream": folder / "image.eqr" if "image" in scanned else None,
            **values,
        }[case]
        observed = (
            changed
            if case == "counterfactual"
            else scanned.get("image" if case in ("image", "picture_stream") else "text")
        )
        for idx in (1, 2):
            base = dict(
                case=case, phase=idx, correct=False, located=False, restored=False
            )
            if view is None:
                outcomes.append(dict(base, unavailable=True))
                continue
            prepare(pg, view, ask(idx))
            key = f"{case}-{idx}"
            data, answer, literal = receive(pg, "ask", folder / (key + ".eqr"))
            base.update(data)
            if answer is not None:
                record(folder, key + ".txt", literal.encode())
                base.update(
                    text=literal
                    if literal in ("24", "96", "24 GPUs", "96 GPUs")
                    else None,
                    value_sha=c.digest(literal.encode()),
                    correct=correct(literal, idx, case),
                )
                a, b = data["bounds"]
                if (
                    observed
                    and a is not None
                    and b is not None
                    and 0 <= a < b <= len(observed)
                ):
                    base["located"] = observed.select(a, b) == answer
                if (
                    case == "image"
                    and idx == 1
                    or case == "counterfactual"
                    and idx == 2
                ):
                    pg.screenshot(path=str(folder / (key + ".png")), full_page=True)
                ui.click(pg, "again")
                pg.locator("#p-file").wait_for(state="visible")
                reload, reused, _ = receive(
                    pg, "scan", folder / (key + "-reopened.eqr")
                )
                base.update(restored=(reused == answer), reopened=reload)
            print(
                folder.name,
                case,
                idx,
                base.get("text"),
                base["correct"],
                base["located"],
                base["restored"],
                flush=True,
            )
            outcomes.append(base)
    return dict(
        extractions=manifests,
        answers=outcomes,
        swap=c.digest(changed.eqr),
        hits=sum(x["correct"] for x in outcomes),
        verified=sum(x["restored"] and x["located"] for x in outcomes),
    )


def run(folder, label, browser, url, assets, values, save=None):
    out = folder / label
    out.mkdir()
    mobile = save is None
    ctx, pg, queries, errors = ui.view(browser, mobile, mobile)
    pg.set_default_timeout(100000)
    seen = []
    blocked = []

    def verify(route):
        target = route.request.url
        if target.startswith(("file:", "blob:", "data:")):
            return route.continue_()
        if target not in assets or route.request.method != "GET" or mobile:
            blocked.append(c.digest(target.encode()))
            return route.abort()
        if target.endswith(".eqm"):
            # The saved HTML contains the exact bytes that this browser loaded.
            # Verify those before submitting the first page. Forward the model
            # request directly instead of relaying 52 MB through the test pipe.
            return route.continue_()
        start = perf_counter()
        with urlopen(target, timeout=75) as r:
            data = r.read()
            assert r.status == 200 and c.digest(data) == assets[target]
            seen.append(
                dict(
                    file=target.split("/")[-1],
                    bytes=len(data),
                    sha=c.digest(data),
                    seconds=perf_counter() - start,
                )
            )
        route.fulfill(
            status=200,
            body=data,
            content_type="text/html; charset=utf-8"
            if target.endswith(".html")
            else "application/octet-stream",
        )

    ctx.route("**/*", verify)
    try:
        pg.goto(url, wait_until="domcontentloaded", timeout=120000)
        if not mobile:
            pg.locator("#p-text").fill("Private-pass-378254")
            started = perf_counter()
            ui.download(pg, "save").save_as(save)
            proof = ui.verify_html(
                pg, save, assets[next(x for x in assets if x.endswith(".eqm"))]
            )
            model_url = next(x for x in assets if x.endswith(".eqm"))
            expected = c.check(
                Path("docs") / model_url.split("/")[-1], assets[model_url]
            )
            seen.append(
                dict(
                    file=expected.name,
                    bytes=expected.stat().st_size,
                    sha=assets[model_url],
                    seconds=perf_counter() - started,
                    timing="save button through model verification",
                )
            )
            print("verified downloads", flush=True)
        else:
            proof = None
        result = test_view(pg, out, values)
        assert (
            not errors
            and not blocked
            and (not queries if mobile else set(a[1] for a in queries) == set(assets))
        )
        return dict(result, web=seen, offline=proof, errors=errors, denied=blocked)
    finally:
        ctx.close()


def main(pin, pdf=None):
    os.umask(0o077)
    assert pin == RULE
    t = c.start()
    target = D / "result.json"
    assert not target.exists() and int(c.cost(t)["memory.max"]) <= 3 << 30
    assert len(os.sched_getaffinity(0)) == 1
    here = c.BASE / "coherent-reading" / "site.json"
    spec = c.read(here, SITE)
    bindings = c.pins(
        [
            c.check(D / "protocol.md", RULE),
            here,
            CODE / "__init__.py",
            CODE / "read.py",
            "tests/test_paper_caption.py",
            "research/open_reading/browser.py",
            "research/visual_dialogue/common.py",
            "equisymbol/paired_stream.py",
        ]
    )
    assets = {
        URL + "read-page.html": spec["files"]["read-page.html"],
        URL + spec["spec"]["file"]: spec["spec"]["sha"],
    }
    raw, png, box = caption(
        Path(pdf or "../ImagizedLanguageModel/artifacts/puro_2b_sources/puro-2b-v2.pdf")
    )
    W.mkdir(exist_ok=False, mode=0o700)
    (W / "paragraph.png").write_bytes(png)
    values = dict(image=png, text=raw)
    with TemporaryDirectory(dir=W) as sub, sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-extensions",
                "--disable-background-networking",
            ],
        )
        try:
            version = browser.version
            save = Path(sub).absolute() / "offline.html"
            live = run(
                W, "desktop", browser, URL + "read-page.html", assets, values, save
            )
            off = run(W, "mobile", browser, save.as_uri(), assets, values)
        finally:
            browser.close()
    parity = sum(
        all(
            a.get(k) == b.get(k)
            for k in (
                "packet",
                "bounds",
                "correct",
                "case",
                "phase",
                "restored",
                "located",
                "error",
            )
        )
        for a, b in zip(live["answers"], off["answers"], strict=True)
    )
    assert (
        len(live["answers"]) == 10
        and sum(p.stat().st_size for p in W.rglob("*") if p.is_file()) < 1 << 30
    )
    print("parity", parity)
    c.verify(bindings)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0" and cost["wall_s"] < 600
    print(
        "result",
        c.save(
            target,
            dict(
                verified=True,
                prior_serialization="c06ba4bcba55457562e6177e83374e7676f417d96e83c1e747bcd6d203a08e64",
                prior_timeout="5864e1ee0b6e657d8a04a8f357aab7e4ea2ad4964582a14da518f5631c408dbb",
                bindings=bindings,
                cost=cost,
                browser=version,
                pdf=PDF,
                page=6,
                box=box,
                reading=c.digest(raw.encode()),
                picture=c.digest(png),
                live=live,
                offline=off,
                parity=parity,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
