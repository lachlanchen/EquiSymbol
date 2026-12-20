"""Compare the packaged browser and CLI with the recorded reader, including abstentions."""

import base64
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
from zipfile import ZipFile

import cv2
import torch
from PIL import Image
from playwright.sync_api import sync_playwright

from equisymbol import excerpt_desk as desk
from radial.ilm.tokens import vocabulary, lexicon
from . import grade, seal
from .seal import src, c, d, app

RULE = d.E / "desk.md"
RESULT = d.E / "browser.json"
PRIVATE = d.W / "browser"
PAGES = (0, 32)
KINDS = {"drawing": "original", "type": "strip", "label": "strip"}


def pixels(raw):
    with Image.open(BytesIO(raw)) as pic:
        return pic.convert("RGBA")


def check(data, expected):
    card = data["record"]
    raw = {k: base64.b64decode(x, validate=True) for k, x in data["files"].items()}
    assert c.digest(raw["question.eqg"]) == c.digest(expected)
    assert card["files"] == {k: c.digest(x) for k, x in raw.items()}
    q = app.Carrier.receive(lexicon(), expected)
    assert q.ink.fingerprint == card["question"]
    assert desk.exchange.preview(q.ink) == raw["question.png"]
    upright = pixels(raw["page.png"])
    meta = card["camera"]
    assert list(upright.size) == meta["size"]
    rsp = card["response"]
    if rsp["stop"] != "complete":
        assert "answer.eqg" not in raw and "answer.png" not in raw
        assert not card["pieces"] and not rsp["runs"]
        return raw
    packet = app.Carrier.receive(lexicon(), raw["answer.eqg"])
    assert len(packet.ink) == rsp["length"]
    assert desk.exchange.preview(packet.ink) == raw["answer.png"]
    n = 0
    for part, run in zip(card["pieces"], rsp["runs"], strict=True):
        assert run == {k: part[k] for k in run} and part["start"] == n
        glyphs = app.Carrier.receive(lexicon(), raw[part["glyphs"]]).ink
        assert part["cells"] == len(glyphs) and part["image"] == glyphs.fingerprint
        assert packet.ink.cells[n : n + len(glyphs)] == glyphs.cells
        n += len(glyphs)
        key = KINDS[part["kind"]]
        item = meta["items"][part["address"]][key]
        assert part["box"] == item["box"]
        original = pixels(raw[part["original"]])
        cut = upright.crop(tuple(part["box"]))
        assert cut.size == original.size and cut.tobytes() == original.tobytes()
        if part["kind"] == "type":
            assert desk.exchange.preview(glyphs) == raw[part["file"]]
        else:
            assert len(glyphs) == 1 and glyphs.cells[0].rgba == cut.tobytes()
    assert n == len(packet.ink)
    return raw


def screenshot(page, out):
    page.wait_for_function(
        "Array.from(document.images).every(x=>!x.src || (x.complete && x.naturalWidth>0))"
    )
    page.evaluate("document.fonts.ready.then(()=>true)")
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    page.screenshot(path=str(out), full_page=True)


def button(ui, url):
    with ui.expect_response(url + "/page", timeout=35000) as wait:
        ui.locator("#ask").click()
    res = wait.value
    obj = res.json()
    ui.wait_for_function("!document.querySelector('#ask').disabled")
    return res.status, obj


def item(ui, url, content, kind="eqg", negative=False):
    ui.locator("#file").set_input_files(
        dict(
            name="prompt." + kind,
            mimeType={
                "eqg": "application/octet-stream",
                "json": "application/json",
                "png": "image/png",
            }[kind],
            buffer=content,
        )
    )
    ui.wait_for_function("document.querySelector('#query').readOnly")
    status, obj = button(ui, url)
    if negative:
        assert status == 422 and obj.get("error")
        assert (
            not ui.locator("#downloads").is_visible() and not ui.locator(".run").count()
        )
        return
    assert status == 200, obj.get("error")
    return obj


def download(ui, selector, expected):
    with ui.expect_download() as handle:
        ui.locator(selector).click()
    dl = handle.value
    assert dl.path().read_bytes() == expected
    dl.delete()


def probe(ui, url, tmp, stats):
    # Compare the four public question paths. Blank, malformed and foreign
    # symbols must never recover a previous reply via browser state.
    result = []
    for i in range(2):
        ui.locator('[data-example="0"]').click()
        text = ui.locator("#query").input_value()
        q = app.question(text)
        eqg = app.Carrier.make(lexicon(), q).payload
        status, first = button(ui, url)
        assert status == 200
        raw = check(first, eqg)
        stats["typed"] += 1
        if i == 0:
            screenshot(ui, tmp / "read.png")
            ui.set_viewport_size({"width": 390, "height": 844})
            screenshot(ui, tmp / "mobile.png")
            ui.set_viewport_size({"width": 1280, "height": 940})
        else:
            screenshot(ui, tmp / "other.png")
        ui.locator("#trace > summary").click()
        download(ui, "#again", eqg)
        ui.locator("#trace > summary").click()
        tokens = json.dumps(
            dict(vocabulary="native", ids=vocabulary().encode(text))
        ).encode()
        for kind, content in (("json", tokens), ("eqg", eqg)):
            response = item(ui, url, content, kind)
            assert check(response, eqg) == raw
            for k in ("plan", "question", "pieces", "response"):
                assert response["record"][k] == first["record"][k]
            stats[kind] += 1
        photo = raw["question.png"]
        seen = app.question(photo)
        image = item(ui, url, photo, "png")
        check(image, app.Carrier.make(lexicon(), seen).payload)
        stats["image"] += 1
        a, b = first["record"], image["record"]
        result.append(
            dict(
                typed=len(q),
                optical=len(seen),
                identical_ink=a["question"] == b["question"],
                same_decision=(a["plan"]["location"], a["plan"]["units"])
                == (b["plan"]["location"], b["plan"]["units"]),
                same_response=a["response"] == b["response"],
                same_packet=raw.get("answer.eqg")
                == base64.b64decode(image["files"].get("answer.eqg", "")),
            )
        )
        item(ui, url, b"not a packet", negative=True)
        stats["rejected"] += 1
        ui.locator("#lang").click()
    return result


def cli(tmp, inp, query, pin, expected):
    tests = tmp / "request.eqg"
    tests.write_bytes(query)
    command = [
        sys.executable,
        "-m",
        "equisymbol.excerpt_desk",
        "--result",
        pin,
        "--experimental",
        "answer",
        str(inp),
        "--glyphs",
        str(tests),
        "--out",
        str(tmp / "reply"),
    ]
    t = perf_counter()
    subprocess.run(command, stdout=subprocess.PIPE, check=True, timeout=180)
    elapsed = perf_counter() - t
    saved = c.read(tmp / "reply/reply.json")
    del saved["seconds"]
    assert saved == {k: v for k, v in expected["record"].items() if k != "seconds"}
    for f, digest in saved["files"].items():
        c.check(tmp / "reply" / f, digest)
    return elapsed


def run(pin, rule):
    tick = c.start()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    c.check(RULE, rule)
    card = c.read(grade.RESULT, pin)
    approval = seal.authorize(card["freeze"])
    if RESULT.exists() or PRIVATE.exists():
        raise FileExistsError(RESULT)
    bindings = c.pins(
        [
            grade.RESULT,
            RULE,
            d.R / "browser.py",
            d.R / "seal.py",
            src.OUT,
            seal.FREEZE,
            "equisymbol/excerpt_desk.py",
            *sorted(desk.UI.glob("*.*")),
            "equisymbol/lightbox.py",
            "equisymbol/visual_workspace.py",
            c.M / "exchange.py",
            "radial/stream_unified.py",
            "radial/stream_capture.py",
        ]
    )
    t = perf_counter()
    reader, about = desk.load(pin, experimental=True)
    restore = perf_counter() - t
    assert about["result"] == card["accepted"]
    cases = []
    for (source, frame, rows), (old, i, batch) in zip(
        seal.panels(approval), src.prompts(approval["bindings"]), strict=True
    ):
        assert (frame["prior"], frame["page"]) == (old, i)
        if i in PAGES:
            inp = c.check(d.plates.available(source), source["png"])
            cases.append((frame, inp, rows, batch))
    assert len(cases) == 4
    stats = Counter()
    extras = Counter()
    times = []
    clicked = 0
    errors = []
    first = None
    with TemporaryDirectory(dir=d.W) as area:
        tmp = Path(area) / "records"
        tmp.mkdir()
        with desk.serve(
            reader, about, example=cases[0][1].read_bytes()
        ) as http, sync_playwright() as pw, ZipFile(src.H / src.ARCHIVE) as archive:
            actor = Thread(target=http.serve_forever)
            actor.start()
            try:
                browser = pw.chromium.launch(
                    headless=True,
                    args=["--disable-gpu", "--disable-background-networking"],
                )
                ui = browser.new_page(viewport={"width": 1280, "height": 940})
                ui.on("pageerror", lambda e: errors.append(str(e)))
                ui.goto(http.url + "/excerpts?lang=zh&example=1")
                ui.wait_for_selector("#leaf:not([hidden])")
                for index, (frame, inp, rows, batch) in enumerate(cases):
                    if index:
                        ui.locator("#scan").set_input_files(inp)
                        ui.wait_for_selector("#leaf:not([hidden])")
                        ui.wait_for_function("!document.querySelector('#ask').disabled")
                    for j, (expected, q) in enumerate(zip(rows, batch, strict=True)):
                        packet = app.Carrier.make(lexicon(), q).payload
                        t = perf_counter()
                        obj = item(ui, http.url, packet)
                        times.append(perf_counter() - t)
                        r = obj["record"]
                        assert r["source"] == frame["source"] and r["reader"] == about
                        raw = check(obj, packet)
                        assert (
                            r["question"] == expected["ink"]
                            and r["plan"] == expected["plan"]
                        )
                        wanted = dict(expected["paired"])
                        addr = wanted.pop("packet")
                        assert r["response"] == wanted
                        if addr is not None:
                            assert archive.read(addr + ".eqg") == raw["answer.eqg"]
                            stats["packets"] += 1
                        assert ui.locator(".run").count() == len(r["pieces"])
                        stats["runs"] += len(r["pieces"])
                        stats["prior" if frame["prior"] else "fresh"] += 1
                        if not frame["prior"] and j in (6, 7, 22, 23):
                            screenshot(ui, tmp / f"{frame['page']}-{j}.png")
                        if j == 6 and index == 0:
                            first = (inp, packet, pin, obj)
                        if len(r["pieces"]) >= 2 and not clicked:
                            ui.locator(".run").nth(1).click()
                            assert (
                                ui.locator(".run").nth(1).get_attribute("aria-pressed")
                                == "true"
                            )
                            for selector, key in [
                                ("#stream", "answer.eqg"),
                                ("#preview", "answer.png"),
                                (
                                    ".runs figure:nth-child(2) a:first-of-type",
                                    r["pieces"][1]["original"],
                                ),
                            ]:
                                download(ui, selector, raw[key])
                                stats["downloads"] += 1
                            clicked = 1
                    if index == 0:
                        optical = probe(ui, http.url, tmp, extras)
                    print("browser", index, dict(stats), flush=True)
                browser.close()
                assert not errors, errors
            finally:
                http.shutdown()
                actor.join()
        assert stats["prior"] == 16 and stats["fresh"] == 60 and stats["downloads"] == 3
        cold = cli(tmp, *first)
        c.verify(bindings)
        meta = dict(
            result=pin,
            rule=rule,
            bindings=bindings,
            reader=about,
            checked=stats,
            extras=extras,
            optical=optical,
            median_wall_s=median(times),
            restore_s=restore,
            cli_s=cold,
            private={
                str(p.relative_to(tmp)): c.sha(p)
                for p in sorted(tmp.rglob("*"))
                if p.is_file()
            },
            cost=c.cost(tick),
        )
        tmp.rename(PRIVATE)
    print("verified", c.save(RESULT, meta), stats, extras, optical, meta["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
