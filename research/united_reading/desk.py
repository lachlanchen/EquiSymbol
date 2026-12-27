"""Check a local Chromium session against a separate reader of the physical cuts."""

from base64 import b64decode
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from zipfile import ZipFile, ZipInfo

from PIL import Image
from playwright.sync_api import sync_playwright, expect
import torch

from equisymbol import leaf
from equisymbol.leaf import release, server
from equisymbol.visual_dialogue import print_run, reading
from radial.stream_folio import Glyph, png
from research.ink_span import desk_check as prior
from research.quote_desk.check import EDITS
from . import study as u
from .study import c, s, b

SOURCE = Path("equisymbol/leaf")
DESIGN = "d94c16ee738d3f44927158369f23b4178af89b997efd868e57ea54a5b5ea78a8"
OBS = "a98e81ebbad6394b8b0e13c25a5644baa5c9619c1f447cbab11d736dfbb171fc"
QUESTIONS = Path("equisymbol/quotes/desk.js")


def examples():
    items = QUESTIONS.read_text().split("const examples=")[1].split("];", 1)[0]
    # Trailing commas in the JavaScript array are optional.
    return json.loads(items.rstrip().rstrip(",") + "]")


def decode(report, files):
    assert json.loads(files["reading.json"]) == report
    assert {k: c.digest(v) for k, v in files.items() if k != "reading.json"} == report[
        "hashes"
    ]
    assert report["model"]["audit"] == release.AUDIT
    if report["status"] != "complete":
        assert "answer.png" not in files and "answer.eqg" not in files
        return None
    details = report["decision"]
    if report["task"] == "choose":
        positions = details["answer_boxes"]
        boxes = details["source_boxes"]
        assert details["choice"] + 1 == report["ordinal"]
        assert files["choice-%d.eqg" % report["ordinal"]] == files["answer.eqg"]
    else:
        positions = details["places"]
        a, k = details["span"]
        boxes = details["passage"][a:k]
        assert details["eqg"] == c.digest(files["answer.eqg"]) and details[
            "png"
        ] == c.digest(files["answer.png"])
    assert boxes == report["boxes"]
    marks = reading.opaque(files["answer.eqg"])
    with Image.open(BytesIO(files["answer.png"])) as sheet:
        assert print_run.recover(sheet, positions) == marks
    with Image.open(BytesIO(files["source.png"])) as original:
        mask = Image.new("L", original.size, 255)
        for site, bit in zip(boxes, marks.cells, strict=True):
            crop = original.crop(site)
            assert Glyph.from_image(crop) == bit
            mask.paste(crop.convert("L"), tuple(site))
        return mask


def same(a, b):
    return all(a.get(f) == b.get(f) for f in ("answer.png", "answer.eqg"))


def command(src, directory, reference):
    args = [
        sys.executable,
        "-m",
        "equisymbol.leaf",
        "--study",
        "--passage",
        src[0],
        "--ask",
        src[1],
        "--out",
        str(directory),
    ]
    for option in src[2:]:
        args += ["--option", option]
    report = json.loads(subprocess.check_output(args, text=True))
    files = {p.name: p.read_bytes() for p in directory.iterdir()}
    decode(report, files)
    return same(reference, files)


def calls(url, browser, folder, zipper):
    page = browser.new_page(
        viewport={"width": 1310, "height": 940}, locale="zh-CN", accept_downloads=True
    )
    page.set_default_timeout(17000)
    issues = []
    page.on("pageerror", lambda error: issues.append(str(error)))
    page.on(
        "request",
        lambda req: issues.append("external")
        if req.url.startswith(("http:", "https:")) and not req.url.startswith(url)
        else None,
    )
    rows = []
    images = {}
    anchors = {}

    def open_page(query=""):
        page.goto(url + query)
        page.locator("#go:enabled").wait_for()
        assert "85.8M" in page.inner_text("#mode")

    def photo(name):
        page.evaluate("document.fonts.ready.then(()=>true)")
        assert page.evaluate(
            "document.documentElement.scrollWidth <= window.innerWidth"
        )
        target = folder / (name + ".png")
        page.screenshot(path=target, full_page=True)
        images[name] = c.sha(target)

    def clear():
        page.click("#clear")
        assert page.is_hidden("#result")

    def write(p, q, options=()):
        clear()
        page.fill("#passage", p)
        page.fill("#ask", q)
        if options:
            page.click("#alternatives summary")
            page.fill("#options", "\n".join(options))

    def send(label, *, gold=None, choice=None, expected=200):
        with page.expect_response(url + "read") as event:
            page.click("#go")
        reply = event.value
        assert reply.status == expected, (label, reply.status)
        page.locator("#go:enabled").wait_for()
        if expected != 200:
            assert page.is_hidden("#result")
            return
        payload = reply.json()
        record = payload["report"]
        files = {
            key: b64decode(v, validate=True) for key, v in payload["files"].items()
        }
        mask = decode(record, files)
        result = dict(
            label=label,
            task=record["task"],
            status=record["status"],
            glyphs=len(record["boxes"]),
            hashes=record["hashes"],
            ms=record["ms"],
        )
        if gold is not None:
            quoted, ok = prior.grade(mask, page.input_value("#passage"), gold)
            result.update(answer=quoted, correct=bool(ok) if gold else False)
        if choice is not None:
            result.update(
                choice=record.get("ordinal"),
                correct=(record.get("ordinal") == choice + 1),
            )
        rows.append(result)
        for key, raw in files.items():
            zipper.writestr(ZipInfo(label + "/" + key), raw)
        if mask is not None:
            expect(page.locator("#result")).to_be_visible()
            page.wait_for_function(
                "document.getElementById('answer').naturalWidth > 0 && document.getElementById('selection').naturalWidth > 0"
            )
        else:
            assert page.is_hidden("#result")
        return files

    def load(key, name, blob, kind="application/octet-stream"):
        page.set_input_files(
            "#" + key + "-file", dict(name=name, mimeType=kind, buffer=blob)
        )
        expect(page.locator("#" + key + "-attachment")).to_contain_text(name)

    open_page()
    initial = examples()
    assert len(initial) == 4
    for i, (p, q, q2) in enumerate(initial):
        old, new, want, missing = EDITS[i]
        assert p.count(old) == 1
        for tag, passage, ask, answers in (
            ("original", p, q, prior.LABELS[i][0]),
            ("other", p, q2, prior.LABELS[i][1]),
            ("edit", p.replace(old, new), q, want),
            ("absent", p, missing, ()),
        ):
            write(passage, ask)
            files = send(tag + str(i), gold=answers)
            if not i and tag == "original":
                anchors["quote"] = files
                photo("first")
                for ext in ("eqg", "png"):
                    name = f"answer.{ext}"
                    with page.expect_download() as event:
                        page.click('[data-file="' + name + '"]')
                    assert event.value.path().read_bytes() == files[name]
                page.click("#reuse")
                assert page.is_hidden("#result")
                expect(page.locator("#passage-attachment")).to_contain_text(
                    "answer.eqg"
                )
                page.fill("#ask", q)
                send("reuse")
            if not i and tag == "edit":
                photo("edit")
    p, q, _ = initial[0]
    variants = {}
    for kind in ("tokens", "photo", "glyphs"):
        write(p, q)
        for key, value in [("passage", p), ("ask", q)]:
            blob = prior.flavors(value)[kind]
            if kind == "tokens":
                load(
                    key,
                    key + ".json",
                    json.dumps(list(map(int, blob))).encode(),
                    "application/json",
                )
            elif kind == "photo":
                load(key, key + ".png", blob, "image/png")
            else:
                load(key, key + ".eqg", blob)
        files = send("input-" + kind)
        variants[kind] = same(anchors["quote"], files)

    def bigger(blob):
        with Image.open(BytesIO(blob)) as im:
            return png(
                im.resize(
                    (im.width * 3 // 2, im.height * 3 // 2), Image.Resampling.LANCZOS
                )
            )

    write("", q)
    load(
        "passage", "screenshot.png", bigger(anchors["quote"]["source.png"]), "image/png"
    )
    send("camera")
    photo("camera")
    standard = c.read(b.A / "notices.json", OBS)
    open_page("?lang=en")
    for i, row in enumerate(standard):
        p, q, options = row["p"], row["q"], row["options"]
        for rev in (False, True):
            order = options[::-1] if rev else options
            if not i and not rev:
                page.click("#sample")
                assert (
                    page.input_value("#passage") == p and page.input_value("#ask") == q
                )
                page.click("#alternatives summary")
                page.fill("#options", "\n".join(order))
            else:
                write(p, q, order)
            files = send(
                ("reverse" if rev else "choice") + str(i),
                choice=order.index(options[row["correct"]]),
            )
            if i == 0 and not rev:
                anchors["choice"] = files
                photo("choice")
                page.set_viewport_size(dict(width=390, height=844))
                photo("mobile")
                page.set_viewport_size(dict(width=1310, height=940))
    a = anchors["choice"]
    for name, mode in [
        ("source.png", "image/png"),
        ("sheet.eqs", "application/octet-stream"),
    ]:
        if name not in a:
            variants[name] = None
            continue
        clear()
        load("passage", name, a[name], mode)
        files = send("reopen-" + name, choice=standard[0]["correct"])
        variants[name] = same(a, files)
    clear()
    load("passage", "larger.png", bigger(a["source.png"]), "image/png")
    send("camera-choice", choice=standard[0]["correct"])
    write("", standard[0]["q"], standard[0]["options"])
    load("passage", "mixed.png", prior.flavors(standard[0]["p"])["photo"], "image/png")
    send("mixed", choice=standard[0]["correct"])
    # Damage the framing of an actual downloaded glyph stream.
    write("", "问")
    load("passage", "broken.eqg", anchors["quote"]["answer.eqg"][:5])
    send("bad", expected=400)
    assert not issues, issues
    page.close()
    return dict(
        records=rows, images=images, parity=variants, downloads=2, rejected=True
    ), anchors


def main(pin):
    torch.set_num_threads(1)
    assert pin == release.AUDIT
    t, h = u.begin(
        "desk",
        u.path("recount"),
        u.path("result"),
        u.R / "desk.py",
        u.A / "desk.md",
        b.A / "notices.json",
        QUESTIONS,
        s.R / "desk_check.py",
        Path("research/quote_desk/check.py"),
        *sorted(x for x in SOURCE.iterdir() if x.is_file()),
        Path("equisymbol/united.py"),
        Path("equisymbol/camera_intervals.py"),
        *b.model_files(),
        Path("equisymbol/branches/sheet.py"),
        Path("equisymbol/branches/exchange.py"),
    )
    c.check(u.A / "desk.md", DESIGN)
    c.check(b.A / "notices.json", OBS)
    assert u.read("recount", pin)["verified"]
    loaded = leaf.restore(study=True)
    core = loaded.reader.model
    assert core is loaded.reader.choices.model
    assert (
        core.language is loaded.adaptive.language
        and core.optical is loaded.adaptive.optical
    )
    assert sum(p.numel() for p in [*core.parameters(), *core.buffers()]) == 85836590
    with TemporaryDirectory() as session:
        run = Path(session) / "leaf"
        run.mkdir()
        with server.Application(loaded, 0) as app, ZipFile(
            run / "outputs.zip", "x"
        ) as z:
            th = Thread(target=app.serve_forever, daemon=True)
            th.start()
            try:
                with sync_playwright() as tool:
                    browser = tool.chromium.launch(
                        headless=True,
                        args=[
                            "--disable-gpu",
                            "--disable-dev-shm-usage",
                            "--disable-background-networking",
                        ],
                    )
                    try:
                        report, anchors = calls(
                            "http://" + app.host + "/", browser, run, z
                        )
                    finally:
                        browser.close()
            finally:
                app.shutdown()
                th.join(5)
                assert not th.is_alive()
        with socket.socket() as test:
            assert test.connect_ex(("127.0.0.1", app.server_port)) != 0
        item = c.read(b.A / "notices.json", OBS)[0]
        cli = dict(
            quote=command(examples()[0][:2], Path(session) / "plain", anchors["quote"]),
            choice=command(
                [item["p"], item["q"], *item["options"]],
                Path(session) / "choices",
                anchors["choice"],
            ),
        )
        raw = c.sha(run / "outputs.zip")
        shutil.copytree(run, u.A / "leaf")
    totals = {}
    for key in ("original", "other", "edit", "absent", "choice", "reverse"):
        z = [row for row in report["records"] if row["label"].startswith(key)]
        totals[key] = dict(n=len(z), correct=sum(x["correct"] for x in z))
    status = Counter(r["status"] for r in report["records"])
    print(totals, "modes", report["parity"], "cli", cli, flush=True)
    u.emit(
        "desk",
        t,
        h,
        verified=pin,
        storage=loaded.stamp,
        archive=raw,
        scores=totals,
        cli=cli,
        status=status,
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
