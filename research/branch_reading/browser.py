"""Operate the loopback reader and verify all original marks and both question modes."""

from base64 import b64decode
from io import BytesIO
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Thread

from PIL import Image
from playwright.sync_api import sync_playwright
import torch

from equisymbol.branches import forms, sheet, desk
from equisymbol.branches.__main__ import AUDIT
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon, vocabulary
from radial.stream_folio import png
from . import study as b
from .study import c

DEMO = "cbb7b2db30dc928cdf69e0c14b3a19b7b3918dad5a9b2b9f84e9fc12a1cb2c40"


def trial(url, app, run):
    page = app.new_page(
        viewport=dict(width=1300, height=910), locale="zh-CN", accept_downloads=True
    )
    page.set_default_timeout(14000)
    issues = []
    page.on("pageerror", lambda x: issues.append(str(x)))
    data = json.loads((b.A / "notices.json").read_bytes())
    ledger = []
    shots = {}

    def open_page(route):
        page.goto(url + route)
        page.locator("#send:enabled").wait_for()
        assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")

    def capture(name):
        screen = run / (name + ".png")
        page.evaluate("document.fonts.ready.then(()=>true)")
        assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
        page.screenshot(path=screen, full_page=True)
        shots[screen.name] = c.sha(screen)

    def read(name, i, face, action="#send", large=False):
        with page.expect_response(url + "choice") as event:
            page.click(action)
        assert event.value.ok, event.value.status
        page.locator("#send:enabled").wait_for()
        page.locator("#reply").wait_for()
        assert not issues, issues
        r = event.value.json()
        assert r["status"] == "complete"
        row = data[i]
        f = {k: b64decode(v, validate=True) for k, v in r["outputs"].items()}
        trace = json.loads(f["reading.json"])
        assert (
            trace["reader"]["arm"] == "full"
            and trace["ordinal"] == r["ordinal"] == trace["choice"] + 1
        )
        assert trace["ordinal"] <= len(row["options"])
        assert trace["files"] == {
            k: c.digest(v) for k, v in f.items() if k != "reading.json"
        }
        original, adapt = sheet.reopen(f["sheet.eqs"])
        assert png(original) == f["page.png"]
        printed, bands = forms.print_page([row["p"], row["q"], *row["options"]], face)
        if large:
            printed = printed.resize(
                (printed.width * 3 // 2, printed.height * 3 // 2),
                Image.Resampling.LANCZOS,
            )
        assert f["page.png"] == png(printed) and adapt == large
        ink = Carrier.receive(lexicon(), f["answer.eqg"]).ink
        surface = Image.open(BytesIO(f["answer.png"])).convert("RGB")
        assert trace["source_boxes"] == r["boxes"]
        for mark, src, dst in zip(
            ink.cells, r["boxes"], trace["answer_boxes"], strict=True
        ):
            assert (
                printed.crop(src).convert("RGB").tobytes()
                == mark.original().convert("RGB").tobytes()
                == surface.crop(dst).tobytes()
            )
        if not large:
            assert trace["bands"] == [list(v) for v in bands]
        folder = run / name
        folder.mkdir()
        for k, v in f.items():
            (folder / k).write_bytes(v)
        ledger.append(
            dict(
                name=name,
                number=i + 1,
                view=face,
                large=large,
                ordinal=r["ordinal"],
                hit=row["correct"] == trace["choice"],
                ms=r["ms"],
                hashes={k: c.digest(v) for k, v in f.items()},
            )
        )
        assert page.locator("#ordinal").is_visible()
        return f

    open_page("choose")
    for i in range(8):
        page.click("#example")
        a = read(f"square-{i+1}", i, 0)
        if not i:
            capture("first")
            for tag, k in zip(
                ("png", "eqg", "page", "stream", "record"),
                ("answer.png", "answer.eqg", "page.png", "sheet.eqs", "reading.json"),
                strict=True,
            ):
                with page.expect_download() as got:
                    page.click("#" + tag)
                assert got.value.path().read_bytes() == a[k]
            page.check("#cuts")
            capture("cuts")
            page.uncheck("#cuts")
            assert read("reopened", 0, 0, "#again") == a
        if i == 1:
            capture("second")
    for i in range(8):
        if not i:
            open_page("choose?lang=en")
            page.check("#style")
        page.click("#example")
        read(f"proportional-{i+1}", i, 1)
    f = run / "square-1"
    first = {p.name: p.read_bytes() for p in f.iterdir()}

    def load_paper(data, marker):
        page.set_input_files("#picker", data)
        page.wait_for_function(
            "s=>document.getElementById('filename').textContent===s", arg=marker
        )

    for file, name in (("sheet.eqs", "glyphs"), ("page.png", "image")):
        load_paper(f / file, file)
        assert read(name, 0, 0) == first
    fields = [data[0]["p"], data[0]["q"], *data[0]["options"]]
    ids = [vocabulary().encode(q) for q in fields]
    load_paper(
        dict(
            name="ids.json",
            mimeType="application/json",
            buffer=json.dumps(ids).encode(),
        ),
        "ids.json",
    )
    assert read("tokens", 0, 0) == first
    big = Image.open(f / "page.png")
    large = big.resize(
        (big.width * 3 // 2, big.height * 3 // 2), Image.Resampling.LANCZOS
    )
    load_paper(
        dict(name="screen.png", mimeType="image/png", buffer=png(large)), "screen.png"
    )
    read("camera", 0, 0, large=True)
    page.set_viewport_size(dict(width=390, height=844))
    capture("mobile")
    # Real browser saved sheet with a damaged packet. The last answer must disappear.
    broken = bytearray(first["sheet.eqs"])
    broken[-1] ^= 1
    load_paper(
        dict(
            name="broken.eqs", mimeType="application/octet-stream", buffer=bytes(broken)
        ),
        "broken.eqs",
    )
    with page.expect_response(url + "choice") as event:
        page.click("#send")
    assert event.value.status == 400
    page.locator("#send:enabled").wait_for()
    assert page.is_hidden("#reply") and not issues
    page.set_viewport_size(dict(width=1300, height=910))
    page.click("#quote")
    page.locator("#send:enabled").wait_for()
    page.click("#example")
    with page.expect_response(url + "read") as event:
        page.click("#send")
    quote = event.value.json()
    assert event.value.ok and quote["status"] == "complete"
    page.locator("#reply").wait_for()
    page.locator('a[href^="/choose"]').last.click()
    page.locator("#send:enabled").wait_for()
    assert not issues
    assert len(ledger) == 21
    total = {
        m: sum(e["hit"] for e in ledger if e["name"].startswith(m + "-"))
        for m in ("square", "proportional")
    }
    total["both"] = sum(
        u["hit"] and v["hit"]
        for u, v in zip(
            [e for e in ledger if e["name"].startswith("square-")],
            [e for e in ledger if e["name"].startswith("proportional-")],
            strict=True,
        )
    )
    return dict(
        confirmed=True,
        calls=len(ledger),
        choices=ledger,
        totals=total,
        quote=quote["status"],
        pictures=shots,
        damaged_rejected=True,
        downloads=5,
    )


def main():
    torch.set_num_threads(1)
    q = Path("equisymbol/quotes")
    t, h = b.begin(
        "browser",
        b.R / "browser.py",
        b.path("exchange"),
        b.A / "notices.json",
        *[
            b.S / k
            for k in (
                "sheet.py",
                "desk.py",
                "__main__.py",
                "exchange.py",
                "choice.html",
                "choice.css",
                "choice.js",
                "forms.py",
                "runtime.py",
            )
        ],
        *[q / k for k in ("__init__.py", "web.py", "desk.js", "desk.css", "desk.html")],
    )
    demo = b.read("exchange", DEMO)
    assert demo["proof"] == AUDIT
    # Exercise the localhost service in an isolated temporary browser profile.
    with TemporaryDirectory() as root, desk.opened(port=0, study=True) as server:
        work = Path(root) / "browser"
        work.mkdir()
        th = Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            with sync_playwright() as tool:
                app = tool.chromium.launch(
                    headless=True,
                    args=[
                        "--disable-gpu",
                        "--disable-dev-shm-usage",
                        "--disable-background-networking",
                    ],
                )
                try:
                    score = trial("http://" + server.host + "/", app, work)
                finally:
                    app.close()
        finally:
            server.shutdown()
            th.join(timeout=5)
            assert not th.is_alive()
        import shutil

        shutil.copytree(work, b.A / "browser")
    with socket.socket() as s:
        assert s.connect_ex(("127.0.0.1", server.server_port)) != 0
    b.emit("browser", t, h, release=demo["proof"], prior=DEMO, **score)
    print(score["totals"], flush=True)


if __name__ == "__main__":
    main()
