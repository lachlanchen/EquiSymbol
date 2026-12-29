"""Exercise both editions over the local UI. Scans and dialogue stay private."""

from base64 import b64decode
from pathlib import Path
from time import monotonic
from zipfile import ZipFile
from io import BytesIO
import sys

from playwright.sync_api import sync_playwright
from PIL import Image

from equisymbol.document_eye import history, history_release, pages
from research.reading_conversation import browser as ui
from . import study as h, serve, emit
from .study import c


FOLLOW = "Which character seems to be the heading on this page? Use the printed page and explain your uncertainty."


def nominations(questions, rows, tag):
    for edition in h.BOOKS:
        seen = False
        for i, question in enumerate(questions):
            if (
                question["kind"] != "direct"
                or question["print"] != "standard"
                or question["edition"] != edition
            ):
                continue
            answer = rows[i]["responses"][tag]
            decision = answer["selections"]["own_all"]
            if not seen or decision["answer"]:
                yield i, question, answer
                seen = True
            if decision["answer"]:
                break
        assert seen


def blobs(locator):
    return locator.evaluate_all("""async rows=>Promise.all(rows.map(async el=>{
        if(!el.complete||!el.naturalWidth||!el.src.startsWith('blob:')) throw Error('image');
        const body=await (await fetch(el.src)).arrayBuffer(), a=new Uint8Array(body);
        let s='';
        for(let i=0;i<a.length;i+=8192)s+=String.fromCharCode(...a.slice(i,i+8192));
        return btoa(s);
    }))""")


def verify_visible(tab, card, files, data):
    info = data["citation"]
    if info is None:
        assert card.locator(".history-cells,.discuss-page").count() == 0
        assert card.locator(".warning").is_visible()
        return
    assert str(info["number"]) in tab.locator("#where").text_content()
    assert info["book"] in tab.locator("#where").text_content()
    assert b64decode(blobs(tab.locator("#sample"))[0]) == files["original.png"]
    keys = []
    for i, row in enumerate(data["source"]["items"]):
        keys.append(f"drawing-{i}.png")
        if row["strip"] is not None:
            keys.append(f"label-{i}.png")
    assert [b64decode(x) for x in blobs(card.locator(".history-cells img"))] == [
        files[k] for k in keys
    ]
    for name in ["history.eqg", "history.png"]:
        with tab.expect_download() as dl:
            card.locator('.actions a[download="' + name + '"]').first.click()
        download = dl.value
        assert download.suggested_filename == name
        assert Path(download.path()).read_bytes() == files[name]
        download.delete()


def replay(browser, reading, archive, system, issues, folder):
    cases = []
    follow = None
    table = system["decision"]
    tick = monotonic()
    for i, question, answer in nominations(reading[0], reading[1], table["model"]):
        tab = ui.open_tab(browser, issues, question["edition"] == h.BOOKS[1])
        tab.locator("#action").select_option("plates")
        tab.locator("#edition").select_option(question["edition"])
        tab.locator("#words").fill(question["text"])
        payload, files = ui.click(tab, fresh=True)
        data = payload["record"]
        assert payload["continuation"] is None and data["release"] == table
        assert data["request"] == answer["question"]
        serve.compare(data["selection"], answer["selections"]["own_all"])
        counted = serve.check_one(
            history.runtime.Envelope(data, files), reading[2], archive
        )
        leaf = folder / f"plate-{i}.png"
        ui.capture(tab, leaf)
        card = tab.locator("article").last
        verify_visible(tab, card, files, data)
        cases.append(
            dict(
                i=i,
                edition=question["edition"],
                page=data["citation"]["number"] if data["citation"] else None,
                status=data["selection"]["status"],
                ink=c.sha(leaf),
                outputs=data["sha256"],
                checked=counted,
                seconds=payload["seconds"],
            )
        )
        if data["citation"] and follow is None:
            card.locator(".discuss-page").click()
            assert tab.locator("#action").input_value() == "discuss"
            tab.locator("#words").fill(FOLLOW)
            raw, replied = ui.click(tab, fresh=True)
            assert raw["record"]["page"] and "page.png" in replied
            citation = raw["record"]["citation"]
            assert citation["raster"] == data["citation"]["rgb"]
            assert citation["rgb"] == raw["record"]["page"]["rgb"]
            assert citation["pdf"] == data["citation"]["original"]
            assert citation["number"] == data["citation"]["number"]
            assert citation["book"] in tab.locator("#where").inner_text()
            with Image.open(BytesIO(files["original.png"])) as a, Image.open(
                BytesIO(replied["page.png"])
            ) as b:
                assert history.ink.visual_hash(a) == history.ink.visual_hash(b)
            ui.capture(tab, folder / "question.png")
            with (folder / "question.json").open("xb") as f:
                import json

                f.write(json.dumps(raw, ensure_ascii=False, allow_nan=False).encode())
            follow = dict(
                i=i,
                page=pages.sha(files["original.png"]),
                reply=c.sha(folder / "question.json"),
                screenshot=c.sha(folder / "question.png"),
                outputs=raw["record"]["sha256"],
                seconds=raw["seconds"],
                stop=raw["record"]["answer"]["stop"],
            )
        tab.close()
    assert bool(follow) == any(r["page"] for r in cases)
    return dict(cases=cases, question=follow, wall_s=monotonic() - tick)


def main(pin):
    stage = "workstation"
    t, bind = h.begin(
        stage,
        h.path("deployment"),
        h.R / "browse.py",
        h.R / "serve.py",
        ui.__file__,
        "tools/ilm",
        h.S / "history_release.py",
        h.S / "book_plates.py",
        h.S / "citation.py",
        *(h.S / ("room." + ext) for ext in ["html", "css", "js", "py"]),
    )
    service = h.read("deployment", pin)
    assert service["recount"] == history_release.RECOUNT
    ledger = serve.open_original(service["recount"])
    folder = h.W / "browser"
    folder.mkdir(mode=0o700)
    issues = []
    with ZipFile(h.file(ledger[3], emit.IMAGES)) as ar, sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            result = replay(browser, ledger, ar, service, issues, folder)
        finally:
            browser.close()
    assert not issues, issues
    h.publish(stage, t, bind, deployment=pin, **result)


if __name__ == "__main__":
    main(*sys.argv[1:])
