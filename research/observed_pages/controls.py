"""Check both picture controls against the same service's original HTTP responses."""

import sys
from io import BytesIO
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright
import ilm_client
from . import study as s, client
from .study import c
from research.reading_paper.browser import server
from research.reading_conversation import browser as b


def requests(grade):
    result = c.read(s.path("result"), grade)
    api = c.read(s.path("client"), result["client"])
    assert api["completed"] == 1920
    cases, questions = s.inputs(c.read(s.path("reserve"), api["reservation"]))
    saved = {}
    (n,) = api["files"]
    rows = c.consume(s.W / n, api["files"][n])
    for request, row in zip(s.plan(cases), rows, strict=True):
        assert all(row[k] == x for k, x in request.items())
        if row["side"] == "original":
            saved[row["mode"], row["index"]] = row
    out = []
    for dataset, _, _ in s.KINDS:
        sample = next(x for x in cases if x["dataset"] == dataset)
        pos = sample["index"]
        q = questions[pos]
        photo = s.img(sample["source"])
        with Image.open(BytesIO(photo)) as im:
            mt = im.get_format_mimetype()
        assert mt in ("image/png", "image/jpeg", "image/webp")
        upload = {"name": "page." + mt.split("/")[1], "mimeType": mt, "buffer": photo}
        assert c.digest(q) == sample["question"]
        for mode in ["wide", "guided"]:
            ref = saved[mode, pos]
            assert not ref["error"] and ref["files"]
            out.append((q, upload, ref))
    return out


def route(tab, mode, question, data):
    tab.locator("#reset").click()
    tab.locator("#action").select_option("discuss")
    bar = tab.locator("#pictureChoices")
    assert bar.is_hidden()
    text = tab.locator("#words")
    text.fill(question)
    tab.locator("#page").set_input_files(data)
    bar.wait_for()

    def button(k):
        return bar.locator('[data-route="' + k + '"]')

    assert button("discuss").get_attribute("aria-pressed") == "true"
    for k in (mode, "discuss", mode):
        button(k).click()
        assert tab.locator("#action").input_value() == k
        assert (
            text.input_value() == question
            and tab.locator("#filename").text_content() == data["name"]
        )
        assert bar.locator('[aria-pressed="true"]').count() == 1
        assert button(k).get_attribute("aria-pressed") == "true"
    assert bar.evaluate("el=>el.scrollWidth<=el.clientWidth+1")


def main(pid, grade):
    t, pins = s.begin(
        "controls",
        s.path("result"),
        s.path("client"),
        s.path("reserve"),
        *sorted(s.M.glob("*.py")),
        *(s.M / ("room." + ext) for ext in ("html", "css", "js")),
        *(
            Path(x)
            for x in (
                "research/reading_paper/browser.py",
                "research/reading_conversation/browser.py",
                "tools/ilm",
                "ilm_client.py",
            )
        ),
        s.R / "client.py",
    )
    seen, errors = [], []
    path = s.W / "interface"
    path.mkdir(mode=0o700, exist_ok=True)
    assert not path.is_symlink()
    inputs = requests(grade)
    check = server(pid, False)
    with sync_playwright() as p:
        app = p.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for narrow in (False, True):
                tab = b.open_tab(app, errors, narrow)
                layout = "phone" if narrow else "desktop"
                for question, upload, ref in inputs:
                    mode = ref["mode"]
                    route(tab, mode, question, upload)
                    dest = path / f'{layout}-{ref["serial"]:04d}'
                    before = dest.with_suffix(".input.png")
                    after = dest.with_suffix(".reply.png")
                    b.capture(tab, before)
                    raw, _ = b.click(tab, fresh=True)
                    assert not raw.get("continuation")
                    reply = ilm_client._checked(raw)
                    result = reply.record
                    assert (
                        result["mode"] == mode
                        and result["evidence"]["source"]["rgb"] == ref["picture"]
                    )
                    coords = client.rectangles(mode, result)
                    client.confirm(reply.picture, reply.glyphs, coords)
                    b.capture(tab, after)
                    seen.append(
                        dict(
                            serial=ref["serial"],
                            source=ref["source"],
                            question=ref["question"],
                            layout=layout,
                            mode=mode,
                            before=c.sha(before),
                            screen=c.sha(after),
                            ink=c.digest(reply.glyphs),
                            png=c.digest(reply.picture),
                            complete=reply.complete,
                            stop=reply.stop,
                            same=reply.stop == ref["stop"]
                            and reply.complete == ref["complete"]
                            and reply.text == ref["answer"]
                            and coords == ref["positions"]
                            and c.digest(reply.glyphs) == ref["files"]["ink"]
                            and c.digest(reply.picture) == ref["files"]["png"],
                        )
                    )
                    assert not errors
                tab.locator("#remove").click()
                assert tab.locator("#pictureChoices").is_hidden()
                tab.locator("#page").set_input_files(
                    dict(
                        name="notes.txt", mimeType="text/plain", buffer=b"A short note"
                    )
                )
                assert tab.locator("#pictureChoices").is_hidden()
                tab.close()
        finally:
            app.close()
    assert check == server(pid, False) and not errors and len(seen) == 16
    s.finish(
        "controls",
        t,
        pins,
        grade=grade,
        calls=seen,
        exact=sum(r["same"] for r in seen),
        verified=all(r["same"] for r in seen),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
