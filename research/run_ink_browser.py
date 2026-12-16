"""Exercise the installed visual answer editor, comparing actual drawn pixels.

The service may already be running. Never spawn a listener in this check.
The published screenshots use only the public inputs specified below.
"""

from __future__ import annotations
from base64 import b64decode
from io import BytesIO
import sys
from time import perf_counter
from urllib.request import urlopen

import numpy as np
import orjson
from PIL import Image
from playwright.sync_api import sync_playwright

from research import check_ink_desk as desk
from research.check_ink_launch import LAUNCH, OPTIONS
from research.check_ilm_pipeline import ASK, PASSAGE, print_it
from research.check_ilm_workspace_web import BASE, status
from research.stream_legend import write, read, sha
from radial.ilm.tokens import vocabulary
from radial.stream_folio import png
from radial.stream_ink_sheet import unpack

RESULT = desk.PUBLIC / "web.json"
PRIVATE = desk.LOCAL / "web"


def payload(row):
    return {k: v for k, v in row.items() if k != "timing"}


def compare_canvas(page, row):
    # Atlas previews are downsampled. Check the entire visible raster and
    # the separate lossless stream, without optical re-interpretation.
    ordered = []
    for doc in (row["prior"], row.get("answer")):
        if not doc or not doc["count"]:
            continue
        with Image.open(BytesIO(b64decode(doc["atlas"]))) as im:
            source = np.asarray(im.convert("RGB"))
        assert doc["side"] == 48
        for i in range(doc["count"]):
            y, x = divmod(i, doc["columns"])
            ordered.append(source[y * 48 : y * 48 + 48, x * 48 : x * 48 + 48])
    painted = page.locator("#writing .mark canvas").evaluate_all("""cells=>cells.map(
      c=>c.toDataURL("image/png").split(",")[1])""")
    for cell, png_bytes in zip(ordered, painted, strict=True):
        with Image.open(BytesIO(b64decode(png_bytes))) as img:
            assert np.array_equal(cell, np.asarray(img.convert("RGB")))
    if row.get("answer", {}).get("count"):
        f = unpack(b64decode(row["answer"]["file"]))
        assert f.fingerprint == row["answer"]["fingerprint"]
    return len(painted)


def main(seal):
    t = perf_counter()
    cg = desk.src.bounds(8, False)
    registration = desk.qd.checked(LAUNCH, seal)
    assert sha(OPTIONS) == registration["catalogue"] and status() == registration["model"]
    assert not RESULT.exists()
    PRIVATE.mkdir(parents=True, exist_ok=False)
    for field in ("old_pages", "pages"):
        for url, value in registration["loaded"][field].items():
            with urlopen(BASE + url, timeout=10) as r:
                assert desk.sha256(r.read()).hexdigest() == value
    photos = {}
    summary = []
    errors = []

    def screenshot(p, key, public=False):
        dest = (desk.PUBLIC if public else PRIVATE) / (key + ".png")
        p.evaluate("document.fonts.ready.then(()=>true)")
        assert p.evaluate("document.body.scrollWidth <= innerWidth")
        p.screenshot(path=dest, full_page=True, animations="disabled")
        with Image.open(dest) as img:
            photos[key] = dict(sha256=sha(dest), size=img.size, published=public)

    with sync_playwright() as w:
        browser = w.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        version = browser.version
        try:
            for lang, width, height in (("en", 1380, 940), ("zh", 390, 844)):
                page = browser.new_page(viewport=dict(width=width, height=height), accept_downloads=True)
                page.set_default_timeout(75000)
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.on(
                    "request",
                    lambda r: errors.append("external")
                    if not r.url.startswith((BASE + "/", "data:", "blob:"))
                    else None,
                )
                target = BASE + "/writer?sample=translation&writer=Shared&lang=" + lang
                with page.expect_response(BASE + "/api/glyph") as future:
                    page.goto(target)
                catalogue = orjson.loads(future.value.body().strip().splitlines()[-1])
                assert catalogue["profiles"] == registration["profiles"]
                page.locator("#write:enabled").wait_for()
                assert page.locator("#question").input_value() == desk.QUESTION
                assert page.locator("#model option:checked").inner_text() == "Shared"
                page.locator("#limit").select_option("48")

                def collect(name, action, match=None, expect_error=False):
                    with page.expect_response(BASE + "/api/glyph") as rr:
                        action()
                    response = rr.value
                    out = orjson.loads(response.body().strip().splitlines()[-1])
                    page.locator("#write:enabled").wait_for()
                    if expect_error:
                        assert "error" in out and page.locator("#error").is_visible()
                        summary.append(dict(language=lang, name=name, rejected=True))
                        return
                    assert "error" not in out and page.locator("#error").is_hidden()
                    assert response.ok and out["event"] in ("inkwriter", "inkstrip")
                    data = PRIVATE / (lang + "-" + name + ".json")
                    write(data, out)
                    if match:
                        expected = read(desk.LOCAL / match)
                        assert payload(out) == payload(expected)
                    j = compare_canvas(page, out)
                    summary.append(
                        dict(
                            language=lang,
                            name=name,
                            count=j,
                            response=sha(data),
                            profile=out.get("profile"),
                            sha=out.get("answer", {}).get("fingerprint"),
                            stop=out.get("answer", {}).get("stop"),
                            reference=match,
                            seconds=out.get("timing"),
                        )
                    )
                    return out

                if lang == "en":
                    for group in ("base", "future", "quotation"):
                        for name in desk.OPTIONS[group]:
                            if name == "shared":
                                continue
                            page.locator("#model").select_option(label=name.capitalize())
                            collect(
                                name, lambda: page.click("#write"), group + "/" + name + "-initial.json"
                            )
                page.locator("#model").select_option(label="Shared")
                first = collect("initial", lambda: page.click("#write"), "base/shared-initial.json")
                screenshot(page, lang + "-initial", lang == "en")
                if lang == "en":
                    page.locator("#question-tokens").click()
                    page.fill("#question", ",".join(map(str, vocabulary().encode(desk.QUESTION))))
                    collect(
                        "tokens",
                        lambda: page.locator("#question").press("Control+Enter"),
                        "base/shared-tokens.json",
                    )
                    page.click('[data-example="translation"]')
                page.locator("#pictures").check()
                if lang == "en":
                    collect("private", lambda: page.click("#write"), "base/shared-hidden.json")
                # Always use the first event containing ink. In the rare empty case
                # import the same supplied fixture as the independent replay.
                if not first["answer"]["count"]:
                    other = desk.Glyph.from_image(
                        Image.new("RGBA", (12, 8), (61, 93, 37, 255))
                    ).anonymous()
                    seed = desk.studio.transmitted(desk.History(desk.Folio((other,)), (1,)))
                    file = PRIVATE / (lang + "-seed.json")
                    write(file, seed)
                    collect("seed", lambda: page.locator("#historyFile").set_input_files(file))
                page.locator(".mark").first.click()
                page.locator("#replacement").fill("xy")
                collect("invalid", lambda: page.click("#continue"), expect_error=True)
                page.locator("#drawn").set_input_files(desk.MARK.resolve())
                page.locator("#editHint").filter(has_text=desk.MARK.name).wait_for()
                modified = collect(
                    "modified", lambda: page.click("#continue"), "base/shared-modified.json"
                )
                screenshot(page, lang + "-modified", True)
                with page.expect_download() as dl:
                    page.click("#save")
                path = PRIVATE / (lang + "-saved.json")
                dl.value.save_as(path)
                assert read(path) == modified["history"]
                page.click("#previous button")
                if first["answer"]["count"]:
                    compare_canvas(page, first)
                restored = collect("load", lambda: page.locator("#historyFile").set_input_files(path))
                assert restored["prior"]["fingerprint"] == modified["history"]["manifest"]["fingerprint"]
                page.locator("#model").select_option(label="Dense")
                carry = collect("carry", lambda: page.click("#continue"))
                assert carry["prior"] == restored["prior"]
                if lang == "en":
                    page.click('[data-example="reading"]')
                    assert page.locator("#question").input_value() == ASK
                    page.locator("#source").fill("")
                    image = PRIVATE / "photograph.png"
                    image.write_bytes(png(print_it(PASSAGE)))
                    page.locator("#source-image").set_input_files(image)
                    page.locator(".chip").filter(has_text=image.name).wait_for()
                    photo = collect("print", lambda: page.click("#write"))
                    pages = photo["source"]["pages"]
                    assert pages and len(pages[0]["boxes"]) > 1
                    page.click("#source-view summary")
                    page.locator("#source-view .boxes").first.wait_for()
                    screenshot(page, "print")
                    page.locator("#source-mark").set_input_files(desk.MARK.resolve())
                    page.locator(".chip").filter(has_text=desk.MARK.name).wait_for()
                    with_mark = collect("mixed", lambda: page.click("#write"))
                    a = unpack(b64decode(with_mark["source"]["working"]["file"]))
                    assert len(a) == photo["source"]["working"]["count"] + 1
                    known = desk.studio.library.part(
                        dict(mark=desk.studio.library.encode(desk.MARK.read_bytes()))
                    )
                    b = unpack(
                        b64decode(
                            (with_mark["source"]["original"] or with_mark["source"]["working"])["file"]
                        )
                    )
                    assert b.cells[-1] == known.anonymous()
                page.close()
        finally:
            browser.close()
    assert not errors and status() == registration["model"]
    cost = desk.src.receipt(cg, t)
    assert cost["seconds"] < 3600 and not cost["swap_bytes"]
    write(
        RESULT,
        dict(
            launch=seal,
            code=sha(__file__),
            responses=summary,
            shots=photos,
            browser=version,
            errors=errors,
            client_cost=cost,
        ),
    )
    print("terminal", sha(RESULT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
