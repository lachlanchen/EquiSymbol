"""Exercise only the static client on a disposable loopback port. No model replies."""

from contextlib import contextmanager
from pathlib import Path
import sys
from threading import Thread
from types import SimpleNamespace
from playwright.sync_api import sync_playwright

from equisymbol.document_eye import room


@contextmanager
def static_page():
    features = dict(
        about=dict(writer=True, shelf=True),
        books=[{"name": "Bound volume", "count": 31}],
        ttl=120,
        plates=False,
        fields=[
            dict(
                id="book-a",
                name="Dictionary",
                tasks=["entry", "date"],
                unique=["entry"],
            ),
            dict(id="book-b", name="Root dictionary", tasks=["entry"], unique=[]),
        ],
        spread=True,
        search_pdf=True,
    )
    ui = SimpleNamespace(
        features=lambda: features,
        library=True,
        uploaded=None,
        clear=lambda: None,
        until=0,
        net=SimpleNamespace(about={}),
    )
    with room.Application(ui, 0) as app:
        t = Thread(target=app.serve_forever, daemon=True)
        t.start()
        try:
            yield "http://" + app.host
        finally:
            app.shutdown()
            t.join(3)
            assert not t.is_alive()


def audit(page):
    data = page.evaluate("""() => {
       let v=document.getElementById('send').getBoundingClientRect(),
       h=document.documentElement;
       return [h.clientWidth,h.clientHeight,h.scrollWidth,h.scrollHeight,v.top,v.bottom];
    }""")
    x, y, u, v, a, b = data
    assert x >= u and y >= v and 0 < a < b <= y, data


def check(browser, url, out):
    observed = []
    for language, dim in [
        ("en", (1380, 880)),
        ("zh", (398, 814)),
        ("en", (359, 663)),
        ("en", (690, 780)),
    ]:
        page = browser.new_page(
            locale=language, viewport=dict(zip(("width", "height"), dim))
        )
        page.on("pageerror", lambda e: observed.append(str(e)))
        page.set_default_timeout(8000)
        assert page.goto(url).ok
        page.locator("#send:enabled").wait_for()
        audit(page)
        if out:
            page.wait_for_timeout(170)
            page.screenshot(
                full_page=True,
                animations="disabled",
                path=out / (language + str(dim[0]) + ".png"),
            )
        page.locator("#paste").click()
        writer = page.locator("#passage")
        assert writer.is_visible() and page.locator("#applyPassage").is_disabled()
        writer.fill("a" * 8193)
        assert page.locator("#applyPassage").is_disabled()
        passage = "航标室移到北门。\nRevised location, north entrance."
        writer.fill(passage)
        if out:
            page.screenshot(
                animations="disabled", path=out / ("paste" + str(dim[0]) + ".png")
            )
        page.locator("#applyPassage").click()
        assert page.locator("#filename").inner_text() == "passage.txt"
        assert (
            page.evaluate("async () => (await fileBody(state.page)).value") == passage
        )
        page.locator("#paste").click()
        writer.wait_for(state="visible")
        assert writer.input_value() == passage
        writer.fill("Unsubmitted changes")
        page.locator("#cancelPassage").click()
        assert (
            page.evaluate("async () => (await fileBody(state.page)).value") == passage
        )
        audit(page)
        page.locator("#remove").click()
        assert page.evaluate("() => state.page === null")
        page.locator("#bookpick").click()
        assert page.locator("#volume").input_value() == "*"
        page.locator("#volume").select_option("0")
        page.locator("#spread").select_option("manual")
        page.locator("#number").fill("15")
        page.locator("#second").fill("18")
        page.locator("#locale").click()
        assert page.locator("#number").input_value() == "15"
        assert page.locator("#second").input_value() == "18"
        audit(page)
        page.locator("#reset").click()
        assert not page.locator("#second").is_visible()
        assert not page.locator("#volume").input_value()
        page.locator("#action").select_option("illustrate")
        assert not page.locator("#attach").is_visible()
        audit(page)
        page.locator("#action").select_option("entry")
        check = page.locator("#suggest")
        assert check.is_visible() and not check.is_checked()
        strict = page.locator("#matchRule").inner_text()
        check.check()
        assert page.locator("#matchRule").inner_text() != strict
        page.locator("#dictionary").select_option("book-b")
        assert (
            not check.is_checked() and page.locator("#matchRule").inner_text() != strict
        )
        check.check()
        page.locator("#action").select_option("date")
        assert not check.is_checked()
        audit(page)
        if out:
            page.screenshot(
                full_page=True, animations="disabled", path=out / f"fields{dim[0]}.png"
            )
        check.check()
        page.locator("#reset").click()
        assert not check.is_checked()
        page.close()
    assert observed == [], observed


def main(path=None):
    with static_page() as url, sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            check(browser, url, Path(path) if path else None)
        finally:
            browser.close()
    print("4 client layouts passed")


if __name__ == "__main__":
    main(*sys.argv[1:])
