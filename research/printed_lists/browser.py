"""Open the original four reports from disk, without a local service."""

from pathlib import Path
import os
import sys

from playwright.sync_api import sync_playwright
from research.visual_dialogue import common as c


def layout(path, page, log):
    data = c.read(path / "reading.json")
    q = page.goto((path / "index.html").resolve().as_uri(), wait_until="load")
    assert q is not None and q.ok
    assert not log
    page.evaluate("document.fonts.ready")
    assert page.evaluate(
        "Array.from(document.images).every(im=>im.complete&&im.naturalWidth>0)"
    )
    page.locator("summary").click()
    assert page.locator("details img").is_visible()
    page.locator("summary").click()
    trace = []
    for k in ["parts", "mode", "parts"]:
        page.locator("label[for=" + k + "]").click()
        assert page.locator("#" + k).is_checked()
        assert page.locator("#" + k + "-result").is_visible()
        assert page.locator("main > div:visible").count() == 1
        assert page.locator("article:visible").count() == len(data["decisions"][k])
        assert page.evaluate(
            "document.documentElement.scrollWidth<=document.documentElement.clientWidth+1"
        )
        trace.append(page.locator("img:visible").count())
    return trace


def verify(pin):
    assert __debug__
    t = c.start()
    os.umask(0o077)
    assert int(c.cost(t)["memory.max"]) <= 7 << 30
    area = "printed-lists"
    root = c.BASE / area
    work = c.HOME / area
    b = c.pins(
        [
            Path("research/printed_lists/browser.py"),
            c.check(root / "result.json", pin),
        ]
    )
    result = c.read(root / "result.json", pin)
    c.verify(result["bindings"])
    assert result["verified"] and len(result["cli"]) == 4
    snapshots = {}
    rows = {}
    with sync_playwright() as session:
        browser = session.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        version = browser.version
        try:
            for title, width, height in (("desktop", 1280, 880), ("phone", 390, 844)):
                for group, record in result["cli"].items():
                    c.verify(record["files"])
                    tab = browser.new_page(
                        viewport={"width": width, "height": height}, offline=True
                    )
                    errors = []
                    tab.on("pageerror", lambda e: errors.append(str(e)))
                    tab.on(
                        "request",
                        lambda q: errors.append("remote")
                        if not q.url.startswith("file:")
                        else None,
                    )
                    name = title + "-" + group
                    rows[name] = layout(work / group / "example", tab, errors)
                    png = tab.screenshot()
                    assert not errors
                    snapshots[name + ".png"] = c.install(
                        work / (name + ".png"), lambda f: f.write(png)
                    )
                    tab.close()
        finally:
            browser.close()
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0" and len(rows) == 8
    c.verify(b)
    out = c.save(
        root / "browser.json",
        dict(
            stage="browser",
            bindings=b,
            result=pin,
            verified=True,
            supported=result["eligible_for_view"] and result["fresh"],
            cost=cost,
            version=version,
            observations=rows,
            files=snapshots,
        ),
    )
    print("browser", out, flush=True)


if __name__ == "__main__":
    verify(*sys.argv[1:])
