"""Measure the public application using only its normal HTTPS and export actions.

Read back the entire model through the user-facing download. A 52 MB network
response can be evicted from the browser debugging cache.
"""

from pathlib import Path
from time import perf_counter
from urllib.parse import urljoin
import sys
from playwright.sync_api import sync_playwright
from . import channel, browser as b, study as s
from .study import c


def main(pin):
    cli, site, trials, app = channel.sources(pin)
    controls = {
        row["example"]: row
        for row in trials["viewports"]["desktop"]["rows"]
        if row.get("example")
    }
    t, bind = s.begin(
        "online",
        s.R / "delivery.py",
        s.R / "channel.py",
        s.R / "browser.py",
        c.check(s.path("python"), pin),
        c.check(s.path("site"), cli["site"]),
        c.check(s.path("browser"), cli["browser"]),
        *[c.check(Path("docs", k), v) for k, v in app.items()],
        *s.TILES,
    )
    url = channel.URL
    with sync_playwright() as driver:
        browser = driver.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-extensions",
                "--disable-background-networking",
            ],
        )
        try:
            ctx, tab, requests, errors = b.view(browser, False, False)
            tab.set_default_timeout(145000)
            received = []
            tab.on("response", lambda response: channel.delivering(response, received))
            start = perf_counter()
            page = tab.goto(url)
            wall = perf_counter() - start
            assert page.status == 200 and page.url == url
            html = c.digest(page.body())
            assert html == app["read.html"]
            events = channel.inspect(tab, controls, "online")
            download = b.download(tab, "save")
            saved = b.verify_html(tab, download.path(), site["spec"]["sha"])
            assert not errors, errors
            expected = [urljoin(url, k) for k in app]
            assert requests == [("GET", u) for u in expected]
            assert [(p.status, p.url) for p in received] == [(200, u) for u in expected]
            version = browser.version
            ctx.close()
        finally:
            browser.close()
    s.finish(
        "online",
        t,
        bind,
        python=pin,
        site=cli["site"],
        browser=cli["browser"],
        chromium=version,
        open_seconds=wall,
        reads=events,
        requests=requests,
        verified_packets=len(events),
        offline=saved,
        model_source="bytes exported by Save offline",
        delivered=dict(zip(expected, [html, site["spec"]["sha"]], strict=True)),
        url=url,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
