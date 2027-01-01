"""Test the finished offline file or the public deployment using visible controls."""

from pathlib import Path
import sys
from time import perf_counter
from urllib.parse import urljoin

from playwright.sync_api import sync_playwright
from tools import offline_reader

from . import study as s, browser as b
from .study import c

URL = "https://lachlan.lazying.art/EquiSymbol/read.html"
LOCAL = "EquiSymbol-Read.html"


def sources(pin):
    cli = s.read("python", pin)
    site = s.read("site", cli["site"])
    model = site["spec"]
    trials = s.read("browser", cli["browser"])
    assert trials["passes"] and site["eligible"] and cli["anonymous_pixels"]
    assert trials["site"] == cli["site"] and trials["model"] == model["sha"]
    app = {"read.html": site["files"]["read.html"], model["file"]: model["sha"]}
    return cli, site, trials, app


def inspect(tab, controls, channel):
    queries = []
    for lang in ("zh", "en"):
        b.click(tab, "example-" + lang)
        for key in ("#p-file", "#q-file"):
            tab.locator(key + " img").wait_for(state="visible")
        for example in (lang, lang + "-changed"):
            if example != lang:
                b.click(tab, "q-mode-text")
                tab.locator("#q-text").fill(b.OTHER[lang])
            item, original = b.answer(tab)
            expected = controls[example]
            for key in ("original", "reading", "start", "stop", "packet", "length"):
                assert item[key] == expected[key], (channel, example, key)
            assert tab.locator("#written").text_content() == expected["actual"]
            queries.append(dict(item, example=example))
        b.click(tab, "again")
        tab.locator("#p-file").wait_for(state="visible")
        item, returned = b.answer(tab, "scan")
        b.same(original, returned)
        queries.append(dict(item, example=lang + "-reopened"))
        b.click(tab, "clear")
    return queries


def main(channel, pin):
    assert channel in ("installed", "online")
    cli, site, trials, app = sources(pin)
    tested = {
        row["example"]: row
        for row in trials["viewports"]["desktop"]["rows"]
        if row.get("example")
    }
    remote = channel == "online"
    t, seals = s.begin(
        channel,
        s.R / "channel.py",
        s.R / "browser.py",
        "tools/offline_reader.py",
        c.check(s.path("python"), pin),
        c.check(s.path("site"), cli["site"]),
        c.check(s.path("browser"), cli["browser"]),
        *[c.check(Path("docs", k), v) for k, v in app.items()],
        *s.TILES,
    )
    extra = {}
    offline = s.W / LOCAL
    if not remote:
        if not offline.exists():
            offline_reader.assemble(offline)
        left, right = (
            Path("docs/read.html")
            .read_bytes()
            .split(offline_reader.PAYLOAD + b"</script>")
        )
        encoded = offline.read_bytes()
        assert encoded.startswith(left + offline_reader.PAYLOAD)
        assert encoded.endswith(b"</script>" + right)
        extra["offline"] = b.verify_html(None, offline, site["spec"]["sha"])
        del encoded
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
            version = browser.version
            ctx, tab, requests, errors = b.view(browser, False, not remote)
            tab.set_default_timeout(125000)
            deliveries = []
            if remote:
                tab.on("response", lambda r: delivering(r, deliveries))
            start = perf_counter()
            tab.goto(URL if remote else offline.resolve().as_uri())
            ready = perf_counter() - start
            events = inspect(tab, tested, channel)
            assert not errors, errors
            if remote:
                assert requests == [("GET", urljoin(URL, name)) for name in app]
                assert len(deliveries) == len(app)
                actual = {}
                for response in deliveries:
                    assert response.status == 200
                    actual[response.url] = c.digest(response.body())
                assert actual == {urljoin(URL, name): pin for name, pin in app.items()}
                extra.update(url=URL, delivered=actual)
            else:
                assert not requests
            ctx.close()
        finally:
            browser.close()
    s.finish(
        channel,
        t,
        seals,
        python=pin,
        site=cli["site"],
        browser=cli["browser"],
        chromium=version,
        open_seconds=ready,
        reads=events,
        requests=requests,
        verified_packets=len(events),
        **extra,
    )


def delivering(response, deliveries):
    if response.url.startswith(("http:", "https:")):
        deliveries.append(response)


if __name__ == "__main__":
    main(*sys.argv[1:])
