"""Recheck the actual public HTTPS origin and repeat all interactions offline."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from playwright.sync_api import sync_playwright
from equisymbol.visual_dialogue import ink
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from . import gestures as g, study as a
from .study import c, local


SITE = "https://lachlan.lazying.art/EquiSymbol/eyes/"


def served():
    assets = {}
    for p in a.SOURCES + a.ASSETS:
        url = SITE + (p.name if p.name != "index.html" else "")
        with urlopen(url, timeout=22) as r:
            assert r.status == 200 and r.url == url
            raw = r.read(1 + p.stat().st_size)
            assert raw == p.read_bytes(), f"Check deployed {p.name}"
            assets[p.name] = dict(
                sha256=c.digest(raw), bytes=len(raw), media=r.headers.get_content_type()
            )
    return assets


def inspect(browser, lang, width, height):
    errors = []
    seen = []
    turns = []
    tab = browser.new_page(
        viewport=dict(width=width, height=height),
        locale="zh-CN" if lang == "zh" else "en-US",
    )
    tab.on("request", lambda request: seen.append((request.method, request.url)))
    tab.on("pageerror", lambda error: errors.append(str(error)))
    tab.on(
        "console",
        lambda x: print("browser", x.text[:200]) if x.type == "error" else None,
    )
    try:
        tab.goto(SITE + ("" if lang == "zh" else "?lang=en"), timeout=60000)
        with TemporaryDirectory(dir=a.W) as tmp:
            g.PUBLIC = Path(tmp)
            local.received(tab)
            count = len(seen)
            v = local.received(tab)
            tab.context.set_offline(True)

            def step():
                nonlocal v
                v = local.received(tab, v)

            seed, picture = g.capture(tab, lang + "-first")
            assert seed["question"]
            assert (
                ink.snapshot(seed["question"]).tobytes() == ink.photo(picture).tobytes()
            )
            turns.append(seed)
            cells = ink.typeset(seed["question"])
            raw = Carrier.make(lexicon(), cells).payload
            for ext, payload in (("png", picture), ("eqg", raw)):
                tab.locator("#file").set_input_files(
                    dict(
                        name="question." + ext,
                        mimeType="image/png"
                        if ext == "png"
                        else "application/octet-stream",
                        buffer=payload,
                    )
                )
                tab.locator("#read").click()
                step()
                another, _ = g.capture(tab, lang + "-" + ext, take=ext == "png")
                turns.append(another)
                assert g.visible(seed) == g.visible(another)
                tab.locator("#remove").click()
            for k in (1, 2, 3):
                tab.locator(f"[data-example='{k}']").click()
                step()
                turns.append(g.capture(tab, lang + f"-{k}", take=k == 1)[0])
            tab.locator("#text").fill(
                "请给出馬的金文和隶书。"
                if lang == "zh"
                else "For 馬, show the bronze and clerical script forms."
            )
            tab.locator("#read").click()
            step()
            turns.append(g.capture(tab, lang + "-missing")[0])
            tab.locator("#language").click()
            assert tab.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert len(seen) == count, seen[count:]
            assert not errors, errors
            assert all(method == "GET" and url.startswith(SITE) for method, url in seen)
            return turns, seen

    finally:
        tab.close()


def main(pin):
    t, b = a.begin(
        "online", a.R / "online.py", a.R / "gestures.py", a.path("gestures"), *a.ASSETS
    )
    prior = a.read("gestures", pin)
    existing = {r["key"]: r for r in prior["outputs"]}
    delivered = served()
    actions = []
    reads = {}
    with sync_playwright() as api:
        browser = api.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            version = browser.version
            for lang, width, height in (("zh", 1350, 963), ("en", 390, 844)):
                turns, seen = inspect(browser, lang, width, height)
                reads[lang] = [url.removeprefix(SITE) for _, url in seen]
                for turn in turns:
                    ref = existing[turn["key"]]
                    for key in (
                        "source",
                        "subject",
                        "caption",
                        "digests",
                        "links",
                        "packet",
                        "png",
                    ):
                        assert ref.get(key) == turn.get(key), (turn["key"], key)
                    actions.append(turn["key"])
        finally:
            browser.close()
    assert sorted(actions) == sorted(existing) and len(actions) == 14
    a.finish(
        "online",
        t,
        b,
        gestures=pin,
        site=SITE,
        browser=version,
        served=delivered,
        actions=actions,
        initial_gets=reads,
        requests_after_first_reply=0,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
