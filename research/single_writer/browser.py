"""Confirm output pixels are downloadable and re-usable on loopback."""

from base64 import b64decode
from collections import Counter
from playwright.sync_api import sync_playwright

from research.visual_dialogue.common import digest
from research.studio_ink.browser import capture, run, file, save


def try_page(pg, assets, label, rows, kept):
    header = pg.locator("#edition").inner_text()
    assert "Single writer" in header
    assert ("Research only" in header) == (not kept)
    out = []
    for name, mode in (
        ("notice1", "answer"),
        ("work-en", "work"),
        ("translate", "translate"),
        ("number-zh", "number"),
    ):
        pg.locator("#clear").click()
        pg.locator('[data-mode="' + mode + '"]').click()
        current = rows[name]["typed"]
        if mode == "answer":
            pg.locator("#q-text").fill(cases_text(name, current))
        pg.locator("#p-text").fill(cases_source(name, current))
        result = run(pg)
        assert result["trace"]["edition"] == "single-writer"
        actual = result["answer"]
        if actual is None:
            assert current["answer"] is None
            out.append(None)
            capture(pg, assets, label + "-" + name)
            continue
        data = save(pg, "#result", actual)
        assert digest(data) == current["answer"]
        out.append(digest(data))
        capture(pg, assets, label + "-" + name)
        pg.locator("#clear").click()
        pg.locator('[data-mode="read"]').click()
        file(pg, "p", "reply.eqr", data)
        assert b64decode(run(pg)["source"]["packet"], validate=True) == data
    return out


def cases_source(name, current):
    from research.studio_ink.cases import NOTICE
    from research.glyph_studio.examples import CALCULATIONS

    if name == "notice1":
        return NOTICE[1][0]
    if name == "translate":
        return current["page"]
    return CALCULATIONS[name.split("-")[-1]][0]


def cases_text(name, current):
    from research.studio_ink.cases import NOTICE

    assert name == "notice1" and current["question"]
    return NOTICE[1][1]


def exercise(app, assets, demonstration, kept):
    from equisymbol.single_writer.interface import foreground

    results = {}
    traffic = Counter()
    failures = []
    with foreground(app, kept) as host, sync_playwright() as player:
        origin = host.url + "/"
        br = player.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-extensions",
                "--disable-background-networking",
            ],
        )

        def record(req):
            traffic["local" if req.url.startswith(origin) else "external"] += 1

        try:
            version = br.version
            for label, w, h in [("desktop", 1360, 955), ("phone", 390, 846)]:
                pg = br.new_page(
                    viewport=dict(width=w, height=h),
                    locale="en" if label == "desktop" else "zh-CN",
                    accept_downloads=True,
                )
                pg.set_default_timeout(45000)
                pg.on("pageerror", lambda e: failures.append(str(e)[:100]))
                pg.on("request", record)
                pg.goto(origin)
                results[label] = try_page(
                    pg, assets, label, demonstration["rows"], kept
                )
                pg.close()
        finally:
            br.close()
    assert results["desktop"] == results["phone"] and not failures, failures
    assert traffic["local"] and not traffic["external"]
    return dict(
        displays=results,
        requests=traffic["local"],
        version=version,
        errors=0,
        external=0,
    )
