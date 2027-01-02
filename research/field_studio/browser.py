"""Use the same controls, files and visible replies as a local reader."""

from base64 import b64decode
from collections import Counter
from contextlib import contextmanager
from time import perf_counter

from playwright.sync_api import sync_playwright
from equisymbol.paired_stream import PairedStrip
from research.ready_studio import workspace as checks
from research.studio_ink.browser import capture, file
from research.visual_dialogue import common as c


@contextmanager
def browser(url, metrics):
    requests = Counter()
    errors = []
    with sync_playwright() as pw:
        app = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-extensions",
                "--disable-background-networking",
            ],
        )

        def visit(width):
            phone = width < 480
            pg = app.new_page(
                viewport=dict(width=width, height=845 if phone else 934),
                locale="zh-CN" if phone else "en",
                accept_downloads=True,
            )
            pg.set_default_timeout(180000)
            pg.on("pageerror", lambda e: errors.append(str(e)[:160]))
            pg.on(
                "request",
                lambda r: requests.update(
                    ["local" if r.url.startswith(url) else "other"]
                ),
            )
            pg.goto(url, wait_until="load")
            pg.locator("#quick").wait_for(state="attached")
            return pg

        try:
            yield visit
        finally:
            app.close()
            metrics.update(network=requests, errors=len(errors))
            if errors:
                print(errors[0], flush=True)
        assert not errors and requests["local"] and not requests["other"]


def menu(pg, modes):
    fields = pg.locator("#tabs button").evaluate_all("(xs)=>xs.map(x=>x.dataset.mode)")
    assert all(k in fields for k in ("answer", "read", "work", "number", "translate"))
    for k in ("recall", "paths"):
        assert (k in fields) == modes.accepts(k)
    pg.locator('[data-mode="answer"]').click()
    assert bool(pg.locator('#layout option[value="paragraph"]').count()) == modes.mixed
    return fields


def reuse(pg, value):
    raw = checks.packet(value)
    assert len(PairedStrip.loads(raw)) == value["cells"]
    assert checks.reuse(pg, raw) == value["sha"]
    return c.digest(raw)


def test_page(pg, tag, assets, items, enabled):
    modes = menu(pg, enabled)
    samples = {}
    for name, item in items.items():
        op = item["operation"]
        print("browser action", tag, name, op, flush=True)
        pg.click("#clear")
        pg.locator(f'[data-mode="{op}"]').click()
        assert pg.locator(f'[data-mode="{op}"]').get_attribute("aria-pressed") == "true"
        if item.get("layout") == "paragraph":
            pg.locator("#layout").select_option("paragraph")
        if item.get("image"):
            file(pg, "p", "notice.png", assets[item["image"]], "image/png")
        else:
            pg.fill("#p-text", item["text"])
        if item.get("q"):
            pg.fill("#q-text", item["q"])
        started = perf_counter()
        response = checks.send(pg)
        wall = perf_counter() - started
        trace = response["trace"]
        assert trace["operation"] == op and trace["status"] == item["status"]
        out = response["answer"]
        for key in ("source", "question", "answer", "citation"):
            v = response.get(key)
            assert (v["sha"] if v else None) == item[key], (name, key)
            if v:
                PairedStrip.loads(checks.packet(v))
        if out:
            assert out["text"] == item["response"]
            assert pg.locator("#result .draft").text_content() == out["text"].replace(
                "\ufffc", "◻"
            ).replace("\ufffd", "◻")
        if item["citation"]:
            # A text entry has a citation image but no source photograph.
            # Check the actual pixels that the reader sees for both entry methods.
            view = pg.locator("#inspect .evidence .written img")
            view.wait_for(timeout=6000)
            assert view.get_attribute("src") == (
                "data:image/png;base64," + response["citation"]["original"]
            )
            assert view.evaluate(
                "async im=>{await im.decode();return im.naturalWidth>0 && im.naturalHeight>0}"
            )
            if item.get("image"):
                pg.locator("#location canvas").first.wait_for(timeout=6000)
            else:
                assert not pg.locator("#location canvas").count()
            button = pg.locator('#origins [data-stream="citation"]')
            assert button.get_attribute("aria-pressed") == "true"
            assert (
                c.digest(b64decode(response["citation"]["packet"], validate=True))
                == item["citation"]
            )
        if op in ("paths", "recall"):
            pg.locator("#writingDetail").wait_for()
            assert trace["parameters"] == item["parameters"]
            if op == "paths":
                detail = trace["extra"]
                pg.locator("#writingDetail summary").click()
                li = pg.locator("#writingDetail li")
                assert li.count() == 9 and detail == item["choice"]
                for i, line in enumerate(detail["paths"]):
                    if line["text"]:
                        assert li.nth(i).locator("code").text_content() == line["text"]
                    assert line["stop"] in li.nth(i).text_content()
                assert li.nth(detail["index"]).locator(".originTag").count() == 1
            else:
                assert pg.locator("#writingDetail .warn").is_visible()
        if item.get("layout") == "paragraph":
            assert trace["branch"] == item["route"]
            pg.locator("#mixed-decision").wait_for()
        capture(pg, assets, tag + "-" + name)
        recovered = reuse(pg, out) if out else None
        assert recovered == item["answer"]
        samples[name] = dict(sha=recovered, seconds=wall)
    return dict(actions=modes, checked=samples)


def check_ui(host, assets, items, enabled):
    from equisymbol.field_studio.interface import serve

    out = {}
    with serve(host) as http, browser(http.url + "/", out) as visit:
        for width, tag in ((1352, "desktop"), (390, "phone")):
            pg = visit(width)
            try:
                out[tag] = test_page(pg, tag, assets, items, enabled)
            finally:
                pg.close()
    return out
