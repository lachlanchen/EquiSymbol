"""Verify a reader can recover the released ink on the public site.

Run at the repository root after publication. Authenticate documents before
opening them, then compare browser downloads offline on both screen sizes.
"""

from pathlib import Path
import sys
from hashlib import sha256
import json
from urllib.request import urlopen
from playwright.sync_api import sync_playwright

ROOT = Path("docs/reading")
EVIDENCE = Path("evidence/stream-v1/visual-desk")
URL = "https://lachlan.lazying.art/EquiSymbol/reading/"
FILES = ("camera", "calculation", "first", "second")


def digest(b):
    return sha256(b).hexdigest()


def recorded(name, pin):
    b = (EVIDENCE / (name + ".json")).read_bytes()
    assert digest(b) == pin
    return json.loads(b)


def fetch(p, expected):
    local = p.read_bytes()
    assert digest(local) == expected
    with urlopen(URL + p.name, timeout=35) as f:
        assert f.status == 200 and f.url == URL + p.name
        assert f.headers.get_content_type() == "text/html"
        assert f.read(len(local) + 1) == local
    return dict(sha256=expected, bytes=len(local))


def inspect(browser, kind, phone):
    size = (390, 844) if phone else (1360, 889)
    ctx = browser.new_context(
        accept_downloads=True,
        viewport=dict(zip(["width", "height"], size, strict=True)),
        is_mobile=phone,
        has_touch=phone,
    )
    try:
        tab = ctx.new_page()
        errors = []
        seen = []
        tab.on("pageerror", lambda e: errors.append(str(e)))
        tab.on(
            "request",
            lambda q: seen.append(q.url)
            if q.url.startswith(("http:", "https:"))
            else None,
        )
        page = ROOT / (kind + ".html")
        url = URL + page.name
        r = tab.goto(url, timeout=40000)
        assert r and r.status == 200 and r.url == url and r.body() == page.read_bytes()
        ctx.set_offline(True)
        assert not tab.locator(
            "script,iframe,object,embed,form,base,link,style[src],a:not([download])"
        ).count()
        for image in tab.locator("img").all():
            image.evaluate("n=>n.decode()")
            assert image.get_attribute("src").startswith("data:image/png;base64,")
        marks = tab.locator(".box")
        if marks.count():
            tab.locator("#marks").check()
            assert not marks.first.is_visible()
            tab.locator("#marks").uncheck()
            assert marks.first.is_visible()
        for value in (True, False):
            tab.locator("#size").set_checked(value)
            assert tab.locator("html").evaluate("n=>n.scrollWidth===n.clientWidth")
        tab.locator("summary").click()
        files = {}
        for i, a in enumerate(tab.locator("a[download]").all()):
            # Ten rapid downloads triggered Chromium's burst limiter. Pace
            # requests in the verifier so every original link is still clicked.
            if i and i % 8 == 0:
                tab.wait_for_timeout(1200)
            ref = a.get_attribute("download")
            assert ref not in files and Path(ref).name == ref
            with tab.expect_download(timeout=12000) as e:
                a.click(timeout=12000)
            f = e.value
            assert f.suggested_filename == ref
            payload = f.path().read_bytes()
            assert payload
            files[ref] = digest(payload)
        assert seen == [url] and not errors and "answer.eqg" in files
        if kind in ("camera", "calculation"):
            sub = "ask0" if kind == "camera" else "joined"
            for f in ("answer.eqg", "answer.png"):
                assert digest((EVIDENCE / "camera" / sub / f).read_bytes()) == files[f]
        return dict(offline=True, phone=phone, files=files, locations=marks.count())
    finally:
        ctx.close()


def main(delivery, camera):
    if not __debug__:
        raise RuntimeError("Checks must run with Python assertions enabled.")
    d = recorded("delivery", delivery)
    c = recorded("camera", camera)
    wanted = {**d["files"], **c["files"]}
    assert d["verified"] and c["verified"]
    served = {}
    for k in FILES:
        p = ROOT / (k + ".html")
        served[k] = fetch(p, wanted[str(p)])
    with sync_playwright() as api:
        browser = api.chromium.launch(
            headless=True, args=["--disable-background-networking", "--disable-gpu"]
        )
        try:
            for k, entry in served.items():
                runs = [inspect(browser, k, m) for m in (False, True)]
                assert runs[0]["files"] == runs[1]["files"]
                if k in c["checks"]:
                    assert all(
                        run["files"] == v["files"]
                        for run, v in zip(runs, c["checks"][k], strict=True)
                    )
                entry["runs"] = runs
            out = dict(
                delivery=delivery,
                camera=camera,
                url=URL,
                chromium=browser.version,
                script=digest(Path(__file__).read_bytes()),
                served=served,
            )
        finally:
            browser.close()
    data = (json.dumps(out, indent=2, sort_keys=True) + "\n").encode()
    report = EVIDENCE / "site.json"
    if not report.exists():
        report.write_bytes(data)
    assert report.read_bytes() == data
    print(
        len(served),
        sum(len(r["files"]) for k in served.values() for r in k["runs"]),
        digest(data),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
