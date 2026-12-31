"""Compare downloaded bytes to the original run, including offline mobile emulation."""

from pathlib import Path
from hashlib import sha256
from collections import Counter
import sys
import json
from playwright.sync_api import sync_playwright

NAME = "question-desk"
EVIDENCE = Path("evidence/stream-v1") / NAME
OUTPUT = Path(".local/stream-v1") / NAME / "gallery"
FILE = Path("docs/reading/link.html")
REMOTE = "https://lachlan.lazying.art/EquiSymbol/reading/link.html"


def digest(b):
    return sha256(b).hexdigest()


def source(m, name):
    key, suffix = name.rsplit("-", 1)
    if key == "forms":
        if suffix == "first.eqg":
            return Path("evidence/stream-v1/reopened-answers/desktop.eqg")
        if suffix == "first.png":
            return Path(
                "evidence/stream-v1/point-and-read/examples/1-standard/compact/answer.png"
            )
        leaf = {
            "question.png": "two-forms-question.png",
            "question.eqg": "two-forms.eqg",
        }
        candidate = "desktop/" + leaf[suffix]
    else:
        names = {"front.png": "first", "prompt.png": "ask", "back.png": "second"}
        if suffix in names:
            candidate = f"inputs/{key}-{names[suffix]}.png"
        else:
            candidate = "desktop/" + name
    path = EVIDENCE / "desk" / candidate
    assert digest(path.read_bytes()) == m["files"][candidate]
    return path


def run(browser, m, url, small):
    shape = dict(width=390, height=844) if small else dict(width=1400, height=967)
    tour = browser.new_context(
        locale="en-US",
        viewport=shape,
        accept_downloads=True,
        has_touch=small,
        is_mobile=small,
    )
    try:
        tab = tour.new_page()
        seen = []
        errors = []
        tag = "phone" if small else "desktop"
        tab.on("pageerror", lambda e: errors.append(str(e)))
        tab.on(
            "console", lambda e: errors.append(e.text) if e.type == "error" else None
        )
        tab.on(
            "request",
            lambda e: seen.append(e.url)
            if e.url.startswith(("file:", "http:", "https:"))
            else None,
        )
        out = tab.goto(url, wait_until="domcontentloaded", timeout=40000)
        if url == REMOTE:
            assert (
                out and out.ok and out.url == REMOTE and out.body() == FILE.read_bytes()
            )
        tour.set_offline(True)
        assert seen == [url], seen
        tab.set_default_timeout(7500)
        tab.wait_for_selector("#stages section")
        archive = {}
        answers = Counter()

        def width():
            assert tab.evaluate(
                "()=>document.documentElement.scrollWidth<=window.innerWidth"
            ), tab.evaluate("()=>[document.documentElement.scrollWidth,innerWidth]")

        def inspect(k):
            assert tab.locator("#stages").get_attribute("data-key") == k
            for im in tab.locator("#stages img").all():
                im.evaluate("n=>n.decode()")
                assert im.get_attribute("src").startswith("data:image/png;base64,")
            width()
            if k == "forms" or m["rows"]["desktop"][k]["first"]["packet"]:
                tab.wait_for_function(
                    '()=>Number(document.getElementById("loupe").dataset.checked)>0'
                )
                n = int(tab.locator("#loupe").get_attribute("data-checked"))
                assert n == tab.locator("#selection button").count()
                if k == "forms":
                    assert n == 2
                assert tab.locator(".picture rect").count() == 2 * n
                assert tab.evaluate("""() => [...document.querySelectorAll('.picture svg')].every(svg=>{
                    const ref=svg.parentElement.querySelector('img').getBoundingClientRect()
                    const a=svg.getBoundingClientRect()
                    return ['x','y','width','height'].every(f=>Math.abs(a[f]-ref[f])<1)
                })""")
                for i, b in enumerate(tab.locator("#selection button").all()):
                    b.click()
                    assert b.get_attribute("aria-pressed") == "true"
                    assert tab.locator('rect[data-active="yes"]').count() == 2
                    assert tab.locator("#acap").inner_text().endswith(" " + str(i + 1))
                    assert tab.evaluate("""()=>{function data(i){const c=document.getElementById(i);
       return c.getContext('2d').getImageData(0,0,c.width,c.height).data}
       const b=data('b');return data('a').every((v,i)=>v===b[i])}""")
                tab.locator("#next").click()
                assert tab.locator("#acap").inner_text().endswith(" 1")
                tab.locator("#prev").click()
                answers[k] = n
            else:
                assert not tab.locator("#loupe").is_visible()
            first = tab.locator("#stages .picture")
            if first.count():
                first.first.click()
                assert tab.locator("#zoom").is_visible()
                tab.locator("#resize").click()
                tab.locator("#close").click()
                assert not tab.locator("#zoom").is_visible()
            if k != "forms" and "-print-" in k:
                assert tab.locator("#stages summary").count() == 3
                tab.locator("#stages summary").first.click()
                width()
                tab.locator("#stages summary").first.click()
            if k != "forms":
                verdicts = tab.locator(".verdict").all()
                expected = m["scores"][k]
                assert len(verdicts) == 1 + bool(
                    m["rows"]["desktop"][k]["first"]["packet"]
                )
                for i, v in enumerate(verdicts):
                    assert ("error" not in v.get_attribute("class")) == expected[
                        ("first", "second")[i]
                    ]
            if k in ("en-print-solar", "zh-print-lunar", "forms"):
                tab.screenshot(path=OUTPUT / f"{tag}-{k}.png", full_page=True)
            for b in tab.locator("a[download]").all():
                name = b.get_attribute("download")
                assert (
                    name.startswith(k + "-")
                    and Path(name).name == name
                    and name not in archive
                )
                if archive and len(archive) % 7 == 0:
                    # Respect Chromium's burst limit for explicitly clicked links.
                    tab.wait_for_timeout(1175)
                with tab.expect_download(timeout=15000) as event:
                    b.click()
                f = event.value
                assert f.suggested_filename == name
                raw = f.path().read_bytes()
                assert len(raw) > 0 and raw == source(m, name).read_bytes(), name
                archive[name] = digest(raw)
            width()

        for language in ("en", "zh"):
            if language == "zh":
                tab.locator("#lang").click()
            assert tab.locator("html").get_attribute("lang") == language
            for mode in ("print", "type"):
                tab.locator(f'[data-mode="{mode}"]').click()
                for event in ("solar", "lunar"):
                    tab.locator(f'[data-story="{event}"]').click()
                    inspect(f"{language}-{mode}-{event}")
        tab.locator('[data-story="forms"]').click()
        inspect("forms")
        tab.locator("#lang").click()
        assert tab.locator("#stages").get_attribute("data-key") == "forms"
        tab.locator("#run summary").click()
        width()
        exists = set()
        for k, z in m["rows"]["desktop"].items():
            if "-print-" in k:
                exists.update(f"{k}-{name}.png" for name in ("front", "prompt", "back"))
            if z["first"]["packet"]:
                parts = ["first", "question"] + (
                    ["last"] if z["second"]["packet"] else []
                )
                exists.update(
                    f"{k}-{name}.{ext}" for name in parts for ext in ("eqg", "png")
                )
        exists.update(
            f"forms-{name}.{ext}"
            for name in ("first", "question")
            for ext in ("eqg", "png")
        )
        assert exists == set(archive)
        assert seen == [url] and not errors, (seen, errors)
        return dict(
            width=shape["width"],
            height=shape["height"],
            emulated_phone=small,
            checked=dict(answers),
            downloads=archive,
            offline_after_arrival=True,
        )
    finally:
        tour.close()


def main(which, pin, html):
    if not __debug__ or which not in {"published", "local"}:
        raise ValueError("Run the full check")
    data = (EVIDENCE / "desk/result.json").read_bytes()
    assert digest(data) == pin and digest(FILE.read_bytes()) == html
    m = json.loads(data)
    assert m["verified"] and len(m["scores"]) == 8
    url = REMOTE if which == "published" else FILE.resolve().as_uri()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as api:
        browser = api.chromium.launch(
            headless=True, args=["--disable-background-networking", "--disable-gpu"]
        )
        try:
            reports = [run(browser, m, url, small) for small in (False, True)]
            for key in ["checked", "downloads"]:
                assert reports[0][key] == reports[1][key]
            result = dict(
                url=REMOTE if which == "published" else "link.html",
                sha256=html,
                browser=pin,
                engine=browser.version,
                tests=reports,
                source=digest(Path(__file__).read_bytes()),
            )
        finally:
            browser.close()
    raw = (json.dumps(result, sort_keys=True, indent=2) + "\n").encode()
    path = EVIDENCE / "site.json" if which == "published" else OUTPUT / "file.json"
    if not path.exists() or which == "local":
        path.write_bytes(raw)
    assert path.read_bytes() == raw
    print(
        sum(reports[0]["checked"].values()), len(reports[0]["downloads"]), digest(raw)
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
