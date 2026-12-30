"""Read both questions from actual printing, reuse both streams, and check question captures."""

import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter

from playwright.sync_api import sync_playwright
import ilm_client as client
from research.reading_conversation import browser, integration
from research.turn_memory import desk
from . import study as s, emit as e
from .study import c


def sample(receipt):
    chain = s.read("seal-english", receipt["seal"])
    run = s.read("english", chain["source"])
    previous = e.previous("english", run["delivery"])[0]
    first = {}
    for (_, row), test in zip(
        e.requests("english", previous), s.rows(run, s.keys("english")[1]), strict=True
    ):
        body, face, method, page, qs = row
        if method not in ("stream", "typed") or any(
            r["stop"] != "complete" for r in test["events"]
        ):
            continue
        assert test["id"] == body["id"] and c.digest(page) == test["source"]
        key = (body["corpus"], face, method)
        first.setdefault(key, (page, qs, test))
    assert len(first) == 8
    for (name, face, method), (page, qs, test) in sorted(first.items()):
        yield name + "-" + method, face, page, qs, test


def verify(raw, folder):
    found = client._checked(raw)
    assert found.record["reading"]["network"] == "printed"
    assert found.record["mode"] == "study"
    assert found.record["reading"]["support"]["stream"]["marks"] > 0
    dest = folder / str(len(list(folder.iterdir())))
    found.save(dest)
    saved = integration.saved(dest)
    assert found.record == saved.record and found.files == saved.files
    return found


def replay(tab, page, questions, expected, root):
    tab.locator("#reset").click()
    tab.locator("#tasklist [data-for=study]").click()
    assert tab.locator("#action").input_value() == "study"
    toggle = tab.locator("#lineCamera")
    if toggle.count() and toggle.get_attribute("aria-pressed") != "true":
        toggle.click()
        assert toggle.get_attribute("aria-pressed") == "true"
    tab.locator("#page").set_input_files(
        dict(name="sheet.png", mimeType="image/png", buffer=page)
    )
    traces = []
    for i, (q, target) in enumerate(zip(questions, expected["events"], strict=True)):
        if isinstance(q, str):
            tab.locator("#words").fill(q)
        else:
            tab.locator("#qfile").set_input_files(
                dict(name="ask.png", mimeType="image/png", buffer=q)
            )
        raw, _ = browser.click(tab, fresh=i == 0)
        reply = verify(raw, root)
        r = reply.record
        view = r["reading"]
        if isinstance(q, bytes):
            assert (
                c.digest(reply.files["query-capture.eqg"]) == view["capture"]["packet"]
            )
            assert view["question_format"] == "image" and target["query_cuts"]
        else:
            assert view["capture"] is None
        assert view["number"] == i + 1 and view["previous"] == target["previous"]
        assert view["question"]["packet"] == target["question"]["sha"]
        assert view["answer"]["packet"] == target["answer"]["sha"]
        assert view["source"]["packet"] == target["original"]["sha"]
        if target["start"] is None:
            assert view["evidence"] is None
        else:
            loc = view["evidence"]
            assert (loc["start"], loc["stop"], loc["boxes"]) == (
                target["start"],
                target["end"],
                target["boxes"],
            )
        assert view["changed"] and view["view"]["marks"] == r["page"]["marks"]
        assert view["view"]["packet"] == target["page"]["sha"]
        traces.append(
            dict(
                answer=view["answer"]["packet"],
                source=view["source"]["packet"],
                count=view["number"],
                changed=len(view["changed"]),
                role=view["action"],
            )
        )
    row = tab.locator("#thread article").nth(1)
    opt = row.locator("details").last
    if not opt.evaluate("n => n.open"):
        opt.locator("summary").click()
    calls = []
    for name in ("page", "view"):
        key = name + ".eqg"
        selector = opt.locator("button[data-register=" + name + "]")
        selector.click()
        tab.locator("#words").fill(
            "Who is mentioned?" if isinstance(questions[0], bytes) else questions[0]
        )
        raw, files = browser.click(tab, fresh=True)
        check = verify(raw, root)
        assert check.record["number"] == 1 and not check.record["follow"]
        assert check.record["reading"]["input"] == "glyphs"
        assert files["page.eqg"] == reply.files[key]
        calls.append(
            dict(
                name=name,
                reading=check.record["reading"]["page"],
                answer=c.digest(files["answer.eqg"]),
            )
        )
    assert calls[0]["reading"] != calls[1]["reading"]
    assert tab.evaluate("document.documentElement.scrollWidth<=window.innerWidth+1")
    if toggle.count():
        toggle.click()
        assert toggle.get_attribute("aria-pressed") == "false"
        assert tab.locator("#fresh").is_hidden()
    return dict(turns=traces, returned=calls)


def main(pin):
    t, b = s.begin(
        "desk",
        *desk.FILES,
        "equisymbol/desktop_capture.py",
        s.R / "desk.py",
        s.R / "emit.py",
        c.check(s.path("result-english"), pin),
    )
    receipt = s.read("result-english", pin)
    assert (
        receipt["verified"] and receipt["qualifies"] and all(receipt["gates"].values())
    )
    api = client.Reader()
    cap = api.capabilities()
    assert cap["study"] == "cited" and cap["line_camera"] is True
    trials = []
    for key, face, asset, qs, trial in sample(receipt):
        for i, (q, target) in enumerate(zip(qs, trial["events"], strict=True)):
            reply = (
                api.ask(q, asset, mode="study", lines=True) if i == 0 else api.follow(q)
            )
            assert (
                reply.record["reading"]["network"] == "printed"
                and reply.record["number"] == i + 1
            )
            assert reply.record["reading"]["previous"] == target["previous"]
            assert c.digest(reply.files["answer.eqg"]) == target["answer"]["sha"]
            trials.append(
                dict(
                    method=key,
                    face=face,
                    turn=i + 1,
                    answer=c.digest(reply.files["answer.eqg"]),
                )
            )
    ordinary = api.ask(
        "Who is mentioned?", "The presenter arrived yesterday.", mode="study"
    )
    assert (
        ordinary.record["reading"]["network"] == "cited"
        and ordinary.record["number"] == 1
    )
    assert len(trials) == 16
    issues = []
    data = []
    starts = perf_counter()
    with TemporaryDirectory(dir=s.W) as wk, sync_playwright() as pw:
        folder = Path(wk)
        browser_app = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            for i, (key, face, asset, qs, trial) in enumerate(sample(receipt)):
                mobile = bool(i % 2)
                tab = browser_app.new_page(
                    viewport=dict(width=395, height=848)
                    if mobile
                    else dict(width=1380, height=928),
                    locale="zh-CN" if mobile else "en-US",
                )
                tab.on("pageerror", lambda err: issues.append(type(err).__name__))
                tab.on(
                    "request",
                    lambda r: None
                    if r.url.startswith((browser.ROOT, "blob:", "data:"))
                    else issues.append("external request"),
                )
                assert tab.goto(browser.ROOT).ok
                tab.locator("#send:enabled").wait_for()
                result = replay(tab, asset, qs, trial, folder)
                data.append(
                    dict(
                        key=key,
                        face=face,
                        mobile=mobile,
                        position=trial["position"],
                        image=c.digest(asset),
                        **result,
                    )
                )
                print(key, face, trial["position"], flush=True)
                tab.close()
        finally:
            browser_app.close()
    assert not issues and len(data) == 8
    s.finish(
        "desk",
        t,
        b,
        delivery=pin,
        same_reader=True,
        api=trials,
        returned_to_cited=True,
        observed=data,
        turns=32,
        photographed_questions=8,
        verified=True,
        elapsed=perf_counter() - starts,
    )


if __name__ == "__main__":
    main(sys.argv[1])
