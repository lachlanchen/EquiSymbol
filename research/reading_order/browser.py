"""Turn the recorded chains into inspectable results on the existing local desk."""

from contextlib import contextmanager
from itertools import islice
import json
import sys
from threading import Thread
from time import perf_counter
from zipfile import ZipFile

from playwright.sync_api import sync_playwright
from equisymbol.coherent_reading.reader import Reader
from equisymbol.following_ink import desk
from equisymbol.following_ink.runtime import Engine
from equisymbol.paired_stream import PairedStrip
from equisymbol.reading_order import application as app
from research.ink_translation import browser as old
from research.following_ink import browser as everyday
from . import study as s, emit, reserve
from .study import c, fitted

PLAN = "2291b4e61ade8947ca6899031e635b5ccf8f42f149c7be388d44b13193dc46ce"
MATCH = "local-checks.jsonl.gz"


@contextmanager
def session(studio, choices):
    with app.Local(studio, choices) as server:
        worker = Thread(target=server.serve_forever, args=(0.15,))
        worker.start()
        try:
            yield server.url + "/"
        finally:
            server.shutdown()
            worker.join(12)
            assert not worker.is_alive()


def submit(pg, mode, reuse=False, refuse=False):
    start = perf_counter()
    count = []

    def call(r):
        if r.url.endswith("/read"):
            count.append(r.url)

    pg.on("request", call)
    try:
        pg.locator("#submit").click()
        pg.wait_for_function("()=>!document.querySelector('#submit').disabled")
    finally:
        pg.remove_listener("request", call)
    elapsed = perf_counter() - start
    if refuse:
        assert (
            pg.locator("#error").is_visible() and not pg.locator("#ready").is_visible()
        )
        return dict(refused=True, wall_s=elapsed), {}, None
    if pg.locator("#error").is_visible():
        raise AssertionError("Unexpected request error")
    y = old.pull(pg, "saveMiddle")
    z = old.pull(pg, "save")
    log = json.loads(old.pull(pg, "log"))
    assert (
        log["operation"] == mode
        and log["reused"] == reuse
        and len(count) == (1 if reuse else 2)
    )
    assert (
        c.digest(y)
        == log["first"]["reply_sha256"]
        == log["second"]["input_sha256"]
        == log["intermediate"]
    )
    assert c.digest(z) == log["second"]["reply_sha256"] == log["output"]
    assert log["input"] == log["first"]["input_sha256"]
    locus = log["second" if mode == "page" else "first"]
    assert (
        log["question"] == locus["question_sha256"]
        and log["selection"] == locus["bounds"]
    )
    write = log["first" if mode == "page" else "second"]["translation"]
    assert log["complete"] == write["complete"]
    assert not write["edited"]
    middle = PairedStrip.loads(y)
    result = PairedStrip.loads(z)
    from radial.ilm.tokens import lexicon

    def visible(layer):
        return "".join(lexicon().known(x) or "\ufffc" for x in layer.reading.cells)

    assert visible(result) == pg.locator("#outputText").text_content()
    orig = pg.evaluate("()=>last.source.text")
    markings = pg.locator("#linked mark").all_text_contents()
    selected = [orig[lo:hi] for lo, hi in log["range"]]
    assert list(markings) == (
        [visible(result), *selected] if mode == "page" else selected
    )
    if mode == "page":
        assert middle.select(*log["selection"]) == result
        i, j = log["selection"]
        rows = write["source_cells"]
        expected = []
        for part in write["parts"]:
            lo, hi = part["target_marks"]
            if set(range(i, j)).intersection(range(lo, hi)):
                a, b = part["source_marks"]
                expected.append([rows[a], rows[b - 1] + 1])
        assert log["range"] == expected
    else:
        i, j = log["selection"]
        assert orig[i:j] == visible(middle)
    assert pg.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    values = {
        k: log[k]
        for k in (
            "input",
            "intermediate",
            "output",
            "question",
            "complete",
            "selection",
            "range",
            "reused",
            "seconds",
            "unsupported",
        )
    }
    return (
        dict(values, refused=False, wall_s=elapsed),
        {"middle": y, "answer": z},
        visible(result),
    )


def trial(pg, tag, mode, files):
    old.clear(pg, mode)
    pg.locator("#group").click()
    pg.locator("#pRemove").wait_for()
    obs = []
    for j, words in enumerate((everyday.Q1, everyday.Q2, everyday.Q1)):
        if j == 1:
            pg.locator("#moreQuestions").click()
        if j == 2:
            old.clear(pg, mode)
            photo = everyday.site.r.print_page(everyday.CHANGE, "en")
            old.attach(pg, photo, "different.png")
        pg.locator("#q").fill(words)
        row, payload, text = submit(pg, mode, reuse=(mode == "page" and j == 1))
        obs.append(dict(row, reply=text, asked=words))
        stem = f"{tag}-{mode}-{j}"
        for name, raw in payload.items():
            files[stem + "-" + name + ".eqr"] = raw
        pg.evaluate("window.scrollTo(0,0)")
        files[stem + ".png"] = pg.screenshot(full_page=True)
    assert obs[0]["input"] == obs[1]["input"] != obs[2]["input"]
    if mode == "page":
        assert obs[0]["intermediate"] == obs[1]["intermediate"]
    pg.locator("#reuse").click()
    pg.locator("input[value='read']").check()
    pg.locator("#submit").click()
    pg.wait_for_function("()=>!document.querySelector('#submit').disabled")
    assert old.pull(pg, "save") == payload["answer"]
    return obs


def original(pg, mode, document, output):
    with ZipFile(s.file(document, reserve.IMAGES)) as images:
        for row, case in islice(
            zip(
                s.rows(document, reserve.SOURCES),
                s.rows(output, emit.OUTPUT),
                strict=True,
            ),
            4,
        ):
            assert row["group"] == case["group"]

            def pic(pin):
                raw = images.read(pin + ".png")
                assert c.digest(raw) == pin
                return raw

            old.clear(pg, mode)
            old.attach(pg, pic(row["en"]["page"]), "page.png")
            t = case["outcomes"]
            reused = False
            for i in ("0", "1"):
                if i == "1":
                    pg.locator("#qRemove").click()
                key = row["zh"]["questions"][int(i)]
                old.attach(pg, pic(key), "question.png", "q")
                finish = t[mode + i]
                middle = t["writing" if mode == "page" else "quote_selection" + i]
                section = finish if mode == "page" else middle
                expected = finish["packet"]
                result, _, _ = submit(pg, mode, reuse=reused, refuse=not bool(expected))
                if expected:
                    assert result["input"] == t["en"]["packet"]
                    assert result["question"] == t["q_zh" + i]["packet"]
                    assert (
                        result["intermediate"] == middle["packet"]
                        and result["output"] == expected
                    )
                    prev = section["detail"]
                    assert result["selection"] == prev["bounds"]
                    assert result["range"] == (
                        [x["source"] for x in prev["contexts"]]
                        if mode == "page"
                        else [prev["bounds"]]
                    )
                reused = mode == "page" and bool(middle["packet"])
                yield dict(
                    group=row["group"],
                    index=i,
                    mode=mode,
                    expected=expected,
                    complete_path=finish["complete"],
                    actual=result,
                )


def main(pin):
    t, b = s.begin(
        "browser",
        c.check(s.path("audit"), pin),
        c.check(s.A / "application.md", PLAN),
        *emit.BIND,
        s.R / "browser.py",
        s.E / "compare.js",
        s.E / "application.py",
        "tools/ilm-bridge",
        *everyday.bindings(s.READER),
        fitted.R / "browser.py",
        gpu=True,
    )
    audit = s.read("audit", pin)
    output = s.read("outputs", audit["outputs"])
    release = fitted.read("browser", output["browser"])
    doc = s.read("reservation", output["reservation"])
    enabled = [k for k in ("page", "quote") if audit["decision"]["eligible"][k]]
    choices = enabled or ["page", "quote"]
    menu = app.ui(choices)
    proofs = {}
    observations = {}
    checks = []
    board = fitted.earlier.energy.energy()
    start = perf_counter()
    with Reader() as eye:
        engine = Engine.load(
            index=fitted.file(release, emit.INDEX), device="cuda", trial=True
        )
        assert (
            eye.patch == output["spec"]["eye"]
            and engine.sha == output["spec"]["weights"]
        )
        restore = perf_counter() - start
        with session(desk.Desk(eye, engine), choices) as url, sync_playwright() as play:
            browser = play.chromium.launch(
                headless=True,
                args=[
                    "--disable-gpu",
                    "--disable-background-networking",
                    "--disable-extensions",
                ],
            )
            try:
                version = browser.version
                for phone in (False, True):
                    tag = "phone" if phone else "desktop"
                    context = browser.new_context(
                        viewport=dict(
                            width=390 if phone else 1410, height=844 if phone else 1020
                        ),
                        locale="zh-CN" if phone else "en-US",
                        is_mobile=phone,
                        has_touch=phone,
                        accept_downloads=True,
                    )
                    pg = context.new_page()
                    pg.set_default_timeout(115000)
                    errors = []
                    traffic = []
                    pg.on("pageerror", lambda e: errors.append(str(e)))
                    pg.on("request", lambda r: traffic.append(r.url))
                    pg.goto(url)
                    observations[tag] = {}
                    for mode in choices:
                        observations[tag][mode] = trial(pg, tag, mode, proofs)
                        if not phone:
                            checks.extend(original(pg, mode, doc, output))
                    assert not errors and all(v.startswith(url) for v in traffic)
                    print(tag, choices, len(checks), flush=True)
                    context.close()
            finally:
                browser.close()
    for mode in choices:
        for x, y in zip(
            observations["desktop"][mode], observations["phone"][mode], strict=True
        ):
            for k in (
                "input",
                "output",
                "question",
                "intermediate",
                "reply",
                "range",
                "selection",
                "complete",
                "reused",
            ):
                assert x[k] == y[k]
    verified = {
        k: sum(v["complete_path"] and v["mode"] == k for v in checks) for k in choices
    }
    assert len(checks) == 8 * len(choices)
    sampled = {}
    for name, raw in proofs.items():
        f = s.A / "examples" / name
        if not f.exists():
            c.install(f, lambda fp: fp.write(raw))
        sampled[name] = c.sha(c.check(f, c.digest(raw)))
    s.finish(
        "browser",
        t,
        b,
        board=board,
        version=version,
        audit=pin,
        outputs=audit["outputs"],
        writer=engine.sha,
        attempted=choices,
        enabled=enabled,
        checked=all(verified.values()),
        completed=verified,
        per=8,
        ui_sha256=c.digest(menu),
        restore_s=restore,
        bindings_ui=observations,
        authored=sampled,
        examples=everyday.CHANGE,
        files={MATCH: c.rows(s.W / MATCH, checks)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
