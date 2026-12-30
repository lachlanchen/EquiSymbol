"""Test the installed, stateful page reader over both actual user interfaces."""

from pathlib import Path
import sys
import subprocess
import json
from tempfile import TemporaryDirectory
from playwright.sync_api import sync_playwright

import ilm_client as client
from research.reading_conversation import browser, integration
from . import study as t, delivery
from .study import c

STAGE = "desk"
FILES = (
    *delivery.FILES,
    t.R / "desk.py",
    "tools/ilm",
    "tools/ilm-read",
    "ilm_client.py",
    "research/reading_conversation/browser.py",
    "research/reading_conversation/integration.py",
    "research/reading_conversation/layout.py",
    *(
        "equisymbol/document_eye/" + name
        for name in (
            "room.py",
            "room.css",
            "room.html",
            "room.js",
            "question_series.py",
        )
    ),
)


def confirm(answer, ref, i):
    r = answer.record
    assert r["mode"] == "study" and r["number"] == i + 1
    assert r["reading"]["action"] == ref["action"]
    assert r["reading"]["previous"] == ref["previous"]
    assert answer.text == ref["wording"] and r["question"]["packet"] == ref["question"]
    assert ref["origin"] == c.digest(answer.files["source.eqg"])
    assert ref["output"] == c.digest(answer.glyphs)
    with TemporaryDirectory() as here:
        out = Path(here) / "issued"
        answer.save(out)
        restored = integration.saved(out)
        assert restored.record == r and restored.files == answer.files
        paper = delivery.channel(out, "page", r["page"])
        delivery.channel(out, "question", r["question"])
        src = delivery.channel(out, "source", r["reading"]["source"])
        delivery.channel(out, "answer", r["reading"]["answer"])
        if ref.get("support"):
            support = r["reading"]["support"]
            viewed = delivery.channel(out, "support", support["stream"])
            assert viewed.cells == paper.cells[support["start"] : support["stop"]]
            assert ref["support"] == c.digest(answer.files["support.eqg"])
        if ref["place"]:
            a, b = ref["place"]
            assert paper.cells[a:b] == src.cells
            assert (
                c.digest(answer.files["context.png"])
                == r["reading"]["evidence"]["preview"]
            )


def api(reader, case, example):
    out = []
    for i, (q, k) in enumerate(zip(case["questions"], example["calls"], strict=True)):
        answer = (
            reader.ask(q, case["passage"], mode="study") if not i else reader.follow(q)
        )
        assert reader.can_follow
        confirm(answer, k, i)
        out.append(answer.seconds)
    return out


def command(case, example, base):
    calls = [
        str(integration.EXECUTABLE),
        "--mode",
        "study",
        "--passage",
        case["passage"],
        case["questions"][0],
        "--out",
        "cli",
    ]
    for q in case["questions"][1:]:
        calls += ["--follow", q]
    p = subprocess.run(calls, cwd=base, capture_output=True, text=True, timeout=240)
    assert p.returncode in (0, 3), p.stderr[:120]
    items = [json.loads(k) for k in p.stdout.splitlines()]
    assert len(items) == 5
    for i, (row, ref) in enumerate(zip(items, example["calls"], strict=True)):
        obj = integration.saved(base / "cli" / f"{i+1:02d}")
        confirm(obj, ref, i)
        assert row["text"] == obj.text and row["stop"] == obj.stop


def site(engine, case, example, mobile, issues, base):
    tab = engine.new_page(
        viewport=dict(width=395, height=848)
        if mobile
        else dict(width=1380, height=928),
        locale="zh-CN" if mobile else "en-US",
    )
    tab.on("pageerror", lambda e: issues.append(str(e)))
    tab.on(
        "request",
        lambda r: None
        if r.url.startswith((browser.ROOT, "blob:", "data:"))
        else issues.append("non-local"),
    )
    tab.on("console", lambda m: issues.append(m.text) if m.type == "error" else None)
    assert tab.goto(browser.ROOT).ok
    tab.locator("#send:enabled").wait_for()
    tab.locator("#action").select_option("study")
    tab.locator("#paste").click()
    tab.locator("#passage").fill(case["passage"])
    tab.locator("#passageForm button[type=submit]").click()
    tab.locator("#editor").wait_for(state="hidden")
    shots = {}
    for i, (q, ref) in enumerate(zip(case["questions"], example["calls"], strict=True)):
        tab.locator("#words").fill(q)
        raw, _ = browser.click(tab, fresh=i == 0)
        assert raw["continuation"]
        confirm(client._checked(raw), ref, i)
        if i in (0, 3):
            name = ("phone" if mobile else "desktop") + f"-{i+1}.png"
            browser.capture(tab, base / name)
            shots[name] = (base / name).read_bytes()
    tab.locator("#reset").click()
    assert tab.locator("#thread article").count() == 0
    tab.close()
    return shots


def main(network, pin):
    if network == "cited":
        from research.marked_evidence import study as s
    elif network == "english":
        s = t
    else:
        assert network == "bilingual"
        from research.shared_turns import study as s
    start, bind = s.begin(STAGE, *FILES, s.path("delivery"))
    checked = s.read("delivery", pin)
    assert checked["network"] == network and checked["verified"]
    assert int(c.cost(start)["memory.max"]) <= 9 << 30
    sealed = list(s.rows(checked, "probes.gz"))
    case = next(delivery.readings())
    expected = sealed[0]
    assert expected["note"] == "Totals" and expected["view"] == "type"
    reader = client.Reader()
    cap = reader.capabilities()
    assert cap["study"] == network
    timings = api(reader, case, expected)
    issues = []
    with TemporaryDirectory(dir=s.W) as root, sync_playwright() as pw:
        folder = Path(root)
        command(case, expected, folder)
        results = {}
        engine = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-background-networking",
                "--disable-gpu",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            for phone in (False, True):
                results.update(site(engine, case, expected, phone, issues, folder))
        finally:
            engine.close()
    assert not issues, issues
    marks = {}
    for name, pixels in results.items():
        marks[name] = c.install(s.A / "installed" / name, lambda f: f.write(pixels))
    s.finish(
        STAGE,
        start,
        bind,
        delivery=pin,
        network=network,
        reader=checked["reader"],
        times=timings,
        views=marks,
        commands=5,
        api=5,
        browser=10,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
