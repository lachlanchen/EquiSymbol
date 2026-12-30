"""Open saved readings without a server and compare bytes with the live client."""

from pathlib import Path
import os
import sys

import ilm_client as client
from research.reading_conversation import browser as ui
from research.visual_dialogue import common as c
from research.passage_application import examples
from . import check

A = c.BASE / "reading-notebook"
R = Path("research/reading_notebook")
PLAN = "1db36638c1518c410df17f2a7fadd56068fa94a45035323be9167c6079b196f0"
DESK = Path("equisymbol/document_eye")


def row(reply):
    return dict(
        mode=reply.record["mode"],
        stop=reply.stop,
        complete=reply.complete,
        answer=reply.text,
        files={
            k: v for k, v in reply.files.items() if k.endswith((".png", ".eqg", ".eqp"))
        },
    )


def tab(win, lang, problems):
    t = win.new_page(
        viewport=check.WIDE if lang == "en" else check.NARROW,
        locale="en-US" if lang == "en" else "zh-CN",
    )
    t.on("pageerror", lambda e: problems.append("page error"))
    t.on(
        "request",
        lambda r: None
        if r.url.startswith((ui.ROOT, "blob:", "data:"))
        else problems.append("external request"),
    )
    assert t.goto(ui.ROOT).ok
    t.locator("#send:enabled").wait_for()
    return t


def export(t, whole=False):
    target = t.locator("#thread article").last
    name = "notebook" if whole else "reading"
    with t.expect_download(timeout=30000) as item:
        target.locator('button[data-save="' + name + '"]').click()
    value = check.pull(item.value)
    assert b"blob:" not in value and b"127.0.0.1:8269" not in value
    return value


def verify(win, t, data, expected, *, lang, keys, save=False):
    for k in keys:
        if k:
            assert len(k) >= 10 and k.encode() not in data
    snap = None
    if save:
        for name in ("first.html", "first.png"):
            assert not (A / name).exists()
        snap = A / "first.png"
    stats = check.inspect(win, data, expected, language=lang, picture=snap)
    if save:
        c.install(A / "first.html", lambda f: f.write(data))
        assert c.sha(A / "first.html") == stats["sha256"]
        stats["desktop_sha256"] = c.sha(snap)
    assert not t.locator("#thread article .save-sheet button:disabled").count()
    return stats


def reset(t):
    t.locator("#reset").click()
    assert not t.locator("#thread article").count()
    assert not t.locator("button[data-save]").count()


def reports(win, pin, problems):
    cases = c.read(examples.A / "cpu.json", pin)
    panel = c.read(examples.A / "questions.json", examples.ITEMS)
    readings = [r for r in cases["entries"] if r["method"] == "picture"]
    assert len(panel) == 6 and len(readings) == 12
    results = []
    first = True
    for j, v in enumerate(panel):
        key = v["key"]
        d = examples.D / key
        lang = "en" if not j % 2 else "zh-Hans"
        t = tab(win, lang, problems)
        t.locator("#page").set_input_files(d / "page.png")
        records = []
        tokens = []
        receipt = dict(panel=key, locale=lang, sheets=[])
        for i in (1, 2):
            q = d / f"q{i}.png"
            t.locator("#qfile").set_input_files(q)
            expected = next(
                r for r in readings if r["key"] == key and r["position"] == i
            )
            if "error" in expected:
                with t.expect_response("**/read") as event:
                    t.locator("#send").click()
                assert event.value.status == 400
                receipt["refused"] = i
                break
            raw, _ = ui.click(t, fresh=i == 1)
            reply = client._checked(raw)
            examples.replay(examples.step_data(reply), expected["reading"])
            records.append(dict(**row(reply), label=q.name))
            tokens.append(raw.get("continuation"))
            data = export(t, i == 2)
            approved = first and i == 2
            stats = verify(win, t, data, records, lang=lang, keys=tokens, save=approved)
            receipt["sheets"].append(stats)
            if i == 1:
                # The UI must stop if even one saved digest changes after inference.
                denied = t.evaluate("""async ()=>{
                const card=savedReadings.get(document.querySelector('#thread article'));
                try {
                   await notebook([{...card,files:card.files.map((a,i)=>i?a:{...a,expected:'0'.repeat(64)})}],false);
                } catch(e) {return e.message==='integrity'}
                return false;
                }""")
                assert denied
        reset(t)
        t.close()
        first = False
        results.append(receipt)
        print(key, "verified", len(records), flush=True)
    assert (
        sum(len(v["sheets"]) for v in results)
        + sum(3 - v["refused"] for v in results if "refused" in v)
        == 12
    )
    return results


def companion(win, problems):
    from research.history_inquiry import browser as book

    t = tab(win, "en", problems)
    items = []
    raw, _ = ui.issue(t, ui.x.SCHEDULE[0], page=ui.older.NOTICE)
    r = client._checked(raw)
    assert r.record["mode"] == "discuss"
    items.append(
        verify(win, t, export(t), [row(r)], lang="en", keys=[raw.get("continuation")])
    )
    reset(t)
    examples, refs, _ = book.materials()
    t.locator("#action").select_option(book.MODE)
    t.locator("#edition").select_option(examples[0]["edition"])
    t.locator("#words").fill(refs[0]["question"])
    raw, _ = ui.click(t, fresh=True)
    reply = client._checked(raw)
    book.compare(reply, examples[0])
    items.append(
        verify(
            win, t, export(t), [row(reply)], lang="en", keys=[raw.get("continuation")]
        )
    )
    reset(t)
    t.close()
    return items


def main(role, pin=None):
    stamp = c.timeline()
    assert len(os.sched_getaffinity(0)) == 1 and role in ("offline", "companion")
    code = [
        R / "live.py",
        R / "check.py",
        c.check(A / "protocol.md", PLAN),
        "ilm_client.py",
        DESK / "room.js",
        DESK / "room.css",
        DESK / "room.html",
        "research/reading_conversation/browser.py",
        "research/passage_application/examples.py",
    ]
    if role == "offline":
        code.extend(
            [
                c.check(examples.A / "cpu.json", pin),
                c.check(examples.A / "questions.json", examples.ITEMS),
            ]
        )
    else:
        code.extend(["research/history_inquiry/browser.py", ui.older.NOTICE])
    b = c.pins(code)
    problems = []
    path = A / (role + ".json")
    assert not path.exists()
    with check.sync_playwright() as pw:
        win = pw.chromium.launch(**check.COMMON)
        try:
            rev = win.version
            checks = (
                reports(win, pin, problems)
                if role == "offline"
                else companion(win, problems)
            )
        finally:
            win.close()
    c.verify(b)
    assert not problems
    cost = c.cost(stamp)
    assert cost["memory.swap.peak"] == "0" and cost["wall_s"] < 2100
    sha = c.save(
        path,
        dict(
            verified=True, checks=checks, bindings=b, role=role, browser=rev, cost=cost
        ),
    )
    print(role, sha, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
