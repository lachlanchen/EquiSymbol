"""Re-open the first constrained hit and miss per task on the real CPU reader."""

import json
import os
from pathlib import Path
import sys
from time import perf_counter

from playwright.sync_api import sync_playwright
from research.visual_desk.browser import Probe, information, URL
from research.visual_desk.held import start, source, denied
from research.answer_address import emit
from . import study as s
from .study import c


def attempts(first, second):
    for r in emit.calc.rows(first, "dev/inputs.gz"):
        yield (r["id"], "typed", "drop"), r["passage"], r["question"]
    for r, p, q in emit.photos(first, second):
        yield (r["id"], r["view"], r["corpus"]), p, q


def selected(pin):
    v = s.read("verification", pin)
    t = s.read("result", v["result"])
    assert v["verified"] and v["optional"] and t["decision"]["optional"]
    x = s.read("projection", t["projection"])
    f = s.read("fit", x["fit"])
    assert f["verified"] and t["fit"] == x["fit"]
    reader = f["files"]["reader.json"]
    seen = set()
    rows = zip(
        attempts(*emit.panels()),
        s.rows(x, "decisions.gz"),
        s.rows(t, "outcomes.gz"),
        strict=True,
    )
    for (keys, p, q), proposal, r in rows:
        assert (
            keys
            == tuple(r[k] for k in ("id", "view", "corpus"))
            == tuple(proposal[k] for k in ("id", "view", "corpus"))
        )
        if r["view"] == "moved":
            continue
        tag = "-".join([r["view"], r["corpus"], "hit" if r["paired"]["em"] else "miss"])
        if tag in seen:
            continue
        seen.add(tag)
        yield tag, p, q, reader, proposal, r["paired"]
    assert len(seen) == 8


def send(tab, expected, tag, d):
    if expected is None:
        return None, denied(tab)
    if expected["response"] is not None:
        r, _ = tab.send(tag, d)
        return r, None
    with tab.tab.expect_response(lambda r: r.url == URL + "/answer") as event:
        tab.click("submit")
    r = json.loads(tab.body(event.value).splitlines()[-1])["result"]
    tab.box("result").wait_for()
    tab.box("notes").filter(has_text="No answer selected").wait_for()
    assert (
        not r["locations"]
        and r["action"] == "declined"
        and not r["strips"].get("answer")
    )
    assert tab.box("usepage").is_hidden()
    tab.check()
    return r, None


def check(tab, d, cases):
    for tag, p, q, reader, proposal, grade in cases:
        if p is None or q is None:
            assert "error" in proposal
            yield dict(tag=tag, missing=True, matched=False)
            continue
        start(tab, "unified", p)
        source(tab, "askbox", q)
        t = perf_counter()
        pred = proposal.get("answer")
        r, err = send(tab, pred, tag, d)
        result = dict(
            tag=tag,
            missing=False,
            error=err,
            seconds=perf_counter() - t,
            expected=grade["status"],
        )
        if r:
            assert (
                r["reader"] == "unified"
                and r["release"] == reader
                and r["native"]
                and not r["used_previous"]
            )
            assert r["gate"]["threshold"] == pred["gate"]["cutoff"]
            action = r["action"]
            drift = abs(r["gate"]["score"] - pred["gate"]["log_odds"])
            answer = pred["response"]
            addr = [(a["start"], a["stop"]) for a in r["locations"]]
            packet = r["strips"].get("answer", {}).get("packet")
            goal = answer["output"]["packet"] if answer else None
            expect = (
                [(a["start"], a["stop"]) for a in answer["operands"]] if answer else []
            )
            match = (
                addr == expect
                and packet == goal
                and action == (answer["operation"] if answer else "declined")
            )
            result.update(
                action=action, output=packet, matched=match, score_difference=drift
            )
        else:
            result.update(matched=grade["status"] == "failed")
        shot = d / (tag + ".png")
        tab.snap(shot)
        result["display"] = c.sha(shot)
        yield result


def main(pid, pin, name):
    assert __debug__ and name.isalnum()
    dest = s.W / name
    dest.mkdir(mode=0o700, exist_ok=False)
    cases = list(selected(pin))
    rows = {}
    with sync_playwright() as pw:
        b = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for phone in (False, True):
                label = "phone" if phone else "desktop"
                d = dest / label
                d.mkdir()
                tab = Probe(b, False, phone)
                rows[label] = list(check(tab, d, cases))
                tab.close()
        finally:
            b.close()
    allrows = rows["desktop"] + rows["phone"]
    passed = (
        all(r["matched"] and not r["missing"] for r in allrows) and len(allrows) == 16
    )
    print(
        passed,
        c.save(
            dest / "result.json",
            dict(
                initial=pin,
                verified=passed,
                source=c.sha(Path(__file__)),
                browser=c.sha(Path("research/visual_desk/browser.py")),
                rows=rows,
                reader=information(pid),
                client=information(os.getpid()),
            ),
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
