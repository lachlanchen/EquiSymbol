"""Inspect actual local answers and pass their wire bytes between distinct printed pages."""

from base64 import b64decode
from pathlib import Path
import json
import re
import sys
import os
from time import perf_counter
from playwright.sync_api import sync_playwright
from radial.stream_folio import Folio
from equisymbol import linked_question as link
from equisymbol.day import reader
from research.visual_dialogue import common as c
from research.visual_desk.browser import Probe, URL, unpack, information
from research.visual_desk.held import source, start
from research.visual_reading.reserve import Print, encode

NAME = "question-desk"
PUB = c.BASE / NAME
ARCHIVE = c.HOME / NAME
HERE = Path("research/question_desk")
UI = Path("equisymbol/day")
PIN = "cb00f4a328dd284a030592b5f0a3c87a6d84dfd09e682df0de700a8f801b43f6"
DESIGN = "1b77479f81517f84d2327f1588c8f809e04b1b4ac10d6ca83a7f3db84a6083a5"
OLD = c.BASE / "reopened-answers/desktop.eqg"


def select():
    return reader.KEY, reader.PIN, []


def materials():
    cases = c.read(PUB / "eclipses.json", PIN)
    for lang in ("en", "zh"):
        data = cases[lang]
        font = Print(lang)
        for mode in ("type", "print"):

            def show(x):
                if mode == "type":
                    return x
                paper, loc = font.print(x)
                assert len(loc) == len(x) and all(font.stamp(g) is not None for g in x)
                return encode(paper, "clean")

            for n in range(2):
                name = f"{lang}-{mode}-" + ("solar", "lunar")[n]
                yield (
                    name,
                    lang,
                    data,
                    show(data["sources"][n]),
                    show(data["ask"][n]),
                    show(data["second"]),
                    n,
                )


def download(probe):
    with probe.tab.expect_download() as event:
        probe.click("save-join")
    assert event.value.suggested_filename == "question.eqg"
    return event.value.path().read_bytes()


def watch(probe, expected):
    endpoint = probe.box("apply-join")
    probe.box("composer").wait_for()
    probe.mount.locator("#apply-join:enabled").wait_for(timeout=12000)
    assert probe.box("joint-count").inner_text() == str(len(expected)) + " / 256"
    data = download(probe)
    assert link.marks(data) == expected and data == link.packet(expected)
    inp = probe.box("composer")
    assert inp.evaluate("e=>e.scrollWidth===e.clientWidth")
    probe.box("joined-ink img").evaluate("e=>e.decode()")
    assert endpoint.is_enabled()
    probe.check()
    return data


def compose(probe, raw, before, after, photo, *, use_file=False):
    cells = link.marks(raw)
    probe.click("join-file" if use_file else "compose")
    watch(probe, cells)
    if before:
        probe.box("before-ink").fill(before)
    if after:
        probe.box("after-ink").fill(after)
    intended = Folio(link.marks(before).cells + cells.cells + link.marks(after).cells)
    new = watch(probe, intended)
    msg = json.loads(probe.tab.evaluate("()=>window.__deskRead"))["result"]
    assert (msg["start"], msg["stop"]) == (len(before), len(before) + len(cells))
    assert msg["from_packet"] == c.digest(raw)
    payload, marks = unpack(
        dict(
            blobs=msg["blobs"], strips=dict(centre=msg["centre"], question=msg["strip"])
        )
    )
    assert marks["centre"] == cells and marks["question"] == intended
    assert payload[msg["strip"]["packet"]] == new
    assert payload[msg["strip"]["png"]] == b64decode(
        probe.box("joined-ink img").evaluate("e=>e.src.split(',')[1]")
    )
    if photo:
        probe.tab.screenshot(path=photo)
    probe.click("apply-join")
    probe.box("composer").wait_for(state="hidden")
    probe.box("askbox .attachment img").wait_for()
    assert probe.box("antecedent").is_hidden()
    return new, payload[msg["strip"]["png"]]


def submit(probe, key, pin, save, expected=None):
    with probe.tab.expect_response(lambda r: r.url == URL + "/answer") as event:
        probe.click("submit")
    msg = json.loads(probe.body(event.value).splitlines()[-1])
    assert "result" in msg, msg.get("error")
    req = event.value.request.post_data_json
    assert set(req) == {"mode", "reader", "page", "question", "previous"}
    assert req["mode"] == "lens" and req["previous"] is None
    r = msg["result"]
    probe.box("result").wait_for()
    probe.box("overlay").wait_for()
    probe.check()
    assert r["reader"] == key and r["release"] == pin
    assert not r["offered_previous"] and not r["used_previous"]
    blob, ink = unpack(r)
    if expected is not None:
        assert (
            req["question"]["kind"] == "pixels"
            and b64decode(req["question"]["data"]) == expected
        )
        assert ink["question"] == link.marks(expected)

    def sha(field):
        return c.digest(
            field["data"] if field["kind"] == "text" else b64decode(field["data"])
        )

    item = dict(
        input=sha(req["page"]),
        query=sha(req["question"]),
        observed_page=r["strips"]["page"]["packet"],
        observed_query=r["strips"]["question"]["packet"],
        page_channel=r["input"],
        question_channel=r["question_input"],
        action=r["action"],
        release=pin,
        answer=None,
        packet=None,
        png=None,
        opaque=None,
        seconds=r["seconds"],
    )
    if "answer" not in ink:
        assert r["action"] == "declined" and probe.box("compose").is_hidden()
        return item, None
    slot = r["strips"]["answer"]
    probe.box("ink img").wait_for()
    assert slot["marks"] > 0
    packet, frame = probe.down("EQG"), probe.down("PNG")
    if save:
        save.with_suffix(".eqg").write_bytes(packet)
        save.with_suffix(".png").write_bytes(frame)
    assert (
        frame
        == blob[slot["png"]]
        == b64decode(probe.box("ink img").evaluate("e=>e.src.split(',')[1]"))
    )
    assert blob[slot["packet"]] == packet and link.marks(packet) == ink["answer"]
    item.update(
        answer=slot["text"],
        packet=c.digest(packet),
        png=c.digest(frame),
        opaque=slot["unidentified"],
    )
    return item, packet


def compare(a, b):
    def scrub(d):
        return {k: v for k, v in d.items() if k != "seconds"}

    assert scrub(a) == scrub(b)


def exercise(probe, folder, inputs, mode):
    folder.mkdir()
    key, pin, _ = select()
    rows = {}
    for name, lang, data, first, q, second, n in materials():
        print(mode, name, flush=True)
        if (probe.box("window").get_attribute("lang") == "en") != (lang == "en"):
            probe.click("lang")
        start(probe, key, first)
        source(probe, "askbox", q)
        a, answer = submit(probe, key, pin, folder / (name + "-first"))
        assert a["input"] == c.digest(first) and a["query"] == c.digest(q)
        if inputs and isinstance(q, bytes):
            for k, raw in (("first", first), ("ask", q), ("second", second)):
                (inputs / (name + "-" + k + ".png")).write_bytes(raw)
        row = rows[name] = dict(first=a, second=None, reopened=None)
        if answer is None:
            continue
        shot = "print" in name
        joined, frame = compose(
            probe,
            answer,
            data["before"],
            data["after"],
            folder / (name + "-editor.png") if shot else None,
        )
        (folder / (name + "-question.eqg")).write_bytes(joined)
        (folder / (name + "-question.png")).write_bytes(frame)
        if probe.box("paper .attachment").is_visible():
            probe.box("paper .remove").click()
        source(probe, "paper", second)
        b, packet = submit(probe, key, pin, folder / (name + "-last"), joined)
        assert b["input"] == c.digest(second) and a["input"] != b["input"]
        row["second"] = b
        if shot:
            probe.snap(folder / (name + "-answer.png"))
        start(probe, key, second)
        source(probe, "askbox", joined)
        ret, again = submit(probe, key, pin, None, joined)
        assert again == packet
        compare(b, ret)
        row["reopened"] = ret
        print(a["answer"], b["answer"], flush=True)
    return rows


def safety(probe, folder):
    probe.click("clear")
    raw = OLD.read_bytes()
    assert len(link.marks(raw)) == 2
    source(probe, "askbox", raw)
    probe.click("join-file")
    watch(probe, link.marks(raw))
    probe.box("before-ink").fill("d" * 255)
    probe.box("join-error").wait_for()
    assert probe.box("apply-join").is_disabled() and probe.box("save-join").is_hidden()
    probe.click("join-cancel")
    assert probe.box("composer").is_hidden()
    outcome, png = compose(
        probe, raw, "比较", "的写法。", folder / "two-forms.png", use_file=True
    )
    assert link.marks(outcome).cells[2:4] == link.marks(raw).cells
    (folder / "two-forms.eqg").write_bytes(outcome)
    (folder / "two-forms-question.png").write_bytes(png)
    probe.click("clear")
    assert (
        probe.box("join-file").is_hidden()
        and probe.box("askbox textarea").input_value() == ""
    )
    return c.digest(outcome)


def grade(rows):
    score = {}
    for name, _, data, _, _, _, n in materials():
        a, b = rows[name]["first"], rows[name]["second"]
        body = re.sub(r"^the +", "", (a["answer"] or "").strip().casefold())
        entity = body == data["choices"][n].casefold()
        number = "" if not b else (b["answer"] or "")
        number = number.strip().casefold().replace(",", "").replace(" ", "")
        ok = bool(
            re.fullmatch(
                str(data["radius"][n]) + r"(?:km|kilometers?|千米|公里)?", number
            )
        )
        score[name] = dict(first=entity, second=ok, both=entity and ok)
    return score


def main(pid, tag):
    assert tag.isalnum()
    tick = c.start()
    os.umask(0o077)
    assert int(c.cost(tick)["memory.max"]) <= 7 << 30
    attempt = ARCHIVE / tag
    attempt.mkdir(parents=True)
    inputs = attempt / "inputs"
    inputs.mkdir()
    key, pin, extra = select()
    bind = c.pins(
        [
            c.check(PUB / "design.md", DESIGN),
            c.check(PUB / "eclipses.json", PIN),
            OLD,
            HERE / "browser.py",
            "research/answer_transfer/printer.py",
            "research/visual_reading/reserve.py",
            "research/visual_desk/browser.py",
            "research/visual_desk/held.py",
            "tools/ilm-link",
            "equisymbol/linked_question.py",
            *extra,
            *(
                UI / (n + ".py")
                for n in (
                    "questions",
                    "reader",
                    "styles",
                    "server",
                    "visual",
                    "workbook",
                    "unified_answers",
                )
            ),
            *(
                UI / "static" / (n + "." + ext)
                for n in ("composer", "lens")
                for ext in ("html", "js", "css")
            ),
        ]
    )
    before = information(pid)
    assert before["memory.max"] <= 10 << 30
    rows, opaque = {}, {}
    with sync_playwright() as pw:
        b = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for view in ("desktop", "phone"):
                probe = Probe(b, False, view == "phone")
                try:
                    probe.tab.set_default_timeout(18000)
                    rows[view] = exercise(
                        probe,
                        attempt / view,
                        inputs if view == "desktop" else None,
                        view,
                    )
                    opaque[view] = safety(probe, attempt / view)
                finally:
                    probe.close()
        finally:
            b.close()
    assert opaque["desktop"] == opaque["phone"]
    assert len(rows["desktop"]) == len(rows["phone"]) == 8
    for name, x in rows["desktop"].items():
        for when, z in x.items():
            compare(z or {}, rows["phone"][name][when] or {})
    scores = grade(rows["desktop"])
    c.verify(bind)
    saved = dict(
        reader=key,
        pin=pin,
        bindings=bind,
        rows=rows,
        drawings=opaque,
        scores=scores,
        files={
            str(f.relative_to(attempt)): c.sha(f)
            for f in sorted(attempt.rglob("*"))
            if f.is_file()
        },
        before=before,
        after=information(pid),
        resources=c.cost(tick),
        verified=True,
        elapsed=perf_counter() - tick[0],
    )
    assert saved["elapsed"] < 1800
    print(scores, flush=True)
    print(c.save(attempt / "result.json", saved), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
