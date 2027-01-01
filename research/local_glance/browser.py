"""Test the second look with received glyphs and physical cuts."""

from pathlib import Path
import json
import sys
import numpy as np
from research.visual_desk.browser import unpack
from time import perf_counter
from playwright.sync_api import sync_playwright

from research.visual_desk.browser import Probe as Base, information
from research.paragraph_png import browser as paragraphs
from research.visual_desk.held import source, start
from research.writing_hands import sheets
from research.side_desk import replay
from equisymbol.day import glance as surrounding
from . import emit, study as s
from .study import c
from collections import Counter
from itertools import islice

PATH = s.R


class Probe(Base):
    def send(self, name, retain=None):
        item = paragraphs.wire(self)
        summary, sheet = paragraphs.read(self, name, item, case=retain)
        data = item["result"]
        assert sheet
        blobs, ink = unpack(data)
        parts = data["strips"]
        if retain:
            (retain / (name + ".eqg")).write_bytes(blobs[parts["answer"]["packet"]])
        summary.update(
            page=parts["page"]["packet"],
            question=parts["question"]["packet"],
            answer=parts["answer"]["packet"],
            answer_png=parts["answer"]["png"],
            packets=len(ink),
            previous=data["used_previous"],
        )
        return data, summary


def examples(pin):
    report = s.read("check", pin)
    assert report["eligible"]
    scores = s.read("result", report["result"])
    seal = s.read("seal", scores["seal"])
    release = s.read("read", seal["read"])
    assert release["model"] == replay.styles.ANSWER
    fit = s.read("fit", release["fit"])
    assert fit["files"][s.STRENGTH] == surrounding.STRENGTH
    log = iter(s.rows(release, emit.LOG))
    count = Counter()
    for group, displaced, where, (row, face, channel, page, qs) in emit.schedule({}):
        trials = list(islice(log, 3))
        assert {v["method"] for v in trials} == set(emit.MODES)
        trial = next(v for v in trials if v["method"] == "look")
        assert (
            trial["view"],
            trial["arm"],
            trial["source"],
            trial["questions"],
            trial["id"],
            trial["displaced"],
            trial["read"],
            trial["group"],
        ) == (
            face,
            channel,
            c.digest(page),
            [c.digest(q) for q in qs],
            row["id"],
            displaced,
            where,
            group,
        )
        if displaced:
            continue
        idx = count[group, face, channel]
        count[group, face, channel] += 1

        if group in ("story", "transfer") and not idx:
            yield group, face, channel, idx, page, qs, trial
    assert next(log, None) is None


def verify(data, reference, turn):
    assert (
        data["reader"] == surrounding.KEY and data["release"] == surrounding.CERTIFICATE
    )
    assert data["offered_previous"] == (turn == 1)
    assert reference["stop"] == "complete" and reference["turn"] == turn + 1
    assert data["used_previous"] == bool(reference["previous"])
    fragments, decoded = unpack(data)
    assert decoded and fragments
    parts = data["strips"]
    for name, item in (
        ("view" if "view" in parts else "page", "page"),
        ("question", "question"),
        ("answer", "answer"),
        ("original" if "original" in parts else "answer", "original"),
    ):
        pred = parts[name]
        ref = reference[item]
        assert pred["packet"] == ref["sha"] and pred["marks"] == ref["marks"], item
        if "image" in ref:
            assert pred["png"] == ref["image"], item
    for kind, name in (("cuts", "page"), ("query_cuts", "capture")):
        if reference[kind] is None:
            assert name not in parts
        else:
            geometry = np.asarray(parts[name]["boxes"], dtype="<i4").tobytes()
            assert c.digest(geometry) == reference[kind], name
    selected = [
        (r["start"], r["stop"]) for r in data["locations"] if r["kind"] == "quote"
    ]
    if reference["word"] is None:
        assert data["action"] == "quote"
        assert selected == [(reference["start"], reference["end"])]
        a, b = selected[0]
        assert parts["page"]["boxes"][a:b] == reference["boxes"]
    else:
        assert data["action"] == "learned" and not selected
    assert np.isfinite(data["mass"]) and 0 <= data["mass"] <= 1.000001
    return dict(
        answer=parts["answer"]["packet"],
        question=parts["question"]["packet"],
        matched=True,
        turn=turn,
        action=data["action"],
        marks=parts["answer"]["marks"],
        changed=len(data["changed"]),
        strips=len(parts),
        mass_distance=abs(data["mass"] - reference["probability"]),
        warm=data["warm_s"],
        restore=data["restore_s"],
        seconds=data["seconds"],
    )


TEXT = Path("i18n/README.zh-Hans.md")
SOURCE = "2dd46d39d802c7fe705bdf8bb2a13df28657fcf8420d7bbc3a95cdcce69cbcb5"
ASK = ("模型从自己写出的字形中读出了几点？", "它把末班车的时间译成了什么语言？")


def printed():
    text = c.check(TEXT, SOURCE).read_text().splitlines()[8]
    assert text.startswith("打开本地阅读器") and text.endswith("细节。")
    return text


def controls(probe, examples):
    matches = []
    for lang, face, kind, idx, page, qs, trial in examples:
        assert not idx
        start(probe, surrounding.KEY, page)
        for j, (q, event) in enumerate(zip(qs, trial["events"], strict=True)):
            source(probe, "askbox", q)
            data, stats = probe.send("archived")
            reply = verify(data, event, j)
            matches.append(
                dict(
                    group=lang,
                    face=face,
                    questions=kind,
                    turn=j,
                    answered=True,
                    matched=reply["matched"],
                    pixels=True,
                    packets=stats["packets"],
                    seconds=stats["seconds"],
                )
            )
    return matches


def demonstration(probe, root):
    text = printed()
    results = []
    root.mkdir()
    for style in ("basic", "kai", "long"):
        out = root / style
        out.mkdir()
        page, spec = sheets.paint(text, style)
        assert not spec["missing"]
        (out / "page.png").write_bytes(page)
        start(probe, surrounding.KEY, page)
        for i, q in enumerate(ASK):
            photo, r = sheets.paint(q, "basic")
            assert not r["missing"]
            name = "first" if i == 0 else "second"
            (out / (name + ".png")).write_bytes(photo)
            source(probe, "askbox", photo)
            data, stats = probe.send(name, out)
            assert data["offered_previous"] == bool(i)
            assert (
                data["release"] == surrounding.CERTIFICATE
                and data["reader"] == surrounding.KEY
            )
            for ext, key in (("EQG", "packet"), ("PNG", "png")):
                assert c.digest(probe.down(ext)) == data["strips"]["answer"][key]
            stats.update(
                style=style,
                kind=data["action"],
                surface=data["strips"]["answer"]["text"],
            )
            results.append(stats)
            probe.snap(out / (name + "-screen.png"))
        # A reply goes back through the same model at the glyph boundary.
        probe.click("usepage")
        probe.type("askbox", "这一页写了什么？")
        check, extra = probe.send("again", out)
        assert not check["offered_previous"] and extra["page"] == stats["answer"]
        extra.update(style=style, kind="reuse")
        results.append(extra)
    return results


def main(pid, pin, tag):
    assert tag.isalnum() and __debug__
    assert pin == surrounding.CERTIFICATE
    c.check(TEXT, SOURCE)
    root = s.W / ("browser-" + tag)
    root.mkdir(mode=0o700)
    begin = perf_counter()
    inputs = c.pins(
        [
            *replay.ASSETS,
            PATH / "browser.py",
            "research/visual_desk/held.py",
            "research/paragraph_png/browser.py",
            "equisymbol/day/static/paragraphs.js",
            "equisymbol/day/static/paragraphs.css",
            "equisymbol/day/server.py",
            *[
                Path("equisymbol/day/static") / n
                for n in (
                    "lens.js",
                    "lens.css",
                    "lens.html",
                    "leaf.js",
                    "composer.js",
                    "composer.css",
                    "composer.html",
                )
            ],
            s.path("check"),
            "tools/ilm-glance",
            "equisymbol/day/glance.py",
            "equisymbol/day/paragraphs.py",
            "equisymbol/local_glance.py",
            TEXT,
        ]
    )
    initial = information(pid)
    assert initial["memory.max"] <= 10 << 30
    cases = list(examples(pin))
    assert len(cases) == 4
    archived = {}
    live = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for device in ("desktop", "phone"):
                probe = Probe(browser, False, device == "phone")
                try:
                    archived[device] = controls(probe, cases)
                    assert len(archived[device]) == 8
                finally:
                    probe.close()
                # New context for the public example. No test case is photographed.
                demo = Probe(browser, False, device == "phone")
                try:
                    live[device] = demonstration(demo, root / device)
                finally:
                    demo.close()
                print(device, len(archived[device]), len(live[device]), flush=True)
        finally:
            browser.close()
    for a, b in zip(live["desktop"], live["phone"], strict=True):
        assert all(
            a[k] == b[k]
            for k in ("answer", "answer_png", "page", "question", "previous", "style")
        )
    assert perf_counter() - begin < 6000
    c.verify(inputs)
    content = {
        str(p.relative_to(root)): c.sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
    summary = dict(
        application=pin,
        initial=initial,
        terminal=information(pid),
        bindings=inputs,
        comparison=archived,
        demonstration=live,
        verified=True,
        questions=list(ASK),
        elapsed=perf_counter() - begin,
        files=content,
    )
    (root / "result.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(c.sha(root / "result.json"), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
