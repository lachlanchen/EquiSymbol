"""Check browser downloads against the independent binary writer and previous run."""

import json
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
from radial.stream_folio import Glyph, Folio
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.paired_stream import PairedStrip, parts
from research.visual_desk.browser import Probe, information
from research.visual_desk.reading_file import capture, inspect
from research.visual_desk.held import denied
from research.visual_desk.nhc import checked, sha, dump
from . import base as b
from .example import setup, EX


def stage(probe, p, q):
    probe.click("clear")
    probe.box("model").select_option("printed")
    for k, data in zip(("paper", "askbox"), (p, q), strict=True):
        probe.attach(k, data, "eqr" if data.startswith(b"eqread") else "png")


def download(probe, k):
    probe.box("export").select_option(k)
    raw = probe.down("Both views · EQR")
    assert PairedStrip.loads(raw).eqr == raw
    return raw


def altered(raw):
    source = PairedStrip.loads(raw)
    cells = list(source.original.cells)
    first = cells[0]
    # One unlabelled mark in the raw question only.
    cells[0] = Glyph(
        first.width, first.height, bytes((147, 91, 53, 255)) + first.rgba[4:]
    )
    a = PairedStrip(Folio(tuple(cells)), source.reading).eqr
    assert parts(a)[0] != parts(raw)[0] and parts(a)[1] == parts(raw)[1]
    assert 0 in dict(Carrier.receive(lexicon(), parts(a)[0]).unidentified)
    return a


def check(browser, case, phone, folder):
    p = Probe(browser, False, phone)
    _, page, questions = setup()
    page_packet, q0, q1 = [
        checked(EX / f["file"], f["sha"]) for f in case["inputs"][:3]
    ]
    saved = None
    records = []
    try:
        for i, (q, pair) in enumerate(zip(questions[:2], (q0, q1), strict=True)):
            expected = case["trials"][i]
            stage(p, page, q)
            r, origin = p.send("picture" + str(i))
            assert b.canonical(b.state(r)) == expected["state"]
            file = download(p, "page")
            assert file == page_packet
            question = download(p, "question")
            assert question == pair
            if i == 0:
                saved = file
            assert saved == file
            stage(p, saved, question)
            obj, x = p.send("reopened" + str(i))
            assert b.canonical(b.state(obj)) == expected["paired"] == expected["state"]
            assert x["channel"] == ["paired", "paired"]
            assert "Check both views" in p.box("finding").inner_text()
            assert p.down("EQG") == checked(
                b.PUBLIC / "camera" / ("ask" + str(i)) / "answer.eqg",
                expected["answer"],
            )
            assert sha(p.down("PNG")) == expected["image"]
            assert download(p, "page") == saved
            assert p.down("EQG") == parts(saved)[0]
            assert download(p, "question") == question
            assert p.down("EQG") == parts(question)[1]
            if i == 0:
                replay = capture(p, obj, folder / "offline")
                p.box("export").select_option("page")
                p.box("links").get_by_text("Both views · EQR", exact=True).wait_for()
                p.snap(folder / "reopened.png")
            p.check()
            records.append(
                dict(
                    picture=origin,
                    paired=x,
                    page=sha(file),
                    question=sha(question),
                    state=expected["state"],
                )
            )
        # A later question on the same page can reuse the paired file in
        # memory. Keep the prior question for the published fourth turn.
        stage(p, page, questions[2])
        r, _ = p.send("third")
        assert b.canonical(b.state(r)) == case["trials"][2]["state"]
        p.box("keeppage").filter(has_text="Keep both views").click()
        p.box("paper").locator(".attachment").filter(
            has_text="Same page · EQR"
        ).wait_for()
        assert p.box("antecedent").is_visible() and p.box("follow").is_checked()
        p.attach("askbox", questions[3], "png")
        held, chain = p.send("fourth")
        assert b.canonical(b.state(held)) == case["trials"][3]["paired"]
        assert held["used_previous"] and chain["channel"] == ["paired", "image"]
        assert p.box("keeppage").is_hidden() and download(p, "page") == saved
        p.snap(folder / "follow.png")
        new = altered(q0)
        stage(p, saved, new)
        obj, extra = p.send("unlabelled")
        assert download(p, "capture") == new
        assert b.canonical(b.choice(obj)) == case["trials"][0]["decision"]
        # Retain every raw page crop. Replace only the proposed shapes by
        # those same crops. This is a new valid observation with the old raw control.
        field = PairedStrip.loads(saved)
        other = PairedStrip(field.original, field.original).eqr
        assert parts(other)[0] == parts(saved)[0] and parts(other)[1] != parts(saved)[1]
        stage(p, other, q0)
        _, change = p.send("without proposal")
        assert change["answer"] == case["raw"]["answer"]
        # Corruption is distinct from deliberately supplying different evidence.
        damaged = saved[:-1] + bytes([saved[-1] ^ 1])
        stage(p, damaged, q0)
        rejected = denied(p)
        p.check()
    finally:
        p.close()
    book, _ = inspect(browser, folder / "offline", replay, phone)
    return dict(
        comparisons=records,
        followup=chain,
        followup_screen=sha(folder / "follow.png"),
        unnamed=extra,
        modified=change,
        rejected=rejected,
        offline=book,
        screen=sha(folder / "reopened.png"),
    )


def main(pid, pin, attempt):
    assert __debug__ and attempt.isalnum()
    before = information(pid)
    assert before["memory.max"] <= 10 << 30
    case = json.loads(checked(b.OUT / "example.json", pin))
    assert case["passed"]
    dst = b.WORK / attempt
    dst.mkdir(mode=0o700)
    outcomes = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for width in ("desktop", "phone"):
                folder = dst / width
                folder.mkdir()
                outcomes[width] = check(browser, case, width == "phone", folder)
                print(width, outcomes[width]["screen"], flush=True)
        finally:
            browser.close()
    files = [
        Path(__file__),
        Path(b.WRAPPER),
        Path(b.PARENT),
        Path(b.NEW),
        Path("research/visual_desk/browser.py"),
        Path("research/visual_desk/held.py"),
        Path("research/visual_desk/reading_file.py"),
    ]
    record = dict(
        example=pin,
        passed=True,
        programs={b.local(f): sha(f) for f in files},
        initial=before,
        terminal=information(pid),
        bytes=b.size(),
        observed=outcomes,
    )
    print("browser", dump(dst / "browser.json", record))


if __name__ == "__main__":
    main(*sys.argv[1:])
