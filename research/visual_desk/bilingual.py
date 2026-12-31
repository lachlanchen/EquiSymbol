"""Replay source-ordered positive and negative decisions through a real browser.

The browser gets only two image files. Compare each returned stream, selected
interval, gate score and visible download with the independent release.
"""

from __future__ import annotations

from pathlib import Path
import json
import sys
from time import perf_counter
from playwright.sync_api import sync_playwright

from equisymbol.day import workbook_models as models
from research.bilingual_desk import panel, study
from .browser import Probe, ROOT, URL, sha, unpack, information
from .held import source, start, denied


def specimens():
    release = models.BILINGUAL
    check = study.read("check", release["receipt"])
    assert check["verified"] and check["n"] == 1512
    outcome = study.read("result", check["result"])
    assert {k: outcome["scores"][k]["eligible"] for k in study.LANG} == {
        k: release[k] for k in study.LANG
    }
    frozen = study.read("freeze", outcome["freeze"])
    construct = study.read("construct", frozen["construct"])
    assert models.BILINGUAL_FAST == construct["summarize"]
    pics = study.read("panel", frozen["panel"])
    chosen = set()
    for args, record, vote in zip(
        panel.inputs(pics),
        study.rows(frozen, study.APPS),
        study.rows(outcome, study.VOTES),
        strict=True,
    ):
        r, mode, page, ask = args
        assert (
            record["id"] == vote["id"] == r["id"]
            and record["mode"] == mode == vote["mode"]
        )
        if mode != "pictured":
            continue
        # Keep answerable cases distinct from false quotations on negative cases.
        lang = vote["language"]
        case = (
            lang,
            "positive" if vote["positive"] else "negative",
            "hit" if vote["success"] else "miss",
            vote["action"],
        )
        if case in chosen:
            continue
        chosen.add(case)
        if ask is None:
            assert record["failure"] == "question_print"
            continue
        assert sha(page) == record["image"] and sha(ask) == record["ask"]
        yield "-".join(case), record, page, ask


def capture(probe, folder, expected):
    with probe.tab.expect_response(lambda r: r.url == URL + "/answer") as event:
        probe.click("submit")
    last = json.loads(probe.body(event.value).splitlines()[-1])
    assert "result" in last
    record = last["result"]
    probe.box("result").wait_for()
    probe.box("overlay").wait_for()
    probe.box("address").filter(has_text="Mark").wait_for()
    probe.check()
    assert {
        k: v
        for k, v in record.items()
        if k not in ("blobs", "seconds", "restore_s", "warm_s")
    } == expected
    blobs, ink = unpack(record)
    yes = record["action"] == "quote"
    assert ("answer" in ink) == yes and record["native"]
    assert probe.box("usepage").is_visible() == yes
    if yes:
        assert (
            probe.box("ink img").evaluate("e=>e.src.split(',')[1]")
            == record["blobs"][record["strips"]["answer"]["png"]]
        )
        assert len(record["locations"]) == 1
    else:
        assert record["action"] == "declined" and not record["locations"]
        assert probe.box("method").inner_text() == "No answer selected"
        assert probe.box("ink").is_hidden() and not probe.box("ink img").count()
        assert probe.box("copy").is_hidden() and probe.box("usequestion").is_hidden()
        assert not probe.box('export option[value="answer"]').count()
        assert not probe.box('plane option[value="answer"]').count()
    k = "answer" if yes else "page"
    assert probe.box("export").input_value() == k
    for title, slot, ext in [("EQG", "packet", ".eqg"), ("PNG", "png", ".png")]:
        download = probe.down(title)
        assert download == blobs[record["strips"][k][slot]]
        (folder / (k + ext)).write_bytes(download)
    (folder / "trace.json").write_text(json.dumps(expected, ensure_ascii=False) + "\n")
    return dict(
        action=record["action"],
        packets=len(ink),
        marks=sum(len(r) for r in ink.values()),
        exported=k,
        reply=record["strips"].get("answer", {}).get("packet"),
        warm_s=record["warm_s"],
    )


def run(probe, root, samples):
    outputs = []
    for name, r, page, ask in samples:
        folder = root / name
        folder.mkdir()
        start(probe, "bilingual", page)
        source(probe, "askbox", ask)
        t = perf_counter()
        details = (
            capture(probe, folder, r["native"])
            if r["failure"] is None
            else dict(error=denied(probe))
        )
        elapsed = perf_counter() - t
        probe.snap(folder / "view.png")
        outputs.append(
            dict(
                example=name,
                phone=probe.phone,
                i=r["i"],
                image=r["image"],
                ask=r["ask"],
                matched=True,
                seconds=elapsed,
                **details,
            )
        )
    return outputs


def main(pid, tag):
    assert __debug__ and tag.isalnum()
    root = ROOT / tag
    root.mkdir(mode=0o700, exist_ok=False)
    initial = information(pid)
    samples = list(specimens())
    assert set(x[0][:2] for x in samples) == set(study.LANG)
    outputs = []
    with sync_playwright() as pw:
        b = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for phone in (False, True):
                dest = root / ("phone" if phone else "desktop")
                dest.mkdir()
                p = Probe(b, False, phone)
                outputs.extend(run(p, dest, samples))
                p.close()
        finally:
            b.close()
    srcs = [
        Path(__file__),
        Path("research/visual_desk/browser.py"),
        Path("research/visual_desk/held.py"),
        Path("equisymbol/day/workbook_models.py"),
    ]
    doc = dict(
        initial=initial,
        terminal=information(pid),
        release=models.BILINGUAL,
        inputs={str(p): sha(p) for p in srcs},
        rows=outputs,
        calls=len(outputs),
        packets=sum(r.get("packets", 0) for r in outputs),
        verified=True,
    )
    (root / "result.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(doc["calls"], doc["packets"], sha(root / "result.json"))


if __name__ == "__main__":
    main(*sys.argv[1:])
