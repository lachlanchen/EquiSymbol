"""Replay first outcomes of each action from independent original requests."""

from __future__ import annotations

from pathlib import Path
import json
import sys
from time import perf_counter
from playwright.sync_api import sync_playwright

from equisymbol.day import workbook_models as models
from research.answer_address import study, inspect_cases, seal
from .browser import Probe, ROOT, URL, sha, unpack, information
from .held import source, start, denied


def specimens():
    release = models.EXTRA["unified"]
    check = study.read("verification", release["verification"])
    score = study.read("result", check["result"])
    assert check["verified"] and score["decision"]["optional"]
    d = seal.read(study.read("freeze", score["freeze"])["read"])
    yield from inspect_cases.specimens(d, score)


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
    assert (
        record["reader"] == "unified"
        and record["release"] == models.EXTRA["unified"]["pin"]
    )
    assert (
        record["gate"]["threshold"] == expected["gate"]["cutoff"]
        or record["gate"]["language"] != expected["gate"]["script"]
    )
    blobs, ink = unpack(record)
    yes = record["action"] != "declined"
    assert ("answer" in ink) == yes and record["native"]
    assert probe.box("usepage").is_visible() == yes
    if yes:
        assert (
            probe.box("ink img").evaluate("e=>e.src.split(',')[1]")
            == record["blobs"][record["strips"]["answer"]["png"]]
        )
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
    visible = {k: v for k, v in record.items() if k != "blobs"}
    (folder / "trace.json").write_text(json.dumps(visible, ensure_ascii=False) + "\n")
    gpu = expected["response"]
    expected_packet = gpu["output"]["packet"] if gpu is not None else None
    locations = [(z["start"], z["stop"]) for z in record["locations"]]
    wanted = [
        (z["start"], z["stop"]) for z in (gpu["operands"] if gpu is not None else [])
    ]
    action = gpu["operation"] if gpu is not None else "declined"
    packet = record["strips"].get("answer", {}).get("packet")
    return dict(
        action=record["action"],
        packets=len(ink),
        marks=sum(len(x) for x in ink.values()),
        exported=k,
        reply=packet,
        expected=expected_packet,
        action_matches=record["action"] == action,
        packet_matches=packet == expected_packet,
        locations_match=locations == wanted,
        warm_s=record["warm_s"],
    )


def run(probe, root, samples):
    outputs = []
    for name, i, expected, p, q in samples:
        if p is None or q is None:
            assert expected is None
            outputs.append(dict(example=name, error="typeface"))
            continue
        folder = root / name
        folder.mkdir()
        start(probe, "unified", p)
        source(probe, "askbox", q)
        begin = perf_counter()
        details = (
            capture(probe, folder, expected)
            if expected is not None
            else dict(error=denied(probe))
        )
        elapsed = perf_counter() - begin
        probe.snap(folder / "view.png")
        outputs.append(
            dict(example=name, phone=probe.phone, i=i, seconds=elapsed, **details)
        )
    return outputs


def main(pid, tag):
    assert __debug__ and tag.isalnum()
    root = ROOT / tag
    root.mkdir(mode=0o700, exist_ok=False)
    initial = information(pid)
    samples = list(specimens())
    assert {"drop", "en", "zh"} == set(x[0].split("-")[0] for x in samples)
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
        release=models.EXTRA["unified"],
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
