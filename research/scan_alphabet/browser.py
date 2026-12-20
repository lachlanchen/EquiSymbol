"""Drive the selected visual reader with native questions on four whole book scans."""

from __future__ import annotations

from base64 import b64decode
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from collections import Counter

import torch

from equisymbol import visual_reader as reader
from equisymbol.visual_dialogue import plates
from research.visual_dialogue import desk, interact
from . import capture as p

c, d, s = p.c, p.d, p.s
EXAMPLES = (0, 1, 32, 33)


def upload(tab, png, packet):
    elicited = []
    for field, name, mime, raw, ready in (
        ("pageFile", "page.png", "image/png", png, "scan"),
        ("questionFile", "query.eqg", "application/octet-stream", packet, "detach"),
    ):
        if field == "pageFile":
            tab.page.goto(tab.base + "?lang=zh")
            tab.ready()
            assert tab.loc("scan").is_hidden()
        start = perf_counter()
        tab.loc(field).set_input_files(dict(name=name, mimeType=mime, buffer=raw))
        tab.loc(ready).wait_for()
        tab.ready()
        elicited.append(perf_counter() - start)
    return elicited


def compare(page, record, files, before, question):
    assert record["lookup"] is False
    assert record["input_rgb"] == interact.image(page)
    for key, value in before["camera"].items():
        assert record[key] == value
    assert interact.image(files["scan.png"]) == record["upright"]
    if record["status"] != "ready":
        assert "answer.eqg" not in files
        return None, [], []
    assert files["question/input.eqg"] == question
    assert interact.image(files["numbered.png"]) == before["board"]
    decoded = s.Carrier.receive(s.lexicon(), files["answer.eqg"])
    assert not decoded.corrections
    plane = s.ink.photo(page)
    originals = []
    from radial.stream_routing import orient

    for i, (cell, box) in enumerate(
        zip(record["items"], record["source_boxes"], strict=True), 1
    ):
        crop = orient(plane.crop(tuple(box)), record["turns"])
        orig = s.Glyph.from_image(crop)
        assert orig.digest == cell["original"]["digest"]
        assert (
            s.ink.photo(files[f"originals/{i}.png"]).convert("RGBA").tobytes()
            == orig.rgba
        )
        originals.append(orig)
    actual = []
    if record["mixed"]:
        offset = 0
        for segment in record["runs"]:
            if segment["address"] is not None:
                index = segment["address"]
                assert (
                    originals[index - 1] == decoded.ink.cells[offset]
                    and segment["cells"] == 1
                )
                actual.append(index)
            offset += segment["cells"]
        assert offset == len(decoded.ink)
    else:
        actual = [v for v in record["answer"]["actions"] if v]
        assert tuple(originals[j - 1] for j in actual) == decoded.ink.cells
    assert actual == [i["position"] for i in record["quoted"]]
    for i, item in zip(actual, record["quoted"], strict=True):
        assert files[item["file"]] == files[f"originals/{i}.png"]
    return decoded, actual, record["source_boxes"]


def visit(tab, label, page, question, mixed, before, j):
    upload_s = upload(tab, page, question)
    tab.loc("inlineMode").set_checked(mixed)
    events, elapsed, msg = tab.click("scan")
    assert msg["mixed"] == mixed and msg["question"]["kind"] == "glyphs"
    assert b64decode(msg["question"]["value"]) == question
    data = events[-1]["consultation"]
    assert data["scan"] and data["source"] == interact.image(page)
    tab.tap("entryLog summary")
    archive = tab.fetch("getEntry")
    record, files = interact.unpack(archive)
    decoded, indices, boxes = compare(page, record, files, before, question)
    tab.store(label + ".zip", archive)
    assert len(indices) == tab.page.locator("#rows figure[tabindex]").count()
    for i, jj in enumerate(indices):
        tab.page.locator("#rows figure[tabindex]").nth(i).focus()
        assert tab.page.evaluate("()=>traced") == boxes[jj - 1]
    tab.capture(label)
    reused = False
    expected = before["outputs"][j]
    if decoded is not None:
        assert (
            before["camera"]["status"] == "ready"
            and data["stop"] == record["answer"]["stop"]
        )
        same_packet = expected["packet"] == c.digest(decoded.payload)
        same_stop = expected["record"]["stop"] == record["answer"]["stop"]
        if len(decoded.ink):
            assert tab.fetch("getMarks") == decoded.payload
            tab.tap("answerSource")
            assert tab.page.evaluate("()=>page.fingerprint") == s.ink.visual_hash(
                s.ink.snapshot(decoded.ink)
            )
            assert tab.loc("scan").is_hidden()
            reused = True
    else:
        assert expected is None
        same_stop = same_packet = None
    return dict(
        upload_s=upload_s,
        elapsed=elapsed,
        reused=reused,
        quoted=len(indices),
        active=decoded is not None,
        same_packet=same_packet,
        same_stop=same_stop,
        zip=c.digest(archive),
        mixed=mixed,
    )


def run(method, release, freeze, result):
    start = c.start()
    keys = {
        str(d.E / "desk.md"): method,
        str(c.E / "reader.json"): release,
        str(d.E / "freeze.json"): freeze,
        str(d.E / "result.json"): result,
        **c.pins([d.R / "browser.py", "equisymbol/scan_alphabet.py"]),
    }
    c.verify(keys)
    proof = c.read(reader.RECEIPT, release)
    c.verify(proof["bindings"])
    assert c.read(d.E / "result.json", result)["freeze"] == freeze
    audit = c.read(d.E / "freeze.json", freeze)
    c.verify(audit["bindings"])
    source = c.read(d.OUT)["cases"]
    claim = c.read(p.output("horizontal"), audit["audit"]["horizontal"]["release"])
    requests = list(
        c.consume(p.folder("horizontal") / p.RECORDS, claim["files"][p.RECORDS])
    )
    assert [r["source"] for r in requests] == [r["png"] for r in source]
    tiles = p.palette()
    checks = []
    destination = d.W / "interactive"
    assert not destination.exists()
    with TemporaryDirectory(dir=d.W) as tmp:
        folder = Path(tmp) / "cases"
        folder.mkdir()
        with reader.open_reader("0", books=True) as (model, lib):
            with desk.open_tab(model, folder, lib) as tab:
                for i in EXAMPLES:
                    page = d.plates.available(source[i]).read_bytes()
                    assert c.digest(page) == source[i]["png"]
                    bank = p.questions(tiles, i, "horizontal")
                    for j in (2 + i % 2, 6 + i % 2):
                        query = s.Carrier.make(s.lexicon(), bank[j][1])
                        detail = visit(
                            tab, f"{i}-{j}", page, query.payload, j >= 6, requests[i], j
                        )
                        checks.append(dict(page=i, question=j, **detail))
                        print("checked", i, j, len(checks), flush=True)
            peak = torch.cuda.max_memory_allocated()
            assert peak < 19 << 30
        c.verify(keys)
        folder.rename(destination)
    stats = Counter()
    for k in ("reused", "quoted", "active", "same_packet", "same_stop"):
        stats[k] = sum(x[k] or 0 for x in checks)
    info = dict(
        bindings=keys,
        files=tab.files,
        checks=checks,
        stats=dict(stats),
        max_allocated=peak,
        update=proof["edition"]["mixed"],
        extra_parameters=plates.camera().parameters,
        cost=c.cost(start),
    )
    print("browser", c.save(d.E / "browser.json", info), dict(stats), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
