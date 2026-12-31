"""Validate the trained native readers in the actual local application, with no label passed to it."""

from __future__ import annotations

from base64 import b64decode
from pathlib import Path
from zipfile import ZipFile
import json
import sys
from time import perf_counter
from playwright.sync_api import sync_playwright

from .browser import Probe, ROOT, URL, information, sha
from equisymbol.day import workbook_models as models
from research.reading_together import study as rt
from research.shared_turns.emit import cases
from research.paragraph_arithmetic import study as dw


def students():
    read, grade, verify = models.MIX_RECEIPTS
    arm = models.TRANSFER["arm"]
    doc = rt.read("result", grade)
    check = rt.read("check", verify)
    assert (doc["decision"]["application"] or "full") == arm
    assert check["result"] == grade and check["verified"]
    assert models.EXTRA["mixed"]["research"] == (doc["decision"]["application"] is None)
    path = "read-" + arm
    frame = rt.read(path, read)
    assert frame["weights"] == models.TRANSFER
    for section in ("clean", "coqa"):
        measured = {}
        for entry in rt.rows(frame, path + "/" + section + ".gz"):
            if section == "clean" and entry["turn"] != 0:
                continue
            measured[entry["i"], entry["turn"]] = entry
        chosen = set()
        for i, _, scope, _, picture, questions in cases(frame["roster"], section):
            task = scope if section == "clean" else section
            if task in chosen:
                continue
            chosen.add(task)
            steps = []
            for turn, q in enumerate(questions[: 2 if section == "coqa" else 1]):
                data = measured[i, turn]
                assert data["query"] == rt.c.digest(q) and data["media"] == (
                    None if picture is None else sha(picture)
                )
                steps.append((q, data))
            yield task, picture, steps
            if len(chosen) == (2 if section == "clean" else 1):
                break
        assert chosen == ({"en", "zh"} if section == "clean" else {"coqa"})


def numbers():
    grade, verify = models.NUMERICAL_RECEIPTS
    arm = models.NUMERICAL
    doc = dw.read("result", grade)
    check = dw.read("verification", verify)
    assert doc["decision"]["selected"] == arm
    assert check["result"] == grade and check["verified"]
    assert models.EXTRA["math"]["research"] == (not doc["decision"]["calculator"])
    closed = dw.read("freeze", doc["freeze"])
    panel = dw.read("panel", closed["panel"])
    read = dw.read("read-" + arm, closed["outputs"][arm])
    assert read["weights"] == models.EXTRA["math"]["pin"]
    recorded = {}
    for src in ("typed", "photos"):
        for row in dw.rows(read, "read-" + arm + "/" + src + ".gz"):
            if src == "typed" or row["view"] == "pictured":
                recorded[row["i"], src] = row
    original = dict(enumerate(dw.rows(panel, "dev/inputs.gz")))
    with ZipFile(dw.file(panel, "dev/media.zip")) as images:
        for name, item in doc["examples"].items():
            if not item:
                continue
            i = item["i"]
            assert bool(item["em"]) == name.endswith("hit")
            view = "typed" if name.startswith("absent") else "photos"
            row = recorded[i, view]
            assert (
                dw.c.digest(row["id"]) == item["id_sha"]
                and row["id"] == original[i]["id"]
            )
            if view == "typed":
                p, q = original[i]["passage"], original[i]["question"]
            else:
                p, q = (
                    None if row[k] is None else images.read(row[k])
                    for k in ("page", "question")
                )
                if p is not None:
                    assert sha(p) == row["page"]
                if q is not None:
                    assert sha(q) == row["question"]
            yield name, p, q, row, item


def source(probe, which, value):
    if isinstance(value, str):
        probe.type(which, value)
    else:
        ext = "eqg" if value.startswith(b"eqglyph") else "png"
        probe.attach(which, value, ext)


def start(probe, arm, page):
    probe.click("clear")
    probe.box("model").select_option(arm)
    source(probe, "paper", page)


def denied(probe):
    with probe.tab.expect_response(lambda x: x.url == URL + "/answer") as event:
        probe.click("submit")
    out = json.loads(probe.body(event.value).splitlines()[-1])
    assert "error" in out
    probe.box("warning").wait_for()
    assert probe.box("result").is_hidden() and probe.box("antecedent").is_hidden()
    return out["error"]


def check_reading(probe, folder):
    entries = []
    for domain, paper, steps in students():
        if paper is not None:
            start(probe, "mixed", paper)
        for j, (q, x) in enumerate(steps):
            label = domain + str(j)
            if paper is None:
                assert x["failure"]
                entries.append(dict(example=label, status=x["failure"]))
                continue
            source(probe, "askbox", q)
            if x["failure"]:
                entries.append(dict(example=label, status=denied(probe)))
                continue
            res, bits = probe.send(label, folder)
            assert res["used_previous"] == x["history"]
            assert res["release"] == models.TRANSFER["state"]
            metadata = res["strips"]
            same = metadata["answer"]["packet"] == x["display"]
            same_source = (
                metadata.get("original", metadata["answer"])["packet"] == x["original"]
            )
            expected = (
                "declined"
                if x["reject"]
                else "learned"
                if x["kind"] == "bank"
                else "quote"
            )
            locations = [(a["start"], a["stop"]) for a in res["locations"]]
            same_location = locations == (
                [] if x["kind"] == "bank" else [(x["start"], x["stop"])]
            )
            assert probe.down("EQG") == b64decode(res["blobs"][bits["answer"]])
            probe.snap(folder / (label + ".png"))
            entries.append(
                dict(
                    example=label,
                    **bits,
                    packet_matches=same,
                    raw_matches=same_source,
                    action_matches=res["action"] == expected,
                    location_matches=same_location,
                    hash_page=x["media"],
                    hash_question=x["query"],
                    gpu=x["display"],
                )
            )
    return entries


def check_math(probe, folder):
    entries = []
    for label, p, q, row, item in numbers():
        detail = dict(
            example=label, outcome=item["em"], index=item["i"], key=item["id_sha"]
        )
        if p is None or q is None:
            assert row.get("error") and not item["em"]
            entries.append(dict(**detail, status=row["error"]))
            continue
        start(probe, "math", p)
        source(probe, "askbox", q)
        if row.get("error"):
            entries.append(dict(**detail, status=denied(probe)))
            continue
        res, bits = probe.send(label, folder)
        gold = row["answers"]["ordinary"]
        assert (
            item["packet"] == gold["output"]["packet"]
            and item["png"] == gold["output"]["png"]
        )
        assert res["release"] == models.EXTRA["math"]["pin"]
        a = [(r["start"], r["stop"]) for r in res["locations"]]
        b = [(r["start"], r["stop"]) for r in gold["operands"]]
        assert probe.down("EQG") == b64decode(res["blobs"][bits["answer"]])
        # The experiment archived a lossless PNG with rulers. The browser
        # exposes that file and a separate unframed display of the same ink.
        framed = res["strips"]["answer"]["framed"]
        for title, key in (("PNG", bits["answer_png"]), ("Framed PNG", framed)):
            blob = probe.down(title)
            assert sha(blob) == key and blob == b64decode(res["blobs"][key])
        probe.snap(folder / (label + ".png"))
        entries.append(
            dict(
                **detail,
                **bits,
                gpu=item["packet"],
                packet_matches=bits["answer"] == item["packet"],
                answer_framed=framed,
                png_matches=framed == item["png"],
                action_matches=item["status"] == res["action"],
                location_matches=a == b,
                hash_page=dw.c.digest(p),
                hash_question=dw.c.digest(q),
            )
        )
    return entries


def main(pid, tag):
    assert __debug__ and tag.isalnum()
    began = perf_counter()
    folder = ROOT / tag
    folder.mkdir(mode=0o700, exist_ok=False)
    base = information(pid)
    srcs = [
        Path(__file__),
        Path("research/visual_desk/browser.py"),
        Path("equisymbol/day/workbook_models.py"),
        Path("equisymbol/day/workbook.py"),
        Path("evidence/stream-v1/visual-desk/protocol.md"),
    ]
    rows = []
    with sync_playwright() as pw:
        b = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for phone in (False, True):
                v = Probe(b, False, phone)
                dest = folder / ("phone" if phone else "desktop")
                dest.mkdir()
                runs = check_reading(v, dest) + check_math(v, dest)
                for x in runs:
                    assert all(x[k] for k in x if k.endswith("_matches")), x["example"]
                    rows.append(dict(phone=phone, **x))
                v.close()
        finally:
            b.close()
    outcomes = dict(
        rows=rows,
        calls=len(rows),
        seconds=perf_counter() - began,
        initial=base,
        packets=sum(x.get("packets", 0) for x in rows),
        terminal=information(pid),
        inputs={str(f): sha(f) for f in srcs},
        mixed=models.MIX_RECEIPTS,
        math=models.NUMERICAL_RECEIPTS,
    )
    (folder / "result.json").write_text(json.dumps(outcomes, indent=2) + "\n")
    print(len(rows), outcomes["packets"], sha(folder / "result.json"))


if __name__ == "__main__":
    main(*sys.argv[1:])
