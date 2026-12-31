"""Replay first test outcomes in a local browser without supplying review labels.

Keep the test material on this workstation. The CPU browser and CUDA study can
differ. Compare the exact chosen answer with both page and study, and retain
every discrepancy in the local report.
"""

from pathlib import Path
from zipfile import ZipFile
from time import perf_counter
import json
import sys

from playwright.sync_api import sync_playwright
from research.review_reading import study as s, grade, inference
from equisymbol.day import workbook_models as modes
from .browser import Probe, ROOT, URL, information, sha, unpack
from .held import start, source


def examples():
    entry = modes.EXTRA["reviews"]
    check = s.read("check", entry["verification"])
    result = s.read("result", check["result"])
    assert check["verified"] and result["decision"]["release"]
    binding = json.loads(s.c.check(s.WORK / "release.json", entry["pin"]).read_bytes())
    name = result["decision"]["choice"]
    mode = grade.bucket(name)[1]
    assert binding["reader"]["mode"] == mode and binding["auth"] == check["result"]
    assert binding["check"] == entry["verification"]
    closed = s.read("seal", result["seal"])
    src = s.read("sources", closed["source"])
    a = s.read("review-answers", closed["review"])
    assert a["threshold"] == binding["reader"]["threshold"]
    slot = grade.ORDER.index(("print", name))
    seen = set()
    with ZipFile(s.file(src, s.PICS)) as archive:
        for reply, vote in zip(
            (
                r
                for r in s.entries(a, "review-answers.jsonl.gz")
                if r["view"] == "print"
            ),
            s.entries(result, grade.LEDGER),
            strict=True,
        ):
            assert vote["i"] == reply["i"] and vote["id"] == reply["id"]
            if not vote["primary"] or reply["failure"] is not None:
                continue
            item = inference.observed(reply, mode)
            positive, negative, points, exact = vote["scores"][slot][:4]
            assert positive + negative == 1
            key = "-".join(
                [
                    "yes" if positive else "no",
                    "empty" if item["reject"] else "quoted",
                    "exact" if exact else "partial" if points else "wrong",
                ]
            )
            if key in seen:
                continue
            seen.add(key)
            page, question = (s.blob(archive, reply[k]) for k in ["page", "question"])
            assert page and question
            yield key, reply["i"], item, page, question


def answer(probe, folder, item):
    with probe.tab.expect_response(lambda r: r.url == URL + "/answer") as event:
        probe.click("submit")
    last = json.loads(probe.body(event.value).splitlines()[-1])
    assert "result" in last
    record = last["result"]
    probe.box("result").wait_for()
    probe.box("overlay").wait_for()
    probe.check()
    assert (
        record["reader"] == "reviews"
        and record["native"]
        and not record["used_previous"]
    )
    blobs, ink = unpack(record)
    issued = record["action"] == "quote"
    assert issued == (record["gate"]["score"] > record["gate"]["threshold"])
    assert probe.box("usepage").is_visible() == ("answer" in ink) == issued
    if issued:
        (loc,) = record["locations"]
        assert loc["kind"] == "quote"
        i, j = loc["start"], loc["stop"]
        assert 0 <= i < j <= len(ink["page"])
        assert ink.get("original", ink["answer"]).cells == ink["page"].cells[i:j]
        assert ink["answer"].cells == ink.get("view", ink["page"]).cells[i:j]
        assert (
            probe.box("ink img").evaluate("e=>e.src.split(',')[1]")
            == record["blobs"][record["strips"]["answer"]["png"]]
        )
        visible = record["strips"]["answer"]["packet"] == item["answer_eqg"]
        selected = (
            record["strips"].get("original", record["strips"]["answer"])["packet"]
            == item["source_eqg"]
        )
        matched = (
            not item["reject"]
            and visible
            and selected
            and i == item["start"]
            and j == item["end"]
        )
    else:
        assert record["action"] == "declined" and not record["locations"]
        assert probe.box("ink").is_hidden() and not probe.box("ink img").count()
        assert not probe.box('export option[value="answer"]').count()
        matched = item["reject"]
    k = "answer" if issued else "page"
    assert probe.box("export").input_value() == k
    for label, ext, slot in [("EQG", "eqg", "packet"), ("PNG", "png", "png")]:
        b = probe.down(label)
        assert b == blobs[record["strips"][k][slot]]
        (folder / ("choice." + ext)).write_bytes(b)
    (folder / "reply.json").write_text(json.dumps(record, ensure_ascii=False) + "\n")
    return dict(
        action=record["action"],
        matched=matched,
        exported=k,
        eqg=record["strips"][k]["packet"],
        packets=len(ink),
    )


def main(pid, tag):
    assert __debug__ and tag.isalnum()
    root = ROOT / tag
    root.mkdir(mode=0o700, exist_ok=False)
    initial = information(pid)
    samples = list(examples())
    assert samples and {v[2]["reject"] for v in samples} == {True, False}
    outputs = []
    with sync_playwright() as pw:
        b = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for phone in (False, True):
                probe = Probe(b, False, phone)
                try:
                    for key, i, item, page, ask in samples:
                        folder = root / ("phone" if phone else "desktop") / key
                        folder.mkdir(parents=True)
                        start(probe, "reviews", page)
                        source(probe, "askbox", ask)
                        t = perf_counter()
                        details = answer(probe, folder, item)
                        output = dict(
                            phone=phone,
                            i=i,
                            case=key,
                            page=sha(page),
                            query=sha(ask),
                            seconds=perf_counter() - t,
                            **details,
                        )
                        probe.snap(folder / "view.png")
                        outputs.append(output)
                finally:
                    probe.close()
        finally:
            b.close()
    n = len(samples)
    for a, b in zip(outputs[:n], outputs[n:], strict=True):
        assert (a["eqg"], a["i"], a["action"]) == (b["eqg"], b["i"], b["action"])
    src = [
        Path(__file__),
        Path("research/visual_desk/browser.py"),
        Path("research/visual_desk/held.py"),
        Path("equisymbol/day/workbook_models.py"),
        Path("equisymbol/day/review_quotes.py"),
    ]
    doc = dict(
        initial=initial,
        terminal=information(pid),
        verified=True,
        release=modes.EXTRA["reviews"],
        inputs={str(p): sha(p) for p in src},
        rows=outputs,
        matched=sum(x["matched"] for x in outputs),
        calls=len(outputs),
        packets=sum(x["packets"] for x in outputs),
    )
    (root / "result.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(doc["matched"], doc["calls"], sha(root / "result.json"))


if __name__ == "__main__":
    main(*sys.argv[1:])
