"""One-click free writing, book marks, and mixed answers without routing hints."""

from base64 import b64decode
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import torch

from equisymbol import visual_reader
from equisymbol.visual_dialogue import automatic, exchange
from research.visual_dialogue import common as c, desk, interact
from research.sight import examples
from research.scan_alphabet import browser as scan
from . import choose as d

p, s = scan.p, scan.s
BOOK = (
    ("水", ["oracle"], ["=Mandarin", "bronze"]),
    ("木", ["oracle"], ["seal", "=strokes"]),
    ("牛", ["bronze"], ["=Mandarin", "seal"]),
    ("地", ["bronze", "seal"], ["=definition"]),
)


def book_check(record, title, target):
    # Compare the entire sequence, including the exact type of each run.
    if not record.get("entry") or "answer" not in record:
        return False
    slots = record["entry"]["slots"]
    index = {row["field"]: row for row in slots}
    if record["entry"]["head"] != title or record["title"]["text"] != title:
        return False
    expected = []
    for name in target:
        field = name.lstrip("=")
        typed = name.startswith("=")
        if field not in index:
            return False
        value = index[field]["reading" if typed else "digest"]
        if not value:
            return False
        expected.append((typed, value))
    answer = record["answer"]
    if record["output_mode"] == "mixed":
        if not answer["valid"]:
            return False
        actual = [
            (False, part["mark"]) if "mark" in part else (True, part.get("text"))
            for part in record["segments"]
        ]
    else:
        if answer["stop"] != "stop":
            return False
        actual = [(False, g) for g in answer["marks"]]
    return expected == actual


def unpack(tab, key, events, op):
    if op == "ask":
        assert tab.loc("output").is_visible()
        raw = tab.fetch("saveAll")
        doc, files = interact.unpack(raw)
        sent = events[-1]["answer"]
        assert (
            sent["text"] == doc["answer"]["text"]
            and sent["stop"] == doc["answer"]["stop"]
        )
        assert b64decode(sent["joined"]) == files["answer.png"]
        assert b64decode(sent["raw"]) == files["marks.png"]
        assert tab.fetch("saveAnswer") == files["answer.eqg"]
    else:
        assert tab.loc("entryView").is_visible()
        tab.tap("entryLog summary")
        raw = tab.fetch("getEntry")
        doc, files = interact.unpack(raw)
        sent = events[-1]["consultation"]
        if op == "scan":
            assert doc["lookup"] is False
        if "answer" in doc:
            assert sent["stop"] == doc["answer"]["stop"]
            if sent["patches"]:
                assert tab.fetch("getMarks") == files["answer.eqg"]
            runs = (
                doc["runs" if op == "scan" else "segments"] if sent["mixed"] else None
            )
            marks = sent["patches"]
            if runs is not None:
                assert len(marks) == len(runs)
                assert all(
                    b64decode(blob) == files[run["file"]]
                    for run, blob in zip(runs, marks, strict=True)
                )
            else:
                assert len(marks) == len(doc["answer"]["marks"])
                for i, blob in enumerate(marks, 1):
                    name = (
                        ("quoted" if op == "scan" else "returned")
                        + "/"
                        + str(i)
                        + ".png"
                    )
                    assert b64decode(blob) == files[name]
    if "answer" in doc:
        payload = files["answer.eqg"]
        ink = s.Carrier.receive(s.lexicon(), payload).ink
        assert ink.fingerprint == doc["answer"]["visible"] and files[
            "answer.png"
        ] == exchange.preview(ink)
    return tab.store(key + ".zip", raw), doc, files


def submit(tab, key, expected):
    tab.loc("autoMode").check()
    tab.events.clear()
    start = perf_counter()
    with tab.page.expect_response(
        lambda r: r.url == tab.base + "turn"
        and r.request.post_data_json["op"] == "auto"
    ) as res:
        tab.loc("ask").click()
    tab.page.wait_for_function("()=>!document.querySelector('#ask').disabled")
    elapsed = perf_counter() - start
    events = [e for e in tab.events if not e.get("closed")]
    post = res.value.request.post_data_json
    assert post["op"] == "auto" and res.value.status == 200
    data = dict(
        key=key,
        expected=expected,
        elapsed=elapsed,
        kind=post["question"]["kind"],
        picked=False,
        packet=None,
        stop=None,
        operation=None,
        error=False,
    )
    if events[0]["event"] == "decision":
        decision = dict(events[0])
        decision.pop("event")
        assert tab.loc("choice").is_visible()
        data.update(
            picked=decision["action"] == expected,
            operation=decision["operation"],
            decision=decision,
        )
    else:
        assert events[-1]["event"] == "error"
    if events[-1]["event"] == "error":
        assert tab.loc("error").is_visible()
        data.update(error=True)
        tab.store(key + ".error.json", c.orjson.dumps(events))
        return data, {}
    tab.ready()
    assert events[-1]["event"] == "done" and events[-1]["decision"] == decision
    tab.capture(key)
    data["archive"], doc, files = unpack(tab, key, events, decision["operation"])
    if "question" in doc:
        assert doc["question"]["image"] == decision["image"]
    if "answer" in doc:
        data.update(packet=c.digest(files["answer.eqg"]), stop=doc["answer"]["stop"])
    print(key, decision["action"], data["stop"], flush=True)
    return data, doc


def picture(tab, key, kind, content):
    ext = "jpg" if kind == "jpeg" else "png"
    tab.loc(key + "File").set_input_files(
        dict(name=key + "." + ext, mimeType="image/" + kind, buffer=content)
    )
    tab.loc("picture" if key == "page" else "questionPicture").wait_for()
    tab.ready()


def notes(tab):
    examples.reproduce()
    for name in examples.NOTES:
        for version in range(2):
            for i in range(2):
                key = f"note-{name}-{version}-{i}"
                page, question, _, ref = examples.sources(name, version, i)
                tab.visit("none", "zh" if name in ("calendar", "umbrella") else "en")
                picture(tab, "page", "png", page)
                picture(tab, "question", "jpeg", question)
                data, doc = submit(tab, key, "write")
                correct = False
                if doc and data["operation"] == "ask":
                    assert doc["page"]["image"] == interact.image(page)
                    correct = doc["answer"]["valid"] and doc["answer"]["text"] == ref
                yield dict(**data, section="notes", exact=correct)


def entries(tab):
    probes = list(d.triplets("transfer"))
    for title, quote, mix in BOOK:
        rows = [r for r in probes if r["family"] == c.digest(title)]
        assert len(rows) == 3
        for r, target in zip(rows, (None, quote, mix), strict=True):
            key = "entry-" + title + "-" + r["action"]
            tab.visit("none", "zh")
            tab.loc("question").fill(r["text"])
            data, doc = submit(tab, key, r["action"])
            if target is None:
                yield dict(**data, section="explanations")
            else:
                ok = data["picked"] and book_check(doc, title, target)
                yield dict(**data, section="entries", exact=ok)


def papers(tab, seal):
    source = c.read(scan.d.OUT, d.PLATES)["cases"]
    audit = c.read(scan.d.E / "freeze.json", seal)
    c.verify(audit["bindings"])
    claim = c.read(p.output("horizontal"), audit["audit"]["horizontal"]["release"])
    requests = list(
        c.consume(p.folder("horizontal") / p.RECORDS, claim["files"][p.RECORDS])
    )
    assert [r["source"] for r in requests] == [r["png"] for r in source]
    tiles = p.palette()
    for i in scan.EXAMPLES:
        page = scan.d.plates.available(source[i]).read_bytes()
        assert c.digest(page) == source[i]["png"]
        bank = p.questions(tiles, i, "horizontal")
        for j in (2 + i % 2, 6 + i % 2):
            packet = s.Carrier.make(s.lexicon(), bank[j][1])
            scan.upload(tab, page, packet.payload)
            row, doc = submit(tab, f"plate-{i}-{j}", "compose" if j >= 6 else "quote")
            ref = requests[i]["outputs"][j]
            match = False
            if doc and row["operation"] == "scan":
                assert doc["input_rgb"] == interact.image(page)
                match = (
                    ref is not None
                    and row["packet"] == ref["packet"]
                    and row["stop"] == ref["record"]["stop"]
                )
            yield dict(**row, section="plates", matched=match)


def run(protocol, edition, pin, fit, seal, previous):
    started = c.start()
    keys = {
        **c.pins(
            [
                d.R / "browser.py",
                "research/scan_alphabet/browser.py",
                c.R / "interact.py",
                c.R / "desk.py",
                c.M / "automatic.py",
                "research/sight/examples.py",
            ]
        ),
        str(d.E / "desk.md"): protocol,
        str(d.E / "result.json"): pin,
        str(d.E / "fit.json"): fit,
        str(visual_reader.RECEIPT): edition,
        str(scan.d.E / "freeze.json"): seal,
        str(scan.d.E / "browser.json"): previous,
        str(scan.d.OUT): d.PLATES,
    }
    c.verify(keys)
    for k in (visual_reader.RECEIPT, d.E / "result.json", scan.d.E / "browser.json"):
        c.verify(c.read(k)["bindings"])
    assert c.read(d.E / "result.json")["trained"] == fit
    destination = d.W / "interactive"
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=d.W) as root:
        folder = Path(root) / "walk"
        folder.mkdir()
        with visual_reader.open_reader("0", books=True) as (model, library):
            joint = automatic.Reader.load(library)
            with desk.open_tab(model, folder, library, automatic=joint) as tab:
                rows = list(notes(tab)) + list(entries(tab)) + list(papers(tab, seal))
                assert len(rows) == 36
            peak = torch.cuda.max_memory_allocated()
            assert peak < 19 << 30
        stats = {}
        for label in ("notes", "entries", "explanations", "plates"):
            selected = [r for r in rows if r["section"] == label]
            stats[label] = dict(
                n=len(selected),
                actions=Counter(
                    r.get("decision", {}).get("action", "error") for r in selected
                ),
                **{
                    k: sum(bool(r[k]) for r in selected)
                    for k in ("exact", "picked", "matched", "error", "packet")
                    if k in selected[0]
                },
            )
        folder.rename(destination)
    c.verify(keys)
    print(
        stats,
        c.save(
            d.E / "browser.json",
            dict(
                bindings=keys, counts=stats, rows=rows, peak=peak, cost=c.cost(started)
            ),
        ),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
