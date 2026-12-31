"""Private page round trips for the local character reader. Only aggregate results leave the workstation."""

from __future__ import annotations

from base64 import b64decode
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import sys
from PIL import Image
import numpy as np
from playwright.sync_api import sync_playwright

from equisymbol.day import drawings
from equisymbol.document_eye import history
from research.visual_desk.browser import Probe, ROOT, URL, information, sha, unpack
from research.glyph_fixation import study as s
from research.glyph_fixation.study import c, h
from research.book_history import emit as earlier
from radial.ilm.tokens import lexicon, vocabulary
from equisymbol.visible_reply import Carrier

PUBLIC = Path("evidence/stream-v1/visual-desk")


def original(arm, report):
    if arm == "single":
        bound = h.read("emit", s.PRIOR["emit"])
        path = h.W / earlier.IMAGES
        assert sha(path) == bound["files"][earlier.IMAGES]
        records = list(c.consume(h.W / earlier.LEDGER, bound["files"][earlier.LEDGER]))
        return [x["responses"][arm] for x in records], path
    frozen = s.read("freeze", report["freeze"])
    out = s.read("emit", frozen["emit"])
    assert sha(s.MEDIA) == out["streams"]
    indexed = [q for q in c.consume(s.ROWS, out["records"]) if q["name"] == arm]
    assert all(x["i"] == j for j, x in enumerate(indexed))
    return indexed, s.MEDIA


def ordered():
    dec = drawings.DECISION
    final = s.read("verification", dec["check"])
    data = s.read("result", final["result"])
    assert final["verified"] and final["decision"] == data["decision"]
    arm = final["decision"]["selected"]
    assert arm == dec["arm"]
    labels = list(c.consume(s.GRADES, data["answers"]))
    review = h.read("review", s.PRIOR["review"])
    tasks = list(c.consume(h.W / "test.gz", review["files"]["test.gz"]))
    calls, path = original(arm, data)
    assert len(calls) == len(labels) == len(tasks) == 960
    cases = {}
    matched = set()

    def add(i, scope, channel):
        cases[i, scope, channel] = (tasks[i], calls[i], labels[i]["values"][arm][scope])

    for i, (task, label) in enumerate(zip(tasks, labels, strict=True)):
        assert i == label["i"] and task["print"] == label["face"]
        if label["kind"] != "direct":
            continue
        phase = (label["edition"], label["language"])
        if label["language"] in ("en", "zh"):
            if phase not in matched:
                for scope in ("both_all", "own_all"):
                    add(i, scope, "source")
                matched.add(phase)
            flags = label["values"][arm]["both_all"]
            k = ("hit", label["language"])
            if flags["complete"] and k not in matched:
                add(i, "both_all", "source")
                matched.add(k)
            if not flags["issued"] and "decline" not in matched:
                add(i, "both_all", "source")
                matched.add("decline")
        if task["print"] == "standard" and label["edition"] not in matched:
            for channel in ("text", "ids", "picture", "eqg"):
                add(i, "both_all", channel)
            matched.add(label["edition"])
    assert all((k, language) in matched for k in h.BOOKS for language in ("en", "zh"))
    return cases, path


def send(d, task, scope, channel):
    d.click("clear")
    d.box("model").select_option("history")
    d.box("volume").select_option(task["edition"] if scope == "own_all" else "")
    raw = (
        earlier.value(task)
        if channel == "source"
        else dict(earlier.channels(task["text"]))[channel]
    )
    if isinstance(raw, str):
        d.type("askbox", raw)
    elif isinstance(raw, list):
        assert raw == list(vocabulary().encode(task["text"]))
        d.type("askbox", raw, True)
    else:
        d.attach("askbox", raw, "eqg" if channel == "eqg" else "png")
    then = perf_counter()
    with d.tab.expect_response(lambda x: x.url == URL + "/answer") as msg:
        d.click("submit")
    body = d.body(msg.value)
    lines = list(map(json.loads, body.splitlines()))
    return lines[-1], perf_counter() - then


def verify(d, call, expected, zip_, folder):
    data = call["result"]
    d.box("result").wait_for()
    d.box("address").filter(has_text="Mark").wait_for()
    d.check()
    assert (
        d.box("ticket").evaluate("e=>e.src.split(',')[1]")
        == data["blobs"][data["book"]["prompt"]]
    )
    assert (
        d.box("ink img").evaluate("e=>e.src.split(',')[1]")
        == data["blobs"][data["strips"]["answer"]["png"]]
    )
    blobs, ink = unpack(data)
    book = data["book"]
    assert (
        data["reader"] == "history" and data["release"] == drawings.DECISION["weights"]
    )
    pick = expected["answer"]
    assert book["number"] == pick["page"] and book["edition"] == pick["edition"]
    packet = zip_.read(expected["packet"] + "/history.eqg")
    visible = zip_.read(expected["packet"] + "/history.png")
    assert d.down("EQG") == packet == blobs[data["strips"]["answer"]["packet"]]
    assert d.down("PNG") == visible == blobs[data["strips"]["answer"]["png"]]
    assert ink["page"] == ink["answer"]
    cells = ink["answer"].cells
    # Reopen the original page, then rotate its crops with an independent array operation.
    assert len(cells) == len(book["raw_boxes"])
    plane = np.asarray(
        Image.open(BytesIO(blobs[data["strips"]["page"]["png"]])).convert("RGBA")
    )
    raw = np.rot90(plane, -book["turns"])
    for i, ((x, y, a, b), glyph) in enumerate(
        zip(book["raw_boxes"], cells, strict=True)
    ):
        assert np.rot90(raw[y:b, x:a], book["turns"]).tobytes() == glyph.rgba
        single = zip_.read(expected["packet"] + f"/drawing-{i}.png")
        assert Image.open(BytesIO(single)).convert("RGBA").tobytes() == glyph.rgba
    (folder / "response.json").write_text(json.dumps(data, ensure_ascii=False))
    return dict(
        drawings=len(cells),
        answer=sha(packet),
        strip=sha(visible),
        source=book["image"],
        pdf=book["pdf"],
        number=book["number"],
        turns=book["turns"],
        warm_s=data["warm_s"],
        restore_s=data["restore_s"],
        unidentified=data["strips"]["answer"]["unidentified"],
    )


def follow(d, call):
    origin = call["result"]
    d.box("plane").select_option("answer")
    d.box("pageimg").evaluate("e=>e.decode()")
    d.click("begin")
    d.click("makeclip")
    d.box("clipok").wait_for()
    with d.tab.expect_download() as evt:
        d.click("downclip")
    clip = evt.value.path().read_bytes()
    narrow = Carrier.receive(lexicon(), clip)
    wide = Carrier.receive(
        lexicon(), b64decode(origin["blobs"][origin["strips"]["answer"]["packet"]])
    )
    assert (
        len(narrow.unidentified) == len(narrow.ink) == 1
        and narrow.ink.cells[0] == wide.ink.cells[0]
    )
    d.click("clipp")
    assert d.box("model").input_value() == "cited"
    d.type("askbox", "What is shown?")
    record, stats = d.send("reopened")
    assert stats["page"] == sha(clip)
    assert record["strips"]["page"]["unidentified"] == 1
    return dict(
        original=origin["strips"]["answer"]["packet"],
        selected=sha(clip),
        from_ink=stats["page"],
        answer=stats["answer"],
    )


def run(pid, folder):
    folder.mkdir(parents=True, exist_ok=False, mode=0o700)
    started = perf_counter()
    binding = information(pid)
    cases, path = ordered()
    saved = []
    reuse = None
    screens = {}
    with sync_playwright() as pw, ZipFile(path) as store:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            d = Probe(browser, False)
            mobile = False
            for index, ((i, scope, channel), (task, expect, grade)) in enumerate(
                cases.items()
            ):
                if not mobile and index >= len(cases) // 2:
                    d.close()
                    mobile = True
                    d = Probe(browser, False, True)
                target = folder / f"sample-{index}"
                target.mkdir()
                chosen = expect["selections"][scope]
                call, elapsed = send(d, task, scope, channel)
                entry = dict(
                    index=i,
                    scope=scope,
                    channel=channel,
                    phone=mobile,
                    seconds=elapsed,
                    status=chosen["status"],
                    complete=grade["complete"],
                    language=task["language"],
                    edition=task["edition"],
                )
                if not chosen["answer"]:
                    assert not grade["issued"] and chosen["status"] == call["error"]
                    d.box("warning").wait_for()
                    assert d.box("result").is_hidden()
                else:
                    info = verify(d, call, chosen, store, target)
                    response = call["result"]
                    question_image = Image.open(
                        BytesIO(
                            b64decode(response["blobs"][response["book"]["prompt"]])
                        )
                    )
                    assert response["book"]["focus"] == expect["question"]["nominated"]
                    assert (
                        history.ink.visual_hash(question_image)
                        == expect["question"]["rgb"]
                    )
                    entry.update(info)
                    key = "phone" if mobile else "desktop"
                    if key not in screens:
                        dest = folder / (key + ".png")
                        d.snap(dest)
                        screens[key] = sha(dest)
                saved.append(entry)
                print(index, scope, channel, chosen["status"], flush=True)
            assert len(screens) == 2
            if reuse is None:
                row = next(v for v in saved if v.get("unidentified", 0) > 0)
                key = row["index"], row["scope"], row["channel"]
                task, expect, _ = cases[key]
                call, _ = send(d, task, key[1], key[2])
                assert call["result"]["strips"]["answer"]["packet"] == row["answer"]
                d.box("address").filter(has_text="Mark").wait_for()
                reuse = follow(d, call)
            d.close()
        finally:
            browser.close()
    final = dict(
        arm=drawings.DECISION["arm"],
        release=drawings.DECISION,
        files={
            str(p): sha(p)
            for p in [
                Path(__file__),
                Path("equisymbol/day/drawings.py"),
                PUBLIC / "books.md",
                Path("research/visual_desk/browser.py"),
            ]
        },
        n=len(saved),
        answered=sum("answer" in x for x in saved),
        ink=sum(x.get("drawings", 0) for x in saved),
        complete=sum(x["complete"] for x in saved),
        reuse=reuse,
        items=saved,
        desktop_phone=screens,
        initial=binding,
        terminal=information(pid),
        seconds=perf_counter() - started,
    )
    (folder / "result.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2) + "\n"
    )
    print(len(saved), final["answered"], final["ink"], sha(folder / "result.json"))


if __name__ == "__main__":
    assert __debug__ and sys.argv[2].isalnum()
    run(sys.argv[1], ROOT / sys.argv[2])
