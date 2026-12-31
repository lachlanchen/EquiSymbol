"""Pass two answers into a new page without reading either answer as text."""

import json
import socket
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
from equisymbol.compose import compose
from .browser import ROOT, TARGET, EXAMPLE, FILES, Probe, sha, information, pictured
from .held import start, source
from .reading_file import capture, inspect, save, PARTS
from .publish import verify_files, release, PAGES

QUESTION = (
    "How many more totals did the adapted reader get right than the five-field reader?"
)
PHRASES = (
    "The adapted reader got ",
    " totals right. The five-field reader got ",
    " totals right.",
)
TARGETS = ("147", "51", "109", "66")
INPUT = EXAMPLE / "read.json"
SOURCES = (
    *FILES,
    *PARTS,
    Path(__file__),
    Path("equisymbol/compose.py"),
    Path("research/visual_desk/publish.py"),
    Path("research/visual_desk/held.py"),
    TARGET / "calculation.md",
    INPUT,
)


def new_page(a, b):
    sheet = compose(PHRASES[0], a, PHRASES[1], b, PHRASES[2])
    assert sheet.part(1).eqg == a and sheet.part(3).eqg == b
    return sheet


def grade(reply, operands, expected, edges=None):
    number = reply["strips"]["answer"]["text"]
    locations = reply["locations"]
    numerical = number == expected
    correct = (
        reply["action"] == "difference"
        and len(locations) == 2
        and all(str(x["operand"]) in operands for x in locations)
    )
    if correct:
        correct = sorted(str(x["operand"]) for x in locations) == sorted(operands)
    if correct and edges is not None:
        correct = sorted((x["start"], x["stop"]) for x in locations) == [
            edges[1:3],
            edges[3:5],
        ]
    return dict(
        number=number,
        operation=reply["action"],
        operands=locations,
        numerical=numerical,
        calculated=bool(numerical and correct),
    )


def run(browser, folder, desk, pin):
    p = ROOT / desk / "result.json"
    assert sha(p) == pin
    initial = json.loads(p.read_bytes())
    assert initial["mode"] == "alone"
    verify_files(p.parent, initial["saved"], exact=True)
    check = next(r for r in initial["items"] if r["name"] == "two-pictures")
    note = json.loads(INPUT.read_bytes())
    questions = [pictured(x["question"]["text"]) for x in note["turns"][:4]]
    page = pictured(note["page"]["text"])
    assert (p.parent / "paper.png").read_bytes() == page
    assert (p.parent / "askbox.png").read_bytes() == questions[0]
    (folder / "page.png").write_bytes(page)

    v = Probe(browser, False)
    packets = []
    impressions = []
    published = {}
    try:
        for i, image in enumerate(questions):
            tag = "ask" + str(i)
            if i != 3:
                start(v, "printed", page)
            else:
                v.type("askbox", "")
            source(v, "askbox", image)
            (folder / (tag + ".png")).write_bytes(image)
            reply, stats = v.send(tag, folder)
            assert reply["input"] == reply["question_input"] == "image"
            assert bool(reply["used_previous"]) == (i == 3)
            pack = v.down("EQG")
            assert sha(pack) == stats["answer"] == sha(folder / tag / "answer.eqg")
            packets.append(pack)
            impressions.append(
                dict(
                    **stats,
                    reported=reply["strips"]["answer"]["text"],
                    question_png=sha(image),
                )
            )
            if i == 0:
                for key in ("page", "question", "answer", "answer_png"):
                    assert stats[key] == check[key]
                published["camera"] = capture(v, reply, folder / "camera")

        _, old = inspect(browser, folder / "camera", published["camera"], False)
        start(v, "printed", old["page.eqg"])
        source(v, "askbox", old["question.eqg"])
        _, fresh = v.send("again", folder)
        assert fresh["page"] == check["page"] and fresh["question"] == check["question"]
        restart = dict(**fresh, answer_same=check["answer"] == fresh["answer"])

        altered = new_page(packets[0], packets[3])
        real = new_page(packets[2], packets[3])
        page_inputs = [
            ("joined", real, ("109", "66"), "43"),
            ("direct", None, ("109", "66"), "43"),
            ("changed", altered, ("147", "66"), "81"),
        ]
        calculations = {}
        for name, sheet, expected, target in page_inputs:
            field = sheet.page.eqg if sheet is not None else page
            start(v, "math", field)
            source(v, "askbox", QUESTION)
            rec, stats = v.send(name, folder)
            edges = sheet.boundaries if sheet is not None else None
            if edges:
                assert stats["page"] == sha(field) == sha(folder / name / "page.eqg")
            results = grade(rec, expected, target, edges)
            calculations[name] = dict(**stats, edges=edges, result=results)
            if name == "joined":
                published["calculation"] = capture(v, rec, folder / "calculation")
                v.snap(folder / "calculation.png")
        clip = next(r for r in initial["items"] if r["name"] == "opaque")
        raw = (p.parent / "opaque" / "page.eqg").read_bytes()
        assert clip["page"] == sha(raw)
        pos = initial["unnamed"]["offset"]
        narrow = compose(raw).page.select(pos, pos + 2)
        assert sha(narrow.eqg) == initial["unnamed"]["selected"]
        combined = compose("A ", narrow, " form")
        assert combined.page.ids is combined.page.text is None
        assert combined.part(1).eqg == narrow.eqg
        start(v, "cited", combined.page.eqg)
        source(v, "askbox", "What is shown?")
        data, opaque = v.send("opaque", folder)
        assert (
            data["strips"]["page"]["unidentified"]
            and not data["strips"]["page"]["text"]
        )
        assert sha(combined.page.eqg) == opaque["page"]
    finally:
        v.close()
    return dict(
        catalog=pin,
        readings=impressions,
        reopened=restart,
        calculations=calculations,
        opaque=opaque,
        captures=published,
        images=sha(page),
        printed_exact=[
            a["reported"] == g for a, g in zip(impressions, TARGETS, strict=True)
        ],
    )


def offline(browser, folder, pin):
    with socket.socket() as test:
        assert test.connect_ex(("127.0.0.1", 8269)) != 0
    assert sha(folder / "result.json") == pin
    d = json.loads((folder / "result.json").read_bytes())
    assert d["bindings"] == {str(p): sha(p) for p in SOURCES}
    verify_files(folder, d["private"], exact=True)
    public = {}
    cases = {}
    for name in ("camera", "calculation"):
        content = []
        for phone in (False, True):
            inside, _ = inspect(browser, folder / name, d["captures"][name], phone)
            content.append(inside)
        assert content[0]["files"] == content[1]["files"]
        cases[name] = content
        doc = (folder / name / "reading.html").read_bytes()
        assert not any(
            x in doc for x in (b"/home/", b"file://", b"/.local/", b"127.0.0.1")
        )
        public[PAGES / (name + ".html")] = doc
    base = TARGET / "camera"
    data = {
        base / "page.png": (folder / "page.png").read_bytes(),
        base / "joined.png": (folder / "calculation.png").read_bytes(),
    }
    for i, r in enumerate(d["readings"]):
        tag = "ask" + str(i)
        assert sha(folder / (tag + ".png")) == r["question_png"]
        data[base / tag / "question.png"] = (folder / (tag + ".png")).read_bytes()
        for name in ("answer.eqg", "answer.png"):
            blob = (folder / tag / name).read_bytes()
            assert sha(blob) == r["answer_png" if name.endswith(".png") else "answer"]
            data[base / tag / name] = blob
    answers = [data[base / ("ask" + str(i)) / "answer.eqg"] for i in (2, 3)]
    sheet = new_page(*answers)
    assert sheet.page.eqg == (folder / "joined/page.eqg").read_bytes()
    for key in ("page.eqg", "answer.eqg", "answer.png", "page.png"):
        data[base / "joined" / key] = (folder / "joined" / key).read_bytes()
    assert (
        sha(data[base / "joined/answer.eqg"]) == d["calculations"]["joined"]["answer"]
    )
    direct = d["calculations"]["direct"]
    for suffix, key in (("png", "answer_png"), ("eqg", "answer")):
        replay = folder / "direct" / ("answer." + suffix)
        assert sha(replay) == direct[key]
        data[base / "direct" / replay.name] = replay.read_bytes()
    public.update(data)
    result = dict(
        verified=True,
        source=pin,
        bindings=d["bindings"],
        desk=d["catalog"],
        question=QUESTION,
        text_between_runs=PHRASES,
        shots=d["readings"],
        matches=d["printed_exact"],
        reentry=d["reopened"],
        joined=d["calculations"]["joined"],
        original=d["calculations"]["direct"],
        alternate=dict(
            input_replacement=[1, 4],
            desired="81",
            number_matches=d["calculations"]["changed"]["result"]["numerical"],
            calculated=d["calculations"]["changed"]["result"]["calculated"],
        ),
        anonymous=d["opaque"]["page"],
        checks=cases,
        files={str(p): sha(b) for p, b in public.items()},
    )
    public[TARGET / "camera.json"] = (
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    ).encode()
    release(public)
    print(
        "printed",
        result["matches"],
        "joined",
        result["joined"]["result"]["number"],
        "camera",
        sha(TARGET / "camera.json"),
    )


def main(stage, arg, tag, *extra):
    assert __debug__ and tag.isalnum()
    root = ROOT / tag
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            if stage == "live":
                desk, pin = extra
                assert desk.isalnum()
                root.mkdir(mode=0o700)
                start_info = information(arg)
                evidence = run(browser, root, desk, pin)
                evidence.update(
                    bindings={str(p): sha(p) for p in SOURCES},
                    initial=start_info,
                    terminal=information(arg),
                    private={
                        str(p.relative_to(root)): sha(p)
                        for p in root.rglob("*")
                        if p.is_file()
                    },
                )
                print("receipt", save(root / "result.json", evidence))
            elif stage == "offline":
                assert not extra
                offline(browser, root, arg)
            else:
                raise ValueError(stage)
        finally:
            browser.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
