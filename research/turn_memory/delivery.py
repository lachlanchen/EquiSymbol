"""Read three published notes through five actual input paths."""

from collections import Counter
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import re
import string
import subprocess
import sys
from PIL import Image
from playwright.sync_api import sync_playwright
from radial.ilm.tokens import vocabulary, lexicon
from radial.stream_folio import Folio
from equisymbol.visual_dialogue import print_run
from equisymbol.visible_reply import Carrier
from research.visual_reading.reserve import Print, encode
from . import study as t
from .study import c

PLAN = "428d60ced73c7843c54bc791f34dec07e8e6acadf4f0849cbafad22ed7c0c9ce"
STAGE = "delivery"
VIEWS = ["type", "ids", "stream", "print", "both"]
FILES = (
    t.R / "delivery.py",
    "equisymbol/follow_page.py",
    "equisymbol/turn_reader.py",
    "equisymbol/turn_attention.py",
    "equisymbol/window_system.py",
    "equisymbol/visible_reply.py",
    "equisymbol/visual_dialogue/print_run.py",
    "equisymbol/document_eye/notice.py",
    "equisymbol/document_eye/placed.py",
    "equisymbol/document_eye/runtime.py",
    "research/answer_transfer/printer.py",
    "research/visual_reading/reserve.py",
    "radial/ilm/tokens.py",
    "radial/stream_folio.py",
)


def readings():
    recipe = c.check(t.A / "application.md", PLAN)
    raw = recipe.read_text()
    keys = [
        line.strip().strip("|").split("|")
        for line in raw.splitlines()
        if line.startswith("| ")
    ]
    assert len(keys) == 16
    refs = re.findall(
        r"^\d\. \[(\w+)\]\(\.\./([\w-]+)/README\.md\), (?:SHA-256 )?`([0-9a-f]{64})",
        raw,
        re.M,
    )
    assert len(refs) == 3
    for i, (label, doc, pin) in enumerate(refs):
        file = c.check(c.BASE / doc / "README.md", pin)
        first = file.read_text().strip().split("\n\n")[1]
        page = re.sub(r"\[(.+?)\]\([^)]+\)", r"\1", first.replace("**", ""))
        page = " ".join(page.split())
        turns = keys[1 + i * 5 : 1 + i * 5 + 5]
        assert turns[0][0].strip() == label and len(turns) == 5
        yield dict(
            label=label,
            file=file,
            passage=page,
            questions=[row[1].strip() for row in turns],
            keys=[row[2].strip() for row in turns],
        )


def make(printer, text):
    joint = lexicon()
    paper = Folio.typed(text, joint.alphabet.spelling.tiles).strip_labels()
    packet = Carrier.make(joint, paper)
    ids = vocabulary().encode(text)
    assert not packet.unidentified and tuple(ids) == packet.addresses
    assert text == "".join(packet.characters) == vocabulary().decode(ids)
    return [text, ids, packet.payload, encode(printer.print(text)[0], "clean")]


def fold(text):
    return " ".join((text or "").split()).casefold().strip(string.punctuation).strip()


def channel(root, name, tag):
    payload = (root / (name + ".eqg")).read_bytes()
    pic = (root / (name + ".png")).read_bytes()
    assert (tag["packet"], tag["png"]) == (c.digest(payload), c.digest(pic))
    wire = Carrier.receive(lexicon(), payload)
    assert wire.corrections == 0
    with Image.open(BytesIO(pic)) as im:
        assert print_run.recover(im, tag["boxes"]) == wire.ink
    assert len(wire.ink) == tag["marks"] and tag["unidentified"] == len(
        wire.unidentified
    )
    assert tag["text"] == (None if wire.unidentified else "".join(wire.characters))
    if tag["text"] is None:
        assert tag["addresses"] is None
    else:
        assert vocabulary().decode(tag["addresses"]) == tag["text"]
    return wire.ink


def audit(root, case, view, mode):
    doc = json.loads((root / "read.json").read_bytes())
    assert doc["format"] == "EquiSymbol/Questions/1"
    assert (root.stat().st_mode & 0o077) == 0
    original = channel(root, "page", doc["page"])
    calls = []
    length = 0
    assert len(doc["turns"]) == 5
    for n, (row, question, correct) in enumerate(
        zip(doc["turns"], case["questions"], case["keys"], strict=True), 1
    ):
        assert row["reader"] == doc["weights"] and n == row["number"] == row["turn"]
        assert row["page"] == doc["page"]["packet"] and row["page_marks"] == len(
            original
        )
        place = root / f"{n:03d}"
        q = channel(place, "question", row["question"])
        reading = channel(place, "answer", row["answer"])
        marks = channel(place, "source", row["source"])
        assert row["previous"] == (n > 1 and len(q) + length < 256)
        assert row["location_history"] == (n > 1 and mode == "motion")
        length = len(q)
        support = row.get("support")
        if row["network"] == "cited":
            focus = channel(place, "support", support["stream"])
            lo, hi = support["start"], support["stop"]
            assert focus.cells == original.cells[lo:hi] and len(focus) <= 256
            assert doc["page"]["boxes"][lo:hi] == support["boxes"]
            assert c.sha(place / "page-support.png") == support["preview"]
        else:
            assert support is None
        box = row["evidence"]
        if box:
            assert row["action"] == "quote"
            assert original.cells[box["start"] : box["stop"]] == marks.cells
            assert box["boxes"] == doc["page"]["boxes"][box["start"] : box["stop"]]
            assert c.sha(place / "context.png") == box["preview"]
        else:
            assert marks == reading and row["action"] in ("learned", "declined")
        if view != "both":
            assert question == row["question"]["text"]
        actual = row["answer"]["text"]
        assert 0 <= row["probability"] <= 1
        calls.append(
            dict(
                number=n,
                support=support["stream"]["packet"] if support else None,
                action=row["action"],
                wording=actual,
                correct=bool(fold(correct) and fold(correct) == fold(actual)),
                previous=row["previous"],
                shift=row["location_history"],
                question_correct=question == row["question"]["text"],
                question=row["question"]["packet"],
                origin=row["source"]["packet"],
                output=row["answer"]["packet"],
                place=None if box is None else [box["start"], box["stop"]],
            )
        )
    return dict(
        calls=calls,
        source=doc["page"]["packet"],
        page_exact=case["passage"] == doc["page"]["text"],
    )


def verify_application(root, network, mode, case, app, expected):
    folder = root / "command"
    note = root / "note.txt"
    command = [
        sys.executable,
        "-m",
        "equisymbol.follow_page",
        "--network",
        network,
        "--page",
        str(note),
        "--out",
        str(folder),
    ]
    for q in case["questions"]:
        command.extend(("--ask", q))
    # Do not add a line feed to the visual input.
    note.write_text(case["passage"])
    start = perf_counter()
    result = subprocess.run(command, capture_output=True, text=True, timeout=220)
    wall = perf_counter() - start
    assert result.returncode == 0, result.stderr[-800:]
    lines = [json.loads(k) for k in result.stdout.splitlines()]
    found = audit(folder, case, "type", mode)
    assert found == expected
    report = json.loads((folder / "read.json").read_bytes())
    assert lines == [app.compact(a) for a in report["turns"]]
    shots = {}
    issues = []
    with sync_playwright() as pw:
        engine = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            for key, size in (("desktop", (1366, 930)), ("mobile", (386, 842))):
                tab = engine.new_page(viewport=dict(width=size[0], height=size[1]))
                tab.on("pageerror", lambda exc: issues.append(str(exc)))
                tab.on(
                    "request",
                    lambda r: None
                    if r.url.startswith("file:///")
                    else issues.append("nonlocal"),
                )
                tab.goto((folder / "index.html").resolve().as_uri())
                tab.evaluate("() => document.fonts.ready")
                assert tab.locator("section").count() == 5
                assert tab.locator("article").count() == 5
                assert tab.evaluate(
                    "() => [...document.images].every(i=>i.complete && i.naturalWidth>0)"
                )
                assert tab.evaluate(
                    "() => document.documentElement.scrollWidth<=window.innerWidth+1"
                )
                for target in tab.locator("details.locate").all():
                    target.locator("summary").click()
                    assert target.evaluate("""e=>{
                      let frame=e.querySelector('svg').getBoundingClientRect(), page=e.querySelector('img');
                      let p=page.getBoundingClientRect(), view=e.querySelector('svg').viewBox.baseVal;
                      const same=(a,b)=>Math.abs(a-b)<1;
                      return p.width>0&&p.height>0&&same(frame.x,p.x)&&same(frame.y,p.y)
                        &&same(frame.width,p.width)&&same(frame.height,p.height)
                        &&view.width===page.naturalWidth&&view.height===page.naturalHeight
                        &&e.querySelectorAll("rect").length>0&&[...e.querySelectorAll("rect")].every(r=>{
                          let b=r.getBoundingClientRect();return b.width>0&&b.height>0&&b.left>=p.left-1&&b.top>=p.top-1&&b.right<=p.right+1&&b.bottom<=p.bottom+1
                        })
                    }""")
                    target.locator("input.zoom").check()
                    assert target.evaluate("""e=>{
                      let frame=e.querySelector('svg').getBoundingClientRect(), page=e.querySelector('img');
                      let p=page.getBoundingClientRect(), view=e.querySelector('svg').viewBox.baseVal;
                      const same=(a,b)=>Math.abs(a-b)<1;
                      return p.width>0&&p.height>0&&same(frame.x,p.x)&&same(frame.y,p.y)
                        &&same(frame.width,p.width)&&same(frame.height,p.height)
                        &&view.width===page.naturalWidth&&view.height===page.naturalHeight
                        &&e.querySelectorAll("rect").length>0&&[...e.querySelectorAll("rect")].every(r=>{
                          let b=r.getBoundingClientRect();return b.width>0&&b.height>0&&b.left>=p.left-1&&b.top>=p.top-1&&b.right<=p.right+1&&b.bottom<=p.bottom+1
                        })
                    }""")
                    assert target.evaluate(
                        "e=>{let i=e.querySelector('img');return i.naturalWidth===i.offsetWidth&&document.documentElement.scrollWidth<=window.innerWidth+1}"
                    )
                    target.locator("input.zoom").uncheck()
                    target.locator("summary").click()
                tab.evaluate("window.scrollTo(0,0)")
                for i, q in enumerate(case["questions"]):
                    assert tab.locator("section").nth(i).locator("h2").inner_text() == q
                links = tab.locator("a").evaluate_all(
                    "all=>all.map(i=>i.getAttribute('href'))"
                )
                assert all(
                    (folder / p).is_file() and folder.resolve() in (folder / p).resolve().parents
                    for p in links
                )
                shots[key] = tab.screenshot(full_page=True, animations="disabled")
                tab.close()
        finally:
            engine.close()
    assert not issues, issues
    return dict(
        cold_s=wall,
        lines=len(lines),
        markup=c.sha(folder / "index.html"),
        views={k: c.digest(v) for k, v in shots.items()},
    ), shots


def main(network, pin):
    import torch
    from equisymbol import follow_page as app

    if network == "english":
        project = t
    elif network == "cited":
        from research.marked_evidence import study as project
    else:
        assert network == "bilingual"
        from research.shared_turns import study as project
    cases = list(readings())
    start, b = project.begin(
        STAGE,
        *FILES,
        *[x["file"] for x in cases],
        t.A / "application.md",
        project.path("release"),
        *(
            ["equisymbol/shared_turns.py"]
            if network == "bilingual"
            else (
                ["equisymbol/marked_support.py", project.A / "application.md"]
                if network == "cited"
                else []
            )
        ),
    )
    assert int(c.cost(start)["memory.max"]) <= 9 << 30
    release = project.read("release", pin)
    assert release["verified"] and release["reader"] == app.RELEASES[network]
    torch.set_num_threads(1)
    printer = Print("en")
    clock = perf_counter()
    model = app.load(network)
    load_s = perf_counter() - clock
    observations = []
    keys = {}
    times = {}
    with TemporaryDirectory(dir=project.W) as tmp:
        root = Path(tmp)
        for case_id, case in enumerate(cases):
            data = [make(printer, v) for v in [case["passage"], *case["questions"]]]
            for view, p, q in zip(VIEWS, (0, 1, 2, 3, 3), (0, 1, 2, 0, 3), strict=True):
                folder = root / f"{case_id}-{view}"
                stamp = perf_counter()
                app.run(
                    model, network, data[0][p], [v[q] for v in data[1:]], out=folder
                )
                times[case["label"] + "/" + view] = perf_counter() - stamp
                result = audit(folder, case, view, model.mode)
                if view == "type":
                    keys[case_id] = result
                if view in VIEWS[:3]:
                    assert result == keys[case_id]
                observations.append(dict(note=case["label"], view=view, **result))
        fresh, shots = verify_application(
            root, network, model.mode, cases[0], app, keys[0]
        )
        specimens = root / "0-type"
        # All files here derive from the first public paragraph and typed questions.
        files = {
            p.relative_to(specimens).as_posix(): p.read_bytes()
            for p in specimens.rglob("*")
            if p.is_file()
        }
        files.update({k + ".png": v for k, v in shots.items()})
        folder = project.A / "example"
        hashes = {}
        for path, data in files.items():
            destination = folder / path
            if not destination.is_file():
                c.install(destination, lambda stream: stream.write(data))
            assert c.sha(destination) == c.digest(data)
            hashes[path] = c.digest(data)
    scores = {}
    for view in VIEWS:
        complete = [
            z for row in observations if row["view"] == view for z in row["calls"]
        ]
        assert len(complete) == 15
        scores[view] = dict(
            n=len(complete),
            matches=sum(r["correct"] for r in complete),
            printed_questions=sum(x["question_correct"] for x in complete),
            actions=dict(Counter(r["action"] for r in complete)),
        )
    project.finish(
        STAGE,
        start,
        b,
        release=pin,
        network=network,
        reader=release["reader"],
        files={"probes.gz": c.rows(project.W / "probes.gz", observations)},
        fresh=fresh,
        load_s=load_s,
        results=scores,
        example=hashes,
        through_file_s=times,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
