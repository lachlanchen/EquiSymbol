"""Independent file and interface checks on the real bundled commands."""

from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import subprocess
import sys
import json
from radial.stream_selection_base import lexicon
from radial.stream_folio import Folio
from radial.stream_edges import Edges
from radial.stream_ink_sheet import unpack
from radial.stream_exchange import loads
from research.check_stream_open_desk import HOME, PUBLIC, EXAMPLES, digest
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write, read

HERE = "research/check_stream_glyph_command.py"
SHEET = PUBLIC.parent.parent / "visible-law/sheets/ink-only.html"
RIVER = "长江发源于青藏高原，流入东海。"
SOLAR = "A solar eclipse occurs when the Moon passes between the Earth and the Sun."


def call(folder, joint, tag, args):
    dest = folder / tag
    t = perf_counter()
    c = subprocess.run(
        [sys.executable, "-m", "radial.read_glyphs", *args, "--output", dest],
        stdout=subprocess.PIPE,
        text=True,
    )
    c.check_returncode()
    elapsed = perf_counter() - t
    status = json.loads(c.stdout)
    r = read(dest / "reading.json")
    only = "--pictures-only" in args
    assert status["cells"] == r["answer"]["cells"] and status["stop"] == r["answer"]["stop"]
    assert r["pictures_only"] == only
    assert r["files"] == {p.name: sha(p) for p in dest.iterdir() if p.name != "reading.json"}
    if only:
        assert not list(dest.glob("*.eqg")) and "projection" not in r["source"]
        assert "text" not in r["answer"] and "feedback" not in r["answer"] and "text" not in status
    shapes = {}
    for file in sorted(dest.glob("*.html")):
        physical = unpack(file.read_bytes()).strip_labels()
        shapes[file.stem] = physical
        if not only:
            back = joint.read(loads(file.with_suffix(".eqg").read_bytes(), joint)).cells.strip_labels()
            assert physical == back, tag
    actual = Folio.join([f.read_bytes() for f in sorted(dest.glob("answer-*.png"))]).strip_labels()
    assert len(actual) == status["cells"] and actual == shapes["answer"]
    if r["task"] == "quote":
        edge = (dest / "answer.edge").read_bytes()
        span, errors = Edges.receive(edge)
        assert errors == (0, 0) and span.pack() == edge
        assert actual == shapes["source-visible"].take(r["answer"]["visible_positions"])
    elif r["task"] == "read":
        assert actual == shapes["source-visible"]
    else:
        marks = r["answer"]["marks"]
        raw = shapes["actions"]
        pos = 0
        for item in marks:
            n = item["size"]
            fragment = raw.take(range(pos, pos + n))
            assert len(fragment) == n
            pos += n
        assert pos == len(raw)
    info = dict(
        tag=tag,
        task=r["task"],
        stop=status["stop"],
        cells=len(actual),
        only_pixels=only,
        answer=actual.fingerprint,
        files=r["files"],
        milliseconds=elapsed * 1000,
        clock=r["seconds"],
    )
    if "model" in r["answer"]:
        info["model"] = r["answer"]["model"]
    print(
        tag,
        r["task"],
        status["stop"],
        len(actual),
        round(elapsed, 3),
        str(status.get("text", ""))[:80],
        flush=True,
    )
    return info, r, shapes


def main(browser):
    start = perf_counter()
    cg = cpu()
    if not __debug__ or sha(PUBLIC / "browser.json") != browser:
        raise ValueError("Verify desktop first")
    final = PUBLIC / "commands.json"
    old = read(PUBLIC / "browser.json")
    cli = Path("radial/read_glyphs.py")
    # The web run predates the CLI fix, and did not call the CLI. Reconstruct
    # that file exactly and check every shared interface binding separately.
    predecessor = cli.read_bytes().replace(
        b"evidence=likelihood, requires_answer_in_passage=True",
        b'evidence=likelihood, stop="edge", requires_answer_in_passage=True',
    )
    assert digest(predecessor) == old["bindings"].pop(str(cli))
    if final.exists() or not all(sha(p) == digest_ for p, digest_ in old["bindings"].items()):
        raise ValueError("Inputs changed")
    picture = HOME / "page.png"
    assert sha(SHEET) == old["raw"]["file"] and sha(picture) == old["page"]["input"]
    _, joint = lexicon()
    root = HOME.parent / "commands"
    results = []
    if root.exists():
        raise FileExistsError(root)
    with TemporaryDirectory(dir=root.parent) as tmp:
        f = Path(tmp)

        def attempt(name, *args):
            row, record, pages = call(f, joint, name, list(args))
            results.append(row)
            return record, pages

        for mode, marks in (("solar", SOLAR), ("river", RIVER)):
            command = next(
                x for x in read(EXAMPLES / "commands.json")["examples"] if x["request"] == mode
            )
            assert marks == command["source"]
            by_name = {z["reader"]: z for z in old["requests"] if z["task"] == mode}
            for who in ("glyphs", "complete"):
                tag = mode + "-" + who
                if who == "glyphs":
                    args = [
                        "--frames",
                        EXAMPLES / (mode + "-source-000.png"),
                        "--question-frames",
                        EXAMPLES / (mode + "-question-000.png"),
                        "--pictures-only",
                    ]
                else:
                    args = ["--text", marks, "--question", command["question"]]
                t, g = attempt(tag, "--model", who, *args)
                target = by_name[who]
                assert t["answer"]["visible_positions"] == target["indices"]
                assert g["answer"].fingerprint == target["answer"]
                # The address refers to the original ink, never to a retyped answer.
                assert t["files"]["answer.edge"] == target["edge"]
            task = "answer-en" if mode == "solar" else "answer-zh"
            attempt(task, "--text", marks, "--question", command["question"], "--task", task)
        for kind, extra in (("initial", ()), ("illustrated", ("--illustrated",))):
            r, folio = attempt(kind, "--scan", picture, *extra)
            label = "estimates" if kind == "initial" else kind
            interpretation = r["source"]["projection"]["characters"]
            assert digest(json.dumps(interpretation, ensure_ascii=False).encode()) == old["page"][label]
            if kind == "initial":
                assert folio["source-visible"].fingerprint == old["page"]["layout"]
        r, g = attempt("reopen", "--stream", f / "initial/answer.eqg", "--pictures-only")
        assert g["answer"].fingerprint == old["page"]["layout"]
        _, g = attempt("ink", "--stream", SHEET, "--pictures-only")
        assert g["answer"] == unpack(SHEET.read_bytes()).strip_labels()
        attempt("ask", "--text", "Why does an eclipse occur?", "--task", "ask", "--limit", "64")
        attempt(
            "visual",
            "--stream",
            SHEET,
            "--question",
            "What is pictured here?",
            "--limit",
            "32",
            "--task",
            "ask",
        )
        for mode, phrase in (("en", "我们正在学习汉字。"), ("zh", "The river flows into the sea.")):
            attempt(mode, "--text", phrase, "--task", mode, "--limit", "48")
        f.rename(root)
    write(
        final,
        dict(
            browser=browser,
            program=sha(HERE),
            command=sha(cli),
            results=results,
            host=receipt(cg, start),
        ),
    )
    print("tested", len(results), sha(final))


if __name__ == "__main__":
    main(*sys.argv[1:])
