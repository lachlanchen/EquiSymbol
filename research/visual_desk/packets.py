"""Independent desktop, CLI and in-process comparison. See visual-desk/packets.md."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from time import perf_counter
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from equisymbol.glyphs import Reader
from equisymbol.day.workbook import READERS
from .browser import ROOT, FILES, TARGET, PINS, PRACTICE, sha, anonymous
from . import bilingual, held

BIN = Path("tools/ilm-glyphs").resolve()
SRC = [
    Path(__file__),
    Path("equisymbol/glyphs.py"),
    Path("equisymbol/day/ask.py"),
    Path("research/visual_desk/bilingual.py"),
    Path("research/visual_desk/held.py"),
    TARGET / "packets.md",
]
CLOCKS = ("restore_s", "warm_s", "seconds")


def doc(f):
    return json.loads(f.read_bytes())


def tree(folder):
    return {
        str(p.relative_to(folder)): sha(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def invoke(cwd, folder, files, out, page, ok):
    args = [
        "ask",
        "--reader",
        "printed",
        "--page-file",
        page,
        "--question-file",
        "ask.png",
        "--out",
        out,
    ]
    t = perf_counter()
    proc = subprocess.run(
        [str(BIN), *args],
        cwd=cwd,
        timeout=200,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    elapsed = perf_counter() - t
    (folder / ("output-" + str(len(files)) + ".log")).write_bytes(proc.stderr)
    files.append(
        dict(
            command=args,
            seconds=elapsed,
            code=proc.returncode,
            stdout=sha(proc.stdout),
            stderr=sha(proc.stderr),
        )
    )
    assert (proc.returncode == 0) == ok
    if ok:
        msg = json.loads(proc.stdout)
        assert Path(msg["record"]).samefile(cwd / out / "record.json")
        assert Path(msg["eqg"]).samefile(cwd / out / "answer.eqg")
        assert msg["text"] == doc(cwd / out / "record.json")["strips"]["answer"]["text"]


def stable(x):
    return {k: v for k, v in x.items() if k not in (*CLOCKS, "files")}


def saved(folder):
    x = doc(folder / "record.json")
    assert tree(folder) == dict(
        x["files"], **{"record.json": sha(folder / "record.json")}
    )
    return x


def outside(wb, folder):
    calls = []
    with TemporaryDirectory(prefix="read-") as d:
        outside = Path(d)
        assert not outside.resolve().is_relative_to(Path.cwd().resolve())
        for src, f in (("paper.png", "paper.png"), ("askbox.png", "ask.png")):
            (outside / f).write_bytes((wb / src).read_bytes())
        invoke(outside, folder, calls, "reply", "paper.png", True)
        saved1 = saved(outside / "reply")
        compare = doc(wb / "two-pictures/trace.json")
        assert stable(saved1) == stable(compare)
        for k in ("page", "question", "capture", "answer"):
            for suffix in (".eqg", ".png"):
                before = wb / "two-pictures" / (k + suffix)
                after = outside / "reply" / (k + suffix)
                assert before.read_bytes() == after.read_bytes()
        receipt = tree(outside / "reply")
        invoke(outside, folder, calls, "reply", "paper.png", False)
        assert tree(outside / "reply") == receipt
        (outside / "torn.eqg").write_bytes(
            (outside / "reply/page.eqg").read_bytes()[:12]
        )
        invoke(outside, folder, calls, "refused", "torn.eqg", False)
        assert not (outside / "refused").exists() and tree(outside / "reply") == receipt
        shutil.copytree(outside / "reply", folder / "cli")
    return calls


def reread(wb, folder):
    calls = []

    def ask(reader, name, page, question, **kw):
        start = perf_counter()
        r = reader.ask(page, question, **kw)
        elapsed = perf_counter() - start
        loc = r.save(folder / name)
        assert stable(saved(loc)) == stable(r.record)
        calls.append(
            dict(
                name=name,
                arm=r.record["reader"],
                action=r.record["action"],
                seconds=elapsed,
                answer=r.record["strips"].get("answer", {}).get("packet"),
                strips={k: meta["packet"] for k, meta in r.record["strips"].items()},
                previous=r.record["used_previous"],
            )
        )
        return r

    printed = Reader("printed")
    r = ask(printed, "pictures", wb / "paper.png", wb / "askbox.png")
    assert stable(r.record) == stable(saved(folder / "cli"))
    shown = ask(printed, "as-marks", r.page, r.strips["question"])
    assert shown.page.ink == r.page.ink
    assert shown.strips["question"].ink == r.strips["question"].ink
    del printed
    gc.collect()
    first, second = (wb / k for k in ("first", "second"))
    base = Reader()
    a = ask(base, "eqg", first / "page.eqg", first / "question.eqg")
    assert stable(a.record) == stable(doc(first / "trace.json"))
    assert sha(a.page.eqg) == PRACTICE and sha(a.answer.eqg) == PINS[0]
    p, q = a.page, a.strips["question"]
    assert p.text and p.ids and q.text and q.ids
    for name, x, y in [
        ("typed", p.text, q.text),
        ("ids", p.ids, q.ids),
        ("folio", p.ink, q.ink),
    ]:
        reply = ask(base, name, x, y)
        assert (
            reply.page.eqg == p.eqg
            and reply.strips["question"].eqg == q.eqg
            and reply.answer.eqg == a.answer.eqg
        )
    b = ask(base, "next", p, second / "question.eqg", previous=q)
    assert b.record["used_previous"] and sha(b.answer.eqg) == PINS[1]
    assert b.record["locations"] == doc(second / "trace.json")["locations"]
    c = ask(base, "reuse", b.answer, "What is shown?")
    assert c.page.eqg == b.answer.eqg and c.page.ink == b.answer.ink
    mark = doc(wb / "result.json")["unnamed"]
    pos = mark["offset"]
    target = anonymous(p.ink, pos)
    d = ask(base, "unknown", target.payload, q.text)
    assert d.page.eqg == target.payload and d.page.text is d.page.ids is None
    cut = d.page.select(pos, pos + 2)
    assert cut.ink.cells == target.ink.cells[pos : pos + 2]
    assert cut.text is cut.ids is None and sha(cut.eqg) == mark["selected"]
    (folder / "clip.eqg").write_bytes(cut.eqg)
    e = ask(base, "cut", cut, q)
    assert e.page.eqg == cut.eqg and e.page.text is None
    del base
    gc.collect()
    net = Reader("mixed")
    for label, paper, steps in held.students():
        if paper is None:
            continue
        prompt, original = steps[0]
        if original["failure"]:
            continue
        replay = ask(net, "mixed-" + label, paper, prompt)
        assert (replay.answer is None) == original["reject"]
        assert sha(replay.emission.eqg) == original["display"]
        assert (
            sha(replay.strips.get("original", replay.emission).eqg)
            == original["original"]
        )
    del net
    gc.collect()
    net = Reader("bilingual")
    kinds = set()
    for label, x, paper, question in bilingual.specimens():
        if x["failure"] is not None:
            continue
        kind = (x["language"], x["native"]["action"])
        if kind in kinds:
            continue
        replay = ask(net, "bilingual-" + label, paper, question)
        assert stable(replay.record) == x["native"]
        if replay.answer is None:
            assert not list((folder / ("bilingual-" + label)).glob("answer*"))
        kinds.add(kind)
    assert {x[0] for x in kinds} == {"en", "zh"} and any(
        x["arm"] == "mixed" for x in calls
    )
    return calls


def main(wbname, authority, edition):
    assert __debug__ and edition.isalnum() and wbname.isalnum()
    wb = ROOT / wbname
    assert sha(wb / "result.json") == authority
    locked = doc(wb / "result.json")
    assert locked["mode"] == "alone" and locked["saved"] == {
        k: v for k, v in tree(wb).items() if k != "result.json"
    }
    for key, pin in locked["bindings"].items():
        assert sha(Path(key)) == pin
    folder = ROOT / edition
    folder.mkdir(mode=0o700, exist_ok=False)
    t = perf_counter()
    commands = outside(wb, folder)
    results = reread(wb, folder)
    receipt = dict(
        verified=True,
        inputs={str(p): sha(p) for p in [*FILES, *SRC]},
        seconds=perf_counter() - t,
        cli=commands,
        calls=results,
        browser=authority,
        files=tree(folder),
        readers={k: spec["pin"] for k, spec in READERS.items()},
    )
    (folder / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(len(results), [x["code"] for x in commands], sha(folder / "result.json"))


if __name__ == "__main__":
    main(*sys.argv[1:])
