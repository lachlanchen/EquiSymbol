"""Reopen the public Cited reading from a bounded-register message."""

import json
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter
from research.one_field import common as cap
from research.stream_legend import read, sha, write
from .measure import ROOT, WORK, OUT, bind

FINAL = ROOT / "application.json"
DEMO = ROOT / "example"
INPUT = ROOT.parent / "marked-evidence"
SCRIPT = Path("tools/ilm-ink").resolve()
TEST = WORK / "application"


def convert(a, b):
    args = [str(SCRIPT), str(a.resolve()), "--out", str(b.resolve())]
    t = perf_counter()
    data = subprocess.check_output(args, cwd=TEST, timeout=120)
    rec = json.loads(data)
    assert rec["file_sha256"] == sha(b) and rec["bytes"] == b.stat().st_size
    return dict(**rec, seconds=perf_counter() - t)


def exchange(page, name):
    raw = DEMO / (name + ".eqw")
    result = TEST / (name + ".eqg")
    before = convert(page, raw)
    after = convert(raw, result)
    assert (
        before["pixels_sha256"] == after["pixels_sha256"]
        and not after["corrected_signs"]
    )
    return result, dict(
        before=before, after=after, input=sha(page), byte_match=sha(page) == sha(result)
    )


def ask(page, q, out):
    t = perf_counter()
    raw = subprocess.check_output(
        [
            sys.executable,
            "-B",
            "-m",
            "equisymbol.follow_page",
            "--network",
            "cited",
            "--page",
            str(page),
            "--read",
            str(q),
            "--out",
            str(out),
        ],
        timeout=300,
    )
    answer = json.loads(raw)
    report = read(out / "read.json")
    assert len(report["turns"]) == 1 and report["network"] == "cited"
    action = report["turns"][0]
    assert action["action"] == answer["action"] == "quote"
    assert action["answer"]["text"] == answer["text"] and answer["span"] is not None
    elapsed = action.pop("read_seconds")
    return (
        report,
        answer,
        dict(
            seconds=perf_counter() - t,
            reading=elapsed,
            answer=sha(out / "001" / "answer.eqg"),
            source=sha(out / "001" / "source.eqg"),
            receipt=sha(out / "read.json"),
        ),
    )


def main(measurement, delivery):
    os.umask(0o077)
    cg, t = cap.setup((FINAL, DEMO, TEST), cpu=True)
    assert sha(OUT) == measurement
    evidence = read(OUT)
    assert bind() == evidence["bindings"] and evidence["matched"]
    path = INPUT / "delivery.json"
    assert sha(path) == delivery
    previous = read(path)
    files = previous["example"]
    src = INPUT / "example"
    assert previous["network"] == "cited" and all(
        sha(src / f) == v for f, v in files.items()
    )
    TEST.mkdir()
    DEMO.mkdir()
    page = src / "page.eqg"
    q = src / "001/question.eqg"
    p1, clock1 = exchange(page, "page")
    q1, clock2 = exchange(q, "question")
    original, response, a = ask(page, q, TEST / "source")
    new, reply, b = ask(p1, q1, TEST / "returned")
    assert (
        original == new
        and response == reply
        and a["source"] == b["source"]
        and a["answer"] == b["answer"]
    )
    assert original["weights"] == previous["reader"]
    _, clock3 = exchange(TEST / "returned/001/source.eqg", "source")
    # Retain a public frame of the actually recovered source marks.
    image = convert(DEMO / "source.eqw", DEMO / "source.png")
    assert image["pixels_sha256"] == clock3["before"]["pixels_sha256"]
    cost = cap.cpu_cost(cg, t)
    assert cost["seconds"] < 2700
    write(
        FINAL,
        dict(
            measurement=measurement,
            application=delivery,
            program={
                str(s): sha(s)
                for s in [
                    "equisymbol/follow_page.py",
                    "tools/ilm-ink",
                    "research/sign_register/live.py",
                ]
            },
            request=dict(page=clock1, question=clock2),
            response=reply,
            model=original["weights"],
            original=a,
            returned=b,
            source=clock3,
            picture=image,
            files={f.name: sha(f) for f in DEMO.iterdir()},
            cost=cost,
            matched=True,
            qualified=evidence["eligible"],
        ),
    )
    print("application", sha(FINAL), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
