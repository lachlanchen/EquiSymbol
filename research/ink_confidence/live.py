"""Reopen the first two offers and reviews as new command processes. Raw pages stay private."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from equisymbol import review_ink as tool
from equisymbol import page_packets as packet
from research.document_reading import enroll, witness
from research.page_memory import documents
from research.stream_exam_kit import load_rows
from . import study as s

CODE = (
    "equisymbol/review_ink.py",
    "equisymbol/page_packets.py",
    "equisymbol/scan_review.py",
    "equisymbol/visible_reply.py",
    "equisymbol/whole_page.py",
    "equisymbol/field_system.py",
    "equisymbol/scan.py",
    "equisymbol/scan_plane.py",
    "research/document_reading/witness.py",
    "research/stream_runtime.py",
)


def first(scores):
    counts = Counter()
    for row in scores:
        arm = "offer" if row["values"]["ink"] >= 0.8 else "review"
        if counts[arm] >= 2:
            continue
        counts[arm] += 1
        yield arm, row
        if sum(counts.values()) == 4:
            break


def readout(directory, name):
    y = s.c.read(directory / "result.json")
    for k, v in y["files"].items():
        assert Path(k).name == k
        s.c.check(directory / k, v)
    info = y["strips"][name]
    word = (directory / (name + ".eqg")).read_bytes()
    raw = (directory / (name + ".png")).read_bytes()
    assert s.c.digest(word) == info["packet"] and s.c.digest(raw) == info["png"]
    pack = packet.Carrier.receive(packet.lexicon(), word)
    assert not pack.corrections and len(pack.ink) == info["marks"]
    packet.runtime.verify(word, raw, info["boxes"], pack.ink)
    return pack.ink


def run(path, source, prompt, estimator, gpu=True):
    question = (
        ["--question-eqg", str(prompt)]
        if isinstance(prompt, Path)
        else ["--question=" + prompt]
    )
    cmd = [
        sys.executable,
        "-m",
        "equisymbol.review_ink",
        str(source),
        *question,
        "--out",
        str(path),
        "--estimator",
        estimator,
    ] + (["--cuda"] if gpu else [])
    start = perf_counter()
    proc = subprocess.run(cmd, check=False, capture_output=True, timeout=500)
    wall = perf_counter() - start
    if proc.returncode:
        (path.parent / (path.name + ".stderr")).write_bytes(proc.stderr)
        raise RuntimeError("Review command failed. See private log.")
    result = json.loads(proc.stdout.splitlines()[-1])
    peak = result["peak_gpu"]
    assert 0 < peak < 21 << 30 if gpu else peak == 0
    details = s.c.read(path / "result.json")
    assert (
        details["reader"] == s.PAGE
        and details["estimator"] == estimator
        and details["source"] == s.c.sha(source)
    )
    assert details["qualifies"] == result["clears_threshold"]
    assert result["confidence"] == details["scores"]["ink"]
    return details, peak, wall


def compare(arm, received, row, query, reply, path):
    displayed = received["proposed"]
    same = {
        k: reply.get(k) == displayed.get(k)
        for k in (
            "status",
            "stop",
            "start",
            "end",
            "camera",
            "unknown",
            "text",
            "word",
            "locations",
        )
    }
    same["question"] = readout(path, "question") == tool.value(query["question"])
    same["threshold"] = received["qualifies"] == (arm == "offer")
    same["ink"] = same["codes"] = True
    if reply["status"] == "ok" and displayed["status"] == "ok":
        for raw, file in (("original", "source"), ("visual", "answer")):
            ink = readout(path, file)
            same["ink"] &= s.c.digest(witness.pack(ink)) == row[raw] == reply[raw]
        if reply["camera"] == "scan":
            same["codes"] = (
                (path / "answer.signs").read_bytes().hex() == reply["codes"]
                if (path / "answer.signs").is_file()
                else False
            )
    else:
        same["ink"] = (
            set(received["strips"]) == {"question"} and reply["status"] != "ok"
        )
    assert all(
        k in received["files"]
        for k in ("index.html", "page.jpg", "question.png", "question.eqg")
    )
    return dict(
        same=same,
        all_identical=all(same.values()),
        delta={k: received["scores"][k] - p for k, p in row["values"].items()},
        record_sha256=s.c.sha(path / "result.json"),
    )


def main(check):
    t, b = s.begin("live", s.path("check"), documents.OUT, *CODE, s.CODE, gpu=True)
    verification = s.read("check", check)
    grade = s.read("result", verification["result"])
    z = s.read("score", grade["score"])
    fit = s.read("fit", z["fit"])
    assert z["reader"] == tool.READER == s.PAGE and verification["original"] == 5349
    estimator = fit["files"]["confidence.json"]
    native = s.c.read(documents.OUT, s.READ)
    pred = list(load_rows(documents.ANSWERS, native["files"][documents.ANSWERS.name]))
    questions, pictures = enroll.originals(s.VAL)
    trials = list(first(s.rows(z, s.LOCAL / "scores.gz")))
    hits = Counter()
    logs = []
    base = s.LOCAL / "command"
    base.mkdir(mode=0o700)
    with TemporaryDirectory(dir=s.LOCAL) as folder:
        for ordinal, (arm, row) in enumerate(trials):
            i = row["index"]
            current = questions[i]
            archived = pred[i]["outputs"]["page"]["auto"]
            data = pictures[current["page"]]
            assert current["id"] == row["id"] and s.c.digest(data) == current["encoded"]
            path = Path(folder) / "source.png"
            path.write_bytes(data)
            name = arm + str(hits[arm])
            hits[arm] += 1
            # First check the exact device of the experiment, then the CPU with the
            # first call's EQG question. No labels or marked-up source reach either child.
            prompt = current["question"]
            for device in ("gpu", "cpu"):
                out = base / (name + "-" + device)
                received, peak, wall = run(
                    out, path, prompt, estimator, gpu=device == "gpu"
                )
                verdict = compare(arm, received, row, current, archived, out)
                logs.append(
                    dict(
                        case=ordinal,
                        arm=arm,
                        device=device,
                        peak_gpu=peak,
                        wall_s=wall,
                        **verdict,
                    )
                )
                prompt = out / "question.eqg"
            print(
                "reopen",
                ordinal + 1,
                arm,
                [p["all_identical"] for p in logs[-2:]],
                flush=True,
            )
    assert hits["review"] + hits["offer"] == len(trials)
    release = (
        grade["shortcut"] and len(logs) == 8 and all(q["all_identical"] for q in logs)
    )
    s.end(
        "live",
        t,
        b,
        check=check,
        reader=tool.READER,
        estimator=estimator,
        observations=len(trials),
        measurements=logs,
        release=release,
        passed=grade["shortcut"],
        accounts=grade["accounting"]["worth_live"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
