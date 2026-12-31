"""Run the ordinary local tools in separate processes and reopen their real downloads."""

from pathlib import Path
import os
import json
import sys
import subprocess
import time
from radial.ilm.tokens import lexicon
from radial import stream_exchange
from . import study as s, application
from .study import c

COMMAND = Path("tools/ilm-course")


def run(root, tag, args):
    t = time.monotonic()
    print(tag, flush=True)
    with (root / (tag + ".log")).open("xb") as log:
        p = subprocess.run(
            [COMMAND, *args], stdout=log, stderr=subprocess.STDOUT, timeout=900
        )
    cost = dict(wall=time.monotonic() - t, exit_code=p.returncode)
    if p.returncode:
        raise ValueError("Command failed. Inspect the local " + tag + ".log")
    return cost


def capture(file):
    receipt = c.read(file / "reading.json")
    streams = {}
    joint = lexicon()
    assert receipt["action"] == "quote" and receipt["reader"] == application.KEY
    for tag, details in receipt["strips"].items():
        raw = c.check(file / (tag + ".eqg"), details["packet"]).read_bytes()
        c.check(file / (tag + ".png"), details["png"])
        streams[tag] = (
            joint.read(stream_exchange.loads(raw, joint, pixels=32_000_000))
            .cells.strip_labels()
            .cells
        )
        assert len(streams[tag]) == details["marks"]
    (box,) = receipt["locations"]
    i, j = box["start"], box["stop"]
    assert streams["page"][i:j] == streams["original"]
    assert streams.get("view", streams["page"])[i:j] == streams["answer"]
    return receipt


def training(pin, tag):
    assert tag.isalnum()
    release, items = application.cases(pin)
    sel = c.read(
        s.path("selection"),
        s.read("course", c.sha(s.path("course")))["bindings"][str(s.path("selection"))],
    )
    course = s.read("course", c.sha(s.path("course")))
    first = next(
        i
        for i in range(course["typed"] + 1, course["typed"] + 129)
        if i not in course["course"]["ignored"]
    )
    src = s.file(sel, "practice.jsonl")
    practice = s.W / ("lessons-" + tag + ".jsonl")
    with practice.open("x") as out, src.open() as lines:
        for i, line in enumerate(lines, 1):
            if i <= 32 or i == first:
                if i == first:
                    obj = json.loads(line)
                    for q in ("question", "page"):
                        s.file(sel, obj[q]["file"])
                out.write(line)
    work = s.W / ("commands-" + tag)
    work.mkdir()
    model = work / "private"
    fit = run(work, "train", ["train", practice, "--device", "cuda", "--out", model])
    meta = c.read(model / "course.json")
    check = c.read(model / "fit.json", meta["model"])
    assert check["examples"] == 33 and check["passes"] == 3
    assert meta["lessons"]["file"] == c.sha(practice)
    assert c.sha(model / "update.safetensors") == check["weights"]
    confirm = run(work, "verify", ["check", model])
    name, i, (page, q), old = items[0]
    assert i == 0 and name == "first-pictured" and old["status"] == "ok"
    for key, data in (("page", page), ("question", q)):
        (work / (key + ".png")).write_bytes(data)
    dest = work / "reading"
    ask = run(
        work,
        "ask",
        [
            "ask",
            model,
            "--page-file",
            work / "page.png",
            "--question-file",
            work / "question.png",
            "--out",
            dest,
        ],
    )
    read = capture(dest)
    assert read["release"] == meta["model"] != release
    data = dict(
        bindings=c.pins(
            [
                s.R / "commands.py",
                s.R / "application.py",
                COMMAND,
                application.UI / "quotation.py",
                s.path("course"),
                s.path("check"),
            ]
        ),
        check=pin,
        training=fit,
        verify=confirm,
        ask=ask,
        course=c.sha(practice),
        model=meta["model"],
        paper=c.digest(page),
        prompt=c.digest(q),
        id=old["id"],
        examples=check["examples"],
        passes=check["passes"],
        steps=check["steps"],
        weights=check["weights"],
        output=c.sha(dest / "answer.eqg"),
        source=c.sha(dest / "original.eqg"),
        files={
            str(p.relative_to(work)): c.sha(p) for p in work.rglob("*") if p.is_file()
        },
    )
    print(c.save(work / "result.json", data), flush=True)


def reopen(pin, tag, trial, proof, train_tag, fit_pin):
    assert all(t.isalnum() for t in (tag, trial, train_tag))
    browser = s.W / ("app-" + trial)
    old = c.read(browser / "result.json", proof)
    tested = c.read(s.W / ("commands-" + train_tag) / "result.json", fit_pin)
    assert old["check"] == tested["check"] == pin
    check = s.read("check", pin)
    c.verify(old["bindings"])
    c.verify(tested["bindings"])
    for rel, k in old["local"].items():
        c.check(browser / rel, k)
    release = old["release"]
    model = s.W / "small"
    c.check(model / "fit.json", release)
    root = s.W / ("reopen-" + tag)
    root.mkdir()
    answer = {}
    for i in (1, 2):
        key = f"note-{i}-photo"
        original = browser / "desktop" / key
        restore = browser / "desktop" / (key + "-reused")
        current = root / key
        elapsed = run(
            root,
            key,
            [
                "ask",
                model,
                "--pin",
                release,
                "--page-file",
                original / "answer.eqg",
                "--question-file",
                original / "capture.png",
                "--out",
                current,
            ],
        )
        record = capture(current)
        a = record["strips"]
        assert a["page"]["packet"] == c.sha(original / "answer.eqg")
        same = {
            k: c.sha(restore / (k + ".eqg")) == a[k]["packet"]
            for k in ("page", "question", "answer", "original")
        }
        assert all(same.values())
        answer[key] = dict(
            same=same,
            cost=elapsed,
            packet=a["answer"]["packet"],
            source=a["original"]["packet"],
        )
    pin_file = s.A / "delivery.json"
    assert not pin_file.exists()
    public = s.A / "examples"
    public.mkdir()
    for name, row in old["rows"]["desktop"].items():
        if not name.startswith("note-") or "reused" in name:
            continue
        case = public / name
        case.mkdir()
        record = c.read(browser / "desktop" / name / "trace.json")
        for k in ("page", "question", "answer", "original", "capture"):
            if k not in record["strips"]:
                continue
            for ext in (".eqg", ".png"):
                f = browser / "desktop" / name / (k + ext)
                (case / (k + ext)).write_bytes(f.read_bytes())
        c.save(case / "reading.json", record)
    for name in ("note-1-photo", "note-2-photo"):
        for view in ("desktop", "phone"):
            shot = browser / view / (name + ".png")
            (public / (name + "-" + view + ".png")).write_bytes(shot.read_bytes())
    data = dict(
        application=proof,
        check=pin,
        commands=fit_pin,
        release=release,
        cost=old["cost"],
        bindings=old["bindings"],
        private_fit=tested,
        reopened=answer,
        matched=old["matched"],
        possible=old["possible"],
        observations=old["rows"],
        devices=[old["before"], old["after"]],
        available=check["available"],
        range_improved=check["range_improved"],
        public={
            str(f.relative_to(s.A)): c.sha(f)
            for f in sorted(public.rglob("*"))
            if f.is_file()
        },
    )
    print(c.save(pin_file, data), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    {"training": training, "reopen": reopen}[sys.argv[1]](*sys.argv[2:])
