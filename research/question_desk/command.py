"""Reproduce the browser's physical handoff from the public terminal command."""

import json
from pathlib import Path
import os
import sys
import subprocess
from tempfile import mkdtemp
from time import perf_counter

from research.visual_dialogue import common as c
from equisymbol.linked_question import marks

SITE = c.BASE / "question-desk"
LIVE = SITE / "desk"
LAUNCH = Path("tools/ilm-link")
RULE = "ce1d9603d76edb1e0fa25791efebd235904800622acdf7c660a55c3fe995c855"


def check_answer(folder, got, old, version):
    data = c.read(folder / "record.json")
    assert folder.stat().st_mode & 0o077 == 0
    for rel, digest in data["files"].items():
        assert Path(rel).name == rel
        c.check(folder / rel, digest)
    assert data["release"] == version and not data["used_previous"]
    assert data["action"] == got["action"] == old["action"]
    assert got["text"] == old["answer"]
    f = data["files"]
    assert (
        f["page.eqg"] == old["observed_page"]
        and f["question.eqg"] == old["observed_query"]
    )
    assert f.get("answer.eqg") == old["packet"] and f.get("answer.png") == old["png"]
    if old["packet"] is None:
        assert not got["eqg"] and old["action"] == "declined"
    else:
        assert Path(got["eqg"]) == folder / "answer.eqg"
    return dict(
        files=f, action=data["action"], load=data["restore_s"], seconds=data["seconds"]
    )


def check_link(name, new, earlier, row, word, version):
    out = check_answer(new, word, row["second"], version)
    info = word["insert"]
    expected = LIVE / ("desktop/" + name + "-question.eqg")
    assert info["question"] == out["files"]["question.eqg"] == c.sha(expected)
    assert info["answer"] == c.sha(earlier) == row["first"]["packet"]
    assert (new / "question.eqg").read_bytes() == expected.read_bytes()
    raw = marks(expected.read_bytes()).cells
    assert raw[info["start"] : info["stop"]] == marks(earlier.read_bytes()).cells
    return dict(**out, insert=info)


def invoke(base, key, args, fail=False):
    start = perf_counter()
    call = [LAUNCH.resolve(), "ask", "--out", key, *args]
    run = subprocess.run(call, cwd=base, capture_output=True, timeout=225)
    root = base / (key + ("-exists" if fail else "-command"))
    root.with_suffix(".log").write_bytes(run.stderr)
    root.with_suffix(".json").write_bytes(run.stdout)
    wall = perf_counter() - start
    print(key, run.returncode, round(wall, 3), flush=True)
    if fail:
        assert run.returncode == 2 and b"Give a new directory" in run.stderr
        return wall
    if run.returncode:
        raise RuntimeError(run.stderr.decode(errors="replace")[-680:])
    return json.loads(run.stdout), wall


def main(pin):
    os.umask(0o077)
    start = c.start()
    assert not (LIVE / "command.json").exists()
    prior = c.read(LIVE / "result.json", pin)
    assert prior["verified"] and prior["reader"] == "values"
    c.verify(prior["bindings"])
    for k, v in prior["files"].items():
        c.check(LIVE / k, v)
    src = SITE / "eclipses.json"
    pairs = c.read(src, prior["bindings"][str(src)])
    signed = c.pins(
        [
            LAUNCH,
            LIVE / "result.json",
            src,
            c.check(SITE / "command.md", RULE),
            Path("research/question_desk/command.py"),
            "equisymbol/linked_question.py",
            "equisymbol/glyphs.py",
            "equisymbol/day/linked_run.py",
            "equisymbol/day/questions.py",
            "equisymbol/day/reader.py",
            "equisymbol/day/workbook.py",
            "equisymbol/day/unified_answers.py",
        ]
    )
    root = Path(mkdtemp(prefix="eqg-follow-")).resolve()
    assert not root.is_relative_to(Path.cwd())
    print("Private directory", root, flush=True)

    def link(name):
        ref = pairs[name.split("-")[0]]
        fields = []
        for cli, part, text in [
            ("page", "first", ref["sources"][0]),
            ("question", "ask", ref["ask"][0]),
            ("then", "second", ref["second"]),
        ]:
            if "-print-" in name:
                file = LIVE / "inputs" / f"{name}-{part}.png"
                fields.extend(["--" + cli + "-file", os.path.relpath(file, root)])
            else:
                fields.extend(["--" + cli, text])
        return [*fields, "--before", ref["before"], "--after", ref["after"]]

    rows = prior["rows"]["desktop"]
    v = prior["pin"]
    checks = {}
    for lang in ("en", "zh"):
        for mode in ("type", "print"):
            k = f"{lang}-{mode}-solar"
            output, wall = invoke(root, k, link(k))
            row = rows[k]
            folder = root / k
            first = check_answer(folder / "first", output["first"], row["first"], v)
            if row["first"]["packet"]:
                second = check_link(
                    k,
                    folder / "second",
                    folder / "first/answer.eqg",
                    row,
                    output["second"],
                    v,
                )
                assert second["load"] == 0
            else:
                assert (
                    row["second"] is output["second"] is None
                    and not (folder / "second").exists()
                )
                second = None
            checks[k] = dict(first=first, second=second, wall=wall)
    k = "en-print-solar"
    first = next((z for z in (k, "en-print-lunar") if rows[z]["first"]["packet"]), None)
    reuse = None
    if first:
        old = (
            root / first / "first/answer.eqg"
            if first == k
            else (LIVE / "desktop" / (first + "-first.eqg")).resolve()
        )
        fresh, wall = invoke(
            root,
            "reopened",
            [
                "--page-file",
                os.path.relpath(LIVE / "inputs" / f"{first}-second.png", root),
                "--reuse",
                os.path.relpath(old, root),
                "--before",
                pairs["en"]["before"],
                "--after",
                pairs["en"]["after"],
            ],
        )
        reuse = dict(
            name=first,
            wall=wall,
            reading=check_link(first, root / "reopened", old, rows[first], fresh, v),
        )
    before = c.pins(z for z in (root / k).rglob("*") if z.is_file())
    reject = invoke(root, k, link(k), fail=True)
    c.verify(before)
    assert {str(z) for z in (root / k).rglob("*") if z.is_file()} == set(before)
    c.verify(signed)
    cost = c.cost(start)
    assert cost["wall_s"] < 1800 and not int(cost["memory.swap.peak"])
    print(
        c.save(
            LIVE / "command.json",
            dict(
                verified=True,
                browser=pin,
                runs=checks,
                reuse=reuse,
                rejected=reject,
                bindings=signed,
                coordinator=cost,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
