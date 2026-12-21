"""A known gap in a line of print, presented in five different ways."""

from __future__ import annotations
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import subprocess
import torch
import cv2
from equisymbol import read_gap as cli
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import ink
from radial.ilm.tokens import lexicon, vocabulary
from radial.stream_folio import png
from . import study as s
from .study import c


PLAN = "7bfbef2287077c3d676dea1fef35bb8c8d25f21bee4970df671ec5713e71fda3"
QUESTIONS = "649352440b4505b482ed01e8546d8991bcf3be4cacf753c20045092a35847449"
EX = s.A / "examples"
RESULT = s.A / "lines-result.json"
METHODS = ("text", "tokens", "glyphs", "photo", "serif")


def plan():
    c.check(s.A / "lines.md", PLAN)
    items = c.read(s.A / "lines.json", QUESTIONS)["pairs"]
    assert len(items) == 8
    cases = []
    for j, (before, first, one, second, two) in enumerate(items, 1):
        assert first != second and before and "？" not in before
        for v, (want, suffix) in enumerate(((first, one), (second, two))):
            source = before + "？" + suffix
            assert len(want) == 1 and len(source) < 64 and source.count("？") == 1
            cases.append(
                dict(
                    pair=j,
                    variant=v,
                    name=f"{j}{'ab'[v]}",
                    text=source,
                    slot=len(before) + 1,
                    expected=want,
                )
            )
    return cases


def bindings(terminal, fit):
    _, pins = s.load("transfer-result", terminal)
    head, required = s.load("meaning", fit)
    from equisymbol.gap_release import ASSIGNED, ATLAS

    assert head["weights"] == ASSIGNED
    atlas = cli.ROOT / "atlas.npz"
    assert ATLAS == c.read(s.path("train-data"), head["data"])["files"][atlas.name]
    c.check(atlas, ATLAS)
    c.check(cli.ROOT / "meaning.safetensors", ASSIGNED)
    return (
        pins
        | required
        | s.bindings(
            s.P / "lines.py",
            s.A / "lines.md",
            s.A / "lines.json",
            cli.ROOT / "meaning.safetensors",
            atlas,
            "equisymbol/read_gap.py",
            "equisymbol/gap_release.py",
            "equisymbol/visible_reply.py",
            "equisymbol/visual_dialogue/square_lines.py",
            "equisymbol/visual_dialogue/gap_reader.py",
            "equisymbol/visual_dialogue/gap_decision.py",
            "equisymbol/visual_dialogue/ink.py",
            "equisymbol/visual_dialogue/exchange.py",
            "radial/ilm/tokens.py",
        )
    )


def sources(old, case):
    old.mkdir()
    text = case["text"]
    line = ink.typeset(text)
    packet = Carrier.make(lexicon(), line)
    (old / "question.eqg").write_bytes(packet.payload)
    (old / "ids.json").write_text(
        json.dumps(dict(vocabulary="native", ids=vocabulary().encode(text)))
    )
    (old / "clean.png").write_bytes(png(ink.snapshot(text)))
    (old / "serif.png").write_bytes(png(ink.snapshot(text, serif=True, damage=15)))
    return dict(
        text=("text", text),
        tokens=("tokens", old / "ids.json"),
        glyphs=("glyphs", old / "question.eqg"),
        photo=("image", old / "clean.png"),
        serif=("image", old / "serif.png"),
    )


def readback(directory, label):
    return Carrier.receive(lexicon(), (directory / (label + ".eqg")).read_bytes()).ink


def verify(directory, scan, reply, index):
    produced = readback(directory, "answer")
    src = readback(directory, "source")
    options = readback(directory, "alternatives")
    assert src == scan.marks.strip_labels() and len(src) == len(produced)
    assert len(options) == 5
    assert tuple(item["glyph"] for item in reply["gap"]["options"]) == tuple(
        cell.digest for cell in options.cells
    )
    for j, cell in enumerate(produced.cells):
        if j == index and not reply["gap"]["no_drawing"]:
            assert cell == options.cells[0]
        else:
            assert cell == src.cells[j]
    assert reply["answer"]["appearance"] == produced.fingerprint
    return len(src) - 1


def example(root, reader, case):
    values = sources(root, case)
    assert tuple(values) == METHODS
    answers = {}
    original = first = alternatives = reference = None
    for name, (kind, value) in values.items():
        photo = kind == "image"
        t = perf_counter()
        slot = case["slot"]
        try:
            seen = reader.view(kind, value)
        except ValueError as exc:
            if not photo:
                raise
            answers[name] = dict(
                failure=str(exc), seconds=perf_counter() - t, exact=False
            )
            continue
        size = len(seen.marks) == len(case["text"])
        if not size:
            assert photo
            answers[name] = dict(
                failure="number of marks",
                observed=len(seen.marks),
                exact=False,
                seconds=perf_counter() - t,
            )
            continue
        proposed = reader.predict(seen, slot)
        elapsed = perf_counter() - t
        ref = proposed[2]
        estimate = ref["options"][0]["reading"] if not ref["no_drawing"] else None
        top = [r["reading"] for r in ref["options"]]
        result = dict(
            failure=None,
            reading="".join(x or "□" for x in seen.names),
            context_ok=all(
                j == slot - 1 or c == x
                for j, (c, x) in enumerate(zip(case["text"], seen.names, strict=True))
            ),
            name=estimate,
            exact=estimate == case["expected"],
            top=top,
            covered=case["expected"] in top,
            seconds=elapsed,
        )
        if not photo and name != "text":
            assert (
                seen.marks == original
                and proposed[0] == first
                and proposed[1] == alternatives
                and ref == reference
            )
        else:
            reply = cli.publish(root / name, seen, proposed)
            result["fixed_pixels"] = verify(root / name, seen, reply, slot - 1)
            if name == "text":
                original = seen.marks
                first, alternatives, reference = proposed
                control = case["text"].replace("？", "字")
                alt = reader.predict(reader.view("text", control), slot)
                assert alt[1:] == proposed[1:]
                if not ref["no_drawing"]:
                    assert alt[0] == proposed[0]
        answers[name] = result
    return case | dict(conditions=answers)


def aggregate(records):
    report = {}
    for name in METHODS:
        r = [x["conditions"][name] for x in records]
        assert len(r) == 16
        report[name] = dict(
            total=len(r),
            failures=sum(bool(x["failure"]) for x in r),
            top=sum(x["exact"] for x in r),
            five=sum(bool(x.get("covered")) for x in r),
            context=sum(bool(x.get("context_ok")) for x in r),
            pairs=sum(
                x["exact"] and y["exact"] for x, y in zip(r[::2], r[1::2], strict=True)
            ),
            different=sum(
                x.get("name") != y.get("name")
                for x, y in zip(r[::2], r[1::2], strict=True)
                if not (x["failure"] or y["failure"])
            ),
            fixed_pixels=sum(x.get("fixed_pixels", 0) for x in r),
            seconds=sum(x["seconds"] for x in r),
        )
    return report


def main(terminal, fit):
    start = c.start()
    cv2.setNumThreads(1)
    if EX.exists() or RESULT.exists():
        raise FileExistsError(EX)
    if int(c.cost(start)["memory.max"]) > 8 << 30 or torch.cuda.is_available():
        raise RuntimeError("CPU only")
    cases = plan()
    b = bindings(terminal, fit)
    with TemporaryDirectory(dir=s.W) as td:
        scratch = Path(td)
        root = scratch / "lines"
        root.mkdir()
        first = cases[0]
        t = perf_counter()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "equisymbol.read_gap",
                "--text",
                first["text"],
                "--slot",
                str(first["slot"]),
                "--out",
                str(scratch / "fresh"),
            ],
            check=True,
        )
        cold = perf_counter() - t
        t = perf_counter()
        reader = cli.Reader.load()
        restore = perf_counter() - t
        records = [example(root / case["name"], reader, case) for case in cases]
        for file in (scratch / "fresh").iterdir():
            assert (
                file.read_bytes()
                == (root / first["name"] / "text" / file.name).read_bytes()
            )
        by = aggregate(records)
        c.verify(b)
        files = {}
        for file in sorted(root.rglob("*")):
            if file.is_file():
                key = str(file.relative_to(root))
                target = EX / key
                files[key] = c.install(target, lambda w: w.write(file.read_bytes()))
                assert c.sha(file) == files[key]
                target.chmod(0o644)
                target.parent.chmod(0o755)
    cost = c.cost(start)
    assert cost["wall_s"] < 3600 and not int(cost["memory.swap.peak"])
    digest = c.save(
        RESULT,
        dict(
            stage="lines",
            bindings=b,
            files=files,
            cases=records,
            conditions=by,
            fresh_s=cold,
            load_s=restore,
            cost=cost,
        ),
    )
    print(digest, by, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
