"""Restore the CPU reader and test all preselected requests and ink round trips."""

from __future__ import annotations
from pathlib import Path
import sys
import subprocess
from time import perf_counter
from tempfile import TemporaryDirectory
import torch
import cv2

from equisymbol import read_phrase as cli
from research.surprising_ink import lines
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from . import study as s
from .source import c

REQUESTS = "bb6325d284cfa0540bc982c23c7dd5f3f257fcfcc97ec626bcc1bf237fc13764"
FOLDER = s.A / "examples"


def evidence(line, bank, outcome, directory):
    response, choice, analysis = outcome
    selected = bank[analysis["selected"] - 1]
    assert choice == selected.marks.strip_labels()
    a = analysis["first"] - 1
    b = a + analysis["width"]
    assert response.cells == line.marks.cells[:a] + choice.cells + line.marks.cells[b:]
    if directory is not None:
        cli.publish(directory, line, outcome)
        assert lines.readback(directory, "answer") == response
        assert lines.readback(directory, "alternatives") == choice
        assert lines.readback(directory, "source") == line.marks
    return len(response) - len(choice)


def examples(root, reader, bank, items):
    paths = []
    for j, word in enumerate(bank, 1):
        line = reader.view("text", word)
        packet = Carrier.make(lexicon(), line.marks)
        file = root / f"choice-{j:02}.eqg"
        file.write_bytes(packet.payload)
        paths.append(file)
    typed = [reader.view("text", q) for q in bank]
    packets = [reader.view("glyphs", q) for q in paths]
    assert all(a.marks == b.marks for a, b in zip(typed, packets, strict=True))
    details = []
    for j, (question, truth) in enumerate(items, 1):
        folder = root / f"{j:02}"
        views = lines.sources(folder, dict(text=question))
        rows = {}
        slot = question.index("□") + 1
        for name, (mode, arg) in views.items():
            pixel = mode == "image"
            t = perf_counter()
            try:
                line = reader.view(mode, arg)
            except ValueError as exc:
                if not pixel:
                    raise
                rows[name] = dict(error=str(exc), right=False)
                continue
            if len(line.marks) != len(question):
                assert pixel
                rows[name] = dict(error="segmentation length", right=False)
                continue
            options = (
                packets
                if name == "glyphs"
                else [reader.view("text", q, line.serif) for q in bank]
            )
            result = cli.complete(reader, line, options, slot if pixel else None)
            dt = perf_counter() - t
            if name == "text":
                anchor = result
            elif not pixel:
                assert anchor == result
            count = evidence(
                line,
                options,
                result,
                folder / name if pixel or name == "text" else None,
            )
            record = result[2]
            estimate = bank[record["selected"] - 1]
            rows[name] = dict(
                first=slot,
                selected=estimate,
                correct_rank=next(
                    i
                    for i, row in enumerate(record["proposals"], 1)
                    if bank[row["choice"] - 1] == truth
                ),
                right=estimate == truth,
                context_retained=count,
                answer=result[0].fingerprint,
                seconds=dt,
                error=None,
            )
        details.append(dict(question=question, expected=truth, results=rows))
    return details


def main(pin):
    t = s.begin("service")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    _, b = s.read("recount", pin)
    prompts = c.read(s.A / "requests.json", REQUESTS)
    b |= s.bind(
        s.R / "service.py",
        s.A / "requests.json",
        s.prior.P / "lines.py",
        "equisymbol/gap_release.py",
        "equisymbol/read_phrase.py",
        "equisymbol/read_gap.py",
        "equisymbol/visible_reply.py",
        "equisymbol/illustrated_release.py",
        s.M / "square_lines.py",
        s.M / "exchange.py",
        "radial/ilm/tokens.py",
    )
    if FOLDER.exists():
        raise FileExistsError("Existing examples")
    bank = prompts["bank"]
    items = prompts["requests"]
    with TemporaryDirectory(dir=s.W) as name:
        root = Path(name) / "examples"
        fresh = Path(name) / "cold"
        root.mkdir()
        start = perf_counter()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "equisymbol.read_phrase",
                "--text",
                items[0][0],
                "--choices",
                *bank,
                "--out",
                str(fresh),
            ],
            check=True,
        )
        cold = perf_counter() - start
        start = perf_counter()
        reader = cli.Reader.load()
        restore = perf_counter() - start
        originals = examples(root, reader, bank, items)
        for file in fresh.iterdir():
            assert file.read_bytes() == (root / "01" / "text" / file.name).read_bytes()
        counts = {
            mode: dict(
                lines=len(items),
                right=sum(r["results"][mode]["right"] for r in originals),
                errors=sum(bool(r["results"][mode]["error"]) for r in originals),
            )
            for mode in lines.METHODS
        }
        files = {}
        for file in sorted(root.rglob("*")):
            if file.is_file():
                key = str(file.relative_to(root))
                dest = FOLDER / key
                files[key] = c.install(
                    dest, lambda stream: stream.write(file.read_bytes())
                )
                dest.chmod(0o644)
                for folder in dest.parents:
                    if folder == s.A:
                        break
                    folder.chmod(0o755)
                c.check(dest, files[key])
    s.save(
        "service",
        t,
        b,
        recount=pin,
        cold_s=cold,
        load_s=restore,
        cases=originals,
        totals=counts,
        files=files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
