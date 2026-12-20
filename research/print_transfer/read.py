"""Ask the installed writer directly. The earlier line decisions are immutable."""

from __future__ import annotations
from collections import Counter
from time import perf_counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import torch

from equisymbol import reading as api, print_choice as lens
from equisymbol.visual_dialogue import reading
from research.follow_ink.study import start
from research.print_reading.single import (
    frames,
    s,
    closure,
    learn,
    output,
    device,
    c,
    same,
)
from research.print_reading import single

E = c.BASE / "print-transfer"
W = c.HOME / "print-transfer"
B = c.BASE / "reader-access"
SOURCE = Path("research/print_transfer")
OUT = W / "replies"
EMIT = E / "answers.json"
RULE = E / "protocol.md"
ORDER = ("photo", "choice")
OFFSET = 16
N = 128


def order(number):
    """Alternate which reader goes first across questions and across both prints."""
    return ORDER[::-1] if (number // 2 + number % 2) % 2 else ORDER


def sampled(source, decisions):
    count = Counter()
    selected = []
    for row, opt in zip(source, decisions, strict=True):
        assert (row["frame"], closure.key(row)) == (opt["frame"], closure.key(opt))
        if row["split"] != s.TEST:
            continue
        g = row["group"]
        i = count[g]
        count[g] += 1
        if OFFSET * 2 <= i < (OFFSET + N) * 2:
            selected.append((row, opt))
    assert set(count) == set(s.GROUPS)
    assert len(selected) == 2 * N * len(s.GROUPS)
    for i in range(0, len(selected), 2):
        pair = selected[i : i + 2]
        assert (
            len({(r["group"], r["id"]) for r, _ in pair}) == 1
            and tuple(r["view"] for r, _ in pair) == frames.VIEWS
        )
    assert len({r["id"] for r, _ in selected}) == len(selected) // 2
    return selected


def inventory(issue):
    record = c.read(learn.ASSIGNMENT, issue)
    c.verify(record["bindings"])
    assert c.read(learn.FIT, record["fit"])["weights"] == lens.DIGEST
    items, pictures = frames.verified("held", record["camera"])
    proposals = c.consume(learn.CHOICES, record["choices"])
    return record, sampled(items, proposals), pictures


def produce(reader, arm, x, decision, raw, store, seen):
    start = device.tick()
    response = reader.read(raw, limit=x["limit"])
    info, assets = response.export()
    elapsed = device.tick() - start
    turn = response.turn
    route = response.view["print"]
    assert route["selected"] == (decision["selected"] if arm == "choice" else "photo")
    if arm == "choice":
        assert route["estimates"] == decision["values"]
    assert same(turn.optics["question"].inspection.evidence()) == x["eye"]
    original = reading.restore({k: assets["question/" + k] for k in reading.PAGE})
    assert original.assets() == turn.question.assets()
    assert original.picture().tobytes() == reading.ink.photo(raw).tobytes()
    assert info["files"].get("question/proposed.eqg") == x["marks"]
    assert all(c.digest(data) == info["files"][key] for key, data in assets.items())
    for label, obj in (
        ("proposed", turn.optics["question"].marks),
        ("crops", turn.optics["question"].cuts),
    ):
        if obj is not None:
            assert reading.opaque(assets["question/" + label + ".eqg"]) == obj.glyphs
    logged = output.archive(store, seen, turn.result.answer)
    assert info["files"]["answer.eqg"] == logged["packet"]
    assert info["files"]["decisions.eqg"] == logged["marks"]
    assert response.trail is None
    return dict(
        seconds=elapsed,
        limit=x["limit"],
        position=turn.result.prompt_positions,
        plan=route,
        files=info["files"],
        **logged,
    )


def bindings(issue, policy, standalone):
    distribution = c.read(B / "standalone.json", standalone)
    c.check(RULE, policy)
    for k, pin in distribution["files"].items():
        if k.endswith((".py", ".js", ".css", ".npz", ".safetensors")):
            c.check(k, pin)
    return {
        str(learn.ASSIGNMENT): issue,
        str(RULE): policy,
        str(B / "standalone.json"): standalone,
        str(lens.WEIGHTS.relative_to(Path.cwd())): lens.DIGEST,
        **c.pins(
            [
                SOURCE / "read.py",
                SOURCE / "score.py",
                single.C / "single.py",
                single.C / "learn.py",
                "research/visual_dialogue/responses.py",
                "equisymbol/print_choice.py",
                "equisymbol/reading.py",
                "equisymbol/visual_dialogue/print_page.py",
                "equisymbol/visual_dialogue/live_layer.py",
            ]
        ),
    }


def emit(issue, policy, standalone):
    tick = start("print-transfer", budget=20)
    cv2.setNumThreads(1)
    if OUT.exists() or EMIT.exists():
        raise FileExistsError(OUT)
    fixed = bindings(issue, policy, standalone)
    record, selected, pictures = inventory(issue)
    rows = []
    W.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=W) as tmp:
        folder = Path(tmp) / "run"
        folder.mkdir()
        seen = set()
        t0 = perf_counter()
        with api.open_reader(
            device="0", model="page", replay=True, print_mode="choice"
        ) as adaptive:
            assert lens.parameter_count(adaptive.camera) == 1747
            readers = {
                "photo": api.Reader(
                    adaptive.model, camera=lens.camera("photo", adaptive.camera.eye)
                ),
                "choice": adaptive,
            }
            about = adaptive.model.about
            wall = device.tick()
            with ZipFile(pictures) as images, ZipFile(
                folder / "glyphs.zip", "x"
            ) as archive:
                for i, (x, decision) in enumerate(selected):
                    raw, _ = frames.recover(images, x)
                    turns = {
                        m: produce(readers[m], m, x, decision, raw, archive, seen)
                        for m in order(i)
                    }
                    rows.append(
                        dict(
                            id=x["id"],
                            view=x["view"],
                            frame=x["frame"],
                            group=x["group"],
                            order=order(i),
                            turns=turns,
                        )
                    )
                    if (i + 1) % 16 == 0:
                        print(i + 1, round(device.tick() - wall, 2), flush=True)
            ended = device.tick()
            peak = torch.cuda.max_memory_allocated()
            if peak > 19 << 30:
                raise MemoryError("GPU ceiling exceeded")
        files = {
            "answers.jsonl.gz": c.rows(folder / "answers.jsonl.gz", rows),
            "glyphs.zip": c.sha(folder / "glyphs.zip"),
        }
        assert list(
            c.consume(folder / "answers.jsonl.gz", files["answers.jsonl.gz"])
        ) == same(rows)
        c.verify(fixed)
        folder.rename(OUT)
    digest = c.save(
        EMIT,
        dict(
            bindings=fixed,
            source=issue,
            camera=record["camera"],
            panels=record["panel"],
            files=files,
            calls=2 * len(rows),
            peak_bytes=peak,
            selector=lens.DIGEST,
            about=about,
            elapsed_s=ended - wall,
            load_s=wall - t0,
            cost=c.cost(tick),
        ),
    )
    print(digest)


if __name__ == "__main__":
    emit(*sys.argv[1:])
