"""Answer every unsegmented print question before the answer and layout join."""

from __future__ import annotations
import sys
from time import perf_counter
from collections import Counter
from tempfile import TemporaryDirectory
from base64 import b64encode
from pathlib import Path
from zipfile import ZipFile, ZipInfo
import torch
import cv2

from radial.stream_unified import Model
from radial.stream_exchange import dumps
from radial.stream_selection_base import CARD, PIN
from radial.stream_visual_answer import Reader
from radial import stream_paper_reader as paper
from research import prepare_stream_paper_questions as sources
from research import train_stream_visual_selection as training
from research.stream_foreign_features import resources
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows, save_rows

OUT = sources.PUBLIC / "freeze.json"
ROOT = sources.ROOT / "observations"
SCRIPT = "research/read_stream_paper_questions.py"
BASES = [
    SCRIPT,
    sources.SCRIPT,
    str(CARD),
    str(sources.BRIEF),
    "research/stream_exam_kit.py",
    "research/stream_foreign_features.py",
    "radial/stream_paper_reader.py",
    "radial/stream_visual_answer.py",
    "radial/stream_capture.py",
    "radial/stream_unified.py",
    "radial/stream_vision.py",
    "radial/stream_tape.py",
    "radial/stream_engine.py",
    "radial/stream_edges.py",
    "radial/stream_exchange.py",
    "radial/stream_folio.py",
]


def bindings():
    return (
        {path: sha(path) for path in BASES}
        | training.pins()
        | {str(p): sha(p) for p in sorted(Path("radial").glob("glyph_*.py"))}
    )


def verify(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Supply signed print observations")
    a = read(OUT)
    assert bindings() == a["bindings"]
    assert training.check("joint", a["fit"])["weights"] == a["weights"]
    assert all(sha(ROOT / f) == v for f, v in a["files"].items())
    original = sources.verified(a["inputs"])
    keys = [(k["id"], t, k["images"][t]) for k in original for t in sources.CONDITIONS]
    rows = list(load_rows(ROOT / "pages.jsonl.gz", a["files"]["pages.jsonl.gz"]))
    assert [(r["id"], r["edition"], r["image"]) for r in rows] == keys
    assert len(rows) == a["pages"] == 344
    assert all(
        len(r["questions"]) == 2 and all(set(z) == set(paper.VIEWS) for z in r["questions"])
        for r in rows
    )
    return rows


def observe(camera, network, blob, entry, store, ticks, count):
    t = perf_counter()
    try:
        photo = paper.photograph(camera, blob)
    except ValueError as exc:
        ticks["camera"] += perf_counter() - t
        count["unsupported_pages"] += 1
        return dict(error=str(exc), questions=[{k: None for k in paper.VIEWS} for _ in range(2)])
    torch.cuda.synchronize()
    ticks["camera"] += perf_counter() - t
    original = photo.folio
    base = store(dumps(camera.joint.encode(original))) if len(original) else None
    marked = paper.provisional(camera.joint, original)
    count["source_cells"] += len(original)
    count["proposed"] += sum(g.suggested is not None for g in original.cells)
    count["assigned"] += sum(
        a.rgba != b.rgba or a.width != b.width or a.height != b.height
        for a, b in zip(original.cells, marked.cells, strict=True)
    )
    fields = [(g.box, g.method, g.line, g.suggested, g.confidence) for g in original.cells]
    questions = []
    for txt in entry["questions"]:
        q = network.receive(txt)
        answers = {}
        for mode in paper.VIEWS:
            key = "answer_" + mode
            count["requests"] += 1
            t = perf_counter()
            try:
                y, _ = paper.answer(network, q, original, mode)
            except ValueError as exc:
                if str(exc) not in (
                    "A nonempty visible stream is required",
                    "Supply 1 through 960 input cells without truncation",
                    "Language input exceeds 1,024 pieces",
                ):
                    raise
                answers[mode] = {"error": str(exc)}
                count["failure_" + mode] += 1
            else:
                torch.cuda.synchronize()
                count[key] += 1
                rec = y.receipt()
                assert store(y.packet) == rec["surface"]
                assert rec["source"] == original.fingerprint
                answers[mode] = dict(reply=rec, code=b64encode(y.edges).decode("ascii"))
            ticks[mode] += perf_counter() - t
        questions.append(answers)
    return dict(
        source=base,
        source_fp=original.fingerprint,
        plane=photo.plane.size,
        angle=int(photo.view.orientation.turns),
        deskew=float(photo.view.deskew),
        layout=fields,
        transcript=photo.view.text,
        reading=marked.project(),
        questions=questions,
    )


def collect(path, camera, network, inputs):
    rows = []
    count = Counter()
    ticks = Counter()
    added = set()
    with ZipFile(sources.PAGES / "images.zip") as archive, ZipFile(path / "ink.zip", "w") as z:

        def store(payload):
            tag = sources.digest(payload)
            if tag not in added:
                z.writestr(ZipInfo(tag), payload)
                added.add(tag)
            return tag

        for entry in inputs:
            for edition in sources.CONDITIONS:
                name = entry["images"][edition]
                blob = archive.read(name)
                assert sources.digest(blob) == name
                item = observe(camera, network, blob, entry, store, ticks, count)
                rows.append(dict(id=entry["id"], edition=edition, image=name, **item))
                if len(rows) % 16 == 0:
                    print(
                        "whole pages",
                        len(rows),
                        round(ticks["camera"], 2),
                        round(sum(ticks.values()), 2),
                        flush=True,
                    )
    assert len(rows) == 344 and count["requests"] + 6 * count["unsupported_pages"] == 2064
    assert all(
        count["answer_" + k] + count["failure_" + k] + 2 * count["unsupported_pages"] == 688
        for k in paper.VIEWS
    )
    save_rows(path / "pages.jsonl.gz", rows)
    return dict(seconds=dict(ticks), counts=dict(count), pages=len(rows), members=len(added))


@torch.inference_mode()
def main(inputs, fit):
    start = perf_counter()
    if OUT.exists() or ROOT.exists():
        raise FileExistsError("Print release already exists")
    signed = bindings()
    queries = sources.verified(inputs)
    card = training.check("joint", fit)
    assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(0.76)
    camera, base = Model.load(CARD, expected=PIN, device="cuda", books=False, with_shelf=False)
    try:
        reader = Reader.load("joint", fit, "cuda", shared=(camera, base))
        torch.cuda.synchronize()
        setup = perf_counter() - start
        with TemporaryDirectory(dir=ROOT.parent) as folder:
            local = Path(folder)
            stats = collect(local, camera, reader, queries)
            assert bindings() == signed
            files = {p.name: sha(p) for p in sorted(local.iterdir())}
            cost = resources(start)
            assert cost["allocated"] < 19 * 2**30 and not cost["swap"]
            local.rename(ROOT)
    finally:
        camera.close()
    write(
        OUT,
        dict(
            inputs=inputs,
            bindings=signed,
            fit=fit,
            weights=card["weights"],
            files=files,
            setup_seconds=setup,
            cost=cost,
            **stats,
        ),
    )
    verify(sha(OUT))
    print("sealed", sha(OUT), stats, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
