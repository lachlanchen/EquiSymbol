"""Restore the page head alone and as part of the shared visual model."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time
import resource
import zipfile

import cv2
import torch
from radial.stream_illustrator import Illustrator, PREVIEW, CAMERA
from radial.stream_exchange import loads, dumps
from radial.stream_folio import png, Folio
from radial.stream_unified import Model
from research.seal_stream_whole import queries, NEW, PANELS
from research.stream_whole_sources import selected, acquire, sha, read, write, D, P
from research.emit_stream_whole import LOG, FREEZE, PIXELS, picture

RELEASE = "7c9910cf33c663d23e999049f7bd2a43971fadba2688835f7fbc4e3d22a2522d"
BOOK = "0bfb7d623e34e3b7bb68b18048b07b14e321a9768962b8f86b92ac9c22f3ad9d"
DEST = P / "illustrator.json"


def docs():
    if not __debug__ or sha(FREEZE) != RELEASE or sha(P / "result.json") != BOOK:
        raise ValueError("Supply the original closure")
    r = read(FREEZE)
    for path, k in r["files"].items():
        assert sha(D / path) == k
    return {
        str(p): sha(p)
        for p in [
            FREEZE,
            P / "result.json",
            Path(__file__).relative_to(Path.cwd()),
            "radial/stream_illustrator.py",
            "radial/stream_exchange.py",
            "radial/stream_tape.py",
            "radial/stream_book_camera.py",
            "radial/stream_unified.py",
            "radial/stream_answers.py",
            "radial/stream_drawing.py",
        ]
    }


def clock():
    return time.perf_counter()


def check(what, tgt, assets):
    if what.result is None:
        assert tgt["status"] in ("unavailable", "unresolved", "empty")
        assert what.status in ("no_column", "unresolved")
    else:
        r = json.loads(json.dumps(what.result.receipt()))
        assert tgt["status"] == "ok"
        assert r == {k: tgt[k] for k in r}
        assert what.receipt()["wire"] == tgt["wire"]
        assert what.projection == "\ufffc" * r["count"]
        for g, i in zip(what.visual.cells, tgt["indices"], strict=True):
            box = what.page.folio.cells[i].box
            assert g.rgba == what.page.plane.crop(box).convert("RGBA").tobytes()
            assert png(g.original()) == assets.read(g.digest + ".png")


def fresh(scan, question, how, name, target, camera):
    with tempfile.TemporaryDirectory() as path:
        folder = Path(path)
        dest = folder / "output"
        page = folder / "page.png"
        page.write_bytes(png(scan))
        method = ["--ask", question["question"]]
        if how == "photo":
            ask = folder / "ask.png"
            ask.write_bytes(png(picture(question["question"], question["language"])))
            method = ["--question-image", str(ask)]
        start = clock()
        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "radial.stream_illustrator",
                str(page),
                "--out",
                str(dest),
                "--head",
                name,
                *method,
            ],
            check=True,
            capture_output=True,
        )
        wall = clock() - start
        out = read(dest / "answer.json")
        assert json.loads(r.stdout)["status"] == out["status"]
        assert out["selection"] == {k: target[k] for k in out["selection"]}
        for f, h in out["files"].items():
            assert sha(dest / f) == h
        tape = loads((dest / "answer.eqg").read_bytes(), camera)
        full = camera.read(tape).cells
        if len(full):
            assert Folio.read((dest / "answer.png").read_bytes()) == full
        assert full.fingerprint == target["image"]
        return dict(
            mode=name,
            how=how,
            seconds=wall,
            n=len(full),
            wire=len(tape.words),
            eqg=(dest / "answer.eqg").stat().st_size,
        )


def verify():
    before = docs()
    if DEST.exists():
        raise FileExistsError(DEST)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    t0 = clock()
    basic = Illustrator.load()
    stop = clock()
    other = Illustrator.load(head="search")
    samples = defaultdict(list)
    counts = Counter()
    held = selected(NEW)
    with zipfile.ZipFile(PIXELS) as assets, gzip.open(LOG, "rt") as log:
        for i, (page, row) in enumerate(zip(held, log, strict=True)):
            observed = json.loads(row)
            assert page["id"] == observed["id"]
            img = acquire(page)
            t = clock()
            one = basic.bind(img)
            samples["bind"].append(clock() - t)
            two = other.bind(one.page if one.page is not None else img)
            counts["pages"] += 1
            if one.memory is not None:
                m = one.memory
                assert m.indices == two.memory.indices and torch.equal(m.raw, two.memory.raw)
                s = one.ask(
                    queries(i, "fresh")[0]["question"], edit=lambda z: z * 0 + m.keys.code(2) * 100
                )
                assert s.result.indices == (m.indices[0],)
                counts["edited_field"] += 1
            for part in PANELS:
                for q, expected in zip(queries(i, part), observed["responses"][part], strict=True):
                    assert q["prompt"] == expected["prompt"]
                    for label, head, value in (
                        ("full", one, q["question"]),
                        ("search", two, q["question"]),
                        ("full_photo", one, picture(q["question"], q["language"])),
                    ):
                        t = clock()
                        ans = head.ask(value)
                        samples[label].append(clock() - t)
                        target = expected["outputs"][label]
                        check(ans, target, assets)
                        counts[label] += 1
                        counts[ans.status] += 1
                        data = dumps(ans.tape)
                        samples["file"].append(len(data))
                        assert head.reader.joint.read(loads(data, head.reader.joint)).cells == ans.visual
                        counts["cells"] += len(ans.visual)
            if (i + 1) % 8 == 0:
                print(i + 1, counts, round(clock() - t0, 3))
    assert counts["full"] == counts["search"] == counts["full_photo"] == 2816
    inspect = []
    with gzip.open(LOG, "rt") as log:
        row = json.loads(next(log))
    scan = acquire(held[0])
    target = row["responses"]["fresh"][0]["outputs"]
    prompt = queries(0, "fresh")[0]
    for name, method in (("full", "typed"), ("full", "photo"), ("search", "typed")):
        inspect.append(
            fresh(
                scan,
                prompt,
                method,
                name,
                target["full_photo" if method == "photo" else name],
                basic.joint,
            )
        )
    agent, _ = Model.load(PREVIEW, expected=CAMERA, books=True, with_shelf=False)
    try:
        extension = Illustrator.attach(agent)
        received = agent.see(scan, prompt["question"])
        answer = extension(received.seen, received.query.folio.strip_labels())
        assert extension.books is agent.books and extension.joint is agent.joint
        with zipfile.ZipFile(PIXELS) as assets:
            check(answer, target["full"], assets)
        for other_value in (
            answer.tape,
            loads(dumps(answer.tape), agent.joint),
            answer.visual.framed(),
            answer.visual,
        ):
            back = agent.see(other_value).seen
            assert back.folio.strip_labels() == answer.visual.strip_labels()
    finally:
        agent.close()
    assert before == docs()
    write(
        DEST,
        dict(
            bindings=before,
            counts=dict(counts),
            standalone_load_seconds=stop - t0,
            medians={k: median(v) for k, v in samples.items()},
            fresh=inspect,
            shared=dict(direct=True, returned=4),
            seconds=clock() - t0,
            cpu=time.process_time(),
            peak_kib=resource.getrusage(0).ru_maxrss,
        ),
    )
    print(sha(DEST))


if __name__ == "__main__":
    verify()
