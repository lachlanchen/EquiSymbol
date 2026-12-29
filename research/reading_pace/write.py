"""Three independent compressed-image calls per method and question."""

from collections import Counter
from io import BytesIO
from time import perf_counter
from zipfile import ZipFile
import sys

import torch

from equisymbol import leaf, printed_answer, reading_pace
from research.reading_refocus import write as stock
from research.press_test import native
from . import study as s
from .study import c

CODE = [
    "equisymbol/" + name
    for name in (
        "reading_pace.py",
        "reading_pace.cpp",
        "rapid_reading.cpp",
        "rapid_reading.py",
        "late_cuts.py",
        "parallel_ink.py",
    )
]
CODE.extend(
    [
        *native.CODE,
        *stock.SOURCE,
        s.refocus.R / "write.py",
        s.refocus.R / "focus.py",
        s.cmrc.s.R / "native.py",
    ]
)


def queue(weights):
    for lap in range(s.REPEAT):
        for ix in range(96):
            for j in (0, 1):
                for k, form in enumerate(s.FORMS):
                    pos = 6 * ix + 3 * j + k
                    for z, arm in enumerate(weights):
                        shift = (lap + pos + z) % 2
                        for method in s.PATHS[:: 1 - 2 * shift]:
                            yield lap, ix, j, form, arm, method


def issue(method, desk, fast, raw, ask):
    return (
        fast.read(raw, ask)
        if method == "overlap"
        else (printed_answer.extract(desk, raw, ask), False)
    )


def observe(archive, header, ask, desk, fast):
    torch.cuda.synchronize()
    tic = perf_counter()
    raw = s.cmrc.s.take(archive, header["media"])
    supplied = perf_counter()
    try:
        rec, active = issue(header["method"], desk, fast, raw, ask)
    except ValueError as exc:
        torch.cuda.synchronize()
        return dict(
            header,
            status="reject",
            stop="reject",
            complete=False,
            source=[],
            boxes=[],
            interval=None,
            answer_boxes=[],
            question_boxes=[],
            score=None,
            text=None,
            accelerated=False,
            model=None,
            delivery=None,
            frame=supplied - tic,
            seconds=perf_counter() - supplied,
            error=str(exc),
            hashes={},
        ), {}
    torch.cuda.synchronize()
    done = perf_counter()
    response = rec.answer
    files = {}
    if response.status == "complete":
        files = {"answer.png": response.png, "answer.eqg": response.eqg}
    frame = rec.frame + (supplied - tic)
    return dict(
        header,
        seconds=(done - tic) - frame,
        frame=frame,
        model=rec.model,
        delivery=rec.delivery,
        status=response.status,
        stop=response.status,
        complete=bool(files),
        text=None,
        score=response.score,
        interval=response.span,
        auto=rec.adaptive,
        accelerated=active,
        boxes=rec.boxes,
        source=response.passage,
        question_boxes=response.question,
        answer_boxes=response.places or [],
        hashes={k: c.digest(v) for k, v in files.items()},
    ), files


def collect(desk, fast, arms, data, pages):
    calls = []
    stored = set()
    counts = Counter()

    def generate(handle):
        # The service receives bytes. Keep physical file I/O out of both timings.
        photo = BytesIO(s.cmrc.s.checked(data, "media.zip").read_bytes())
        with ZipFile(photo) as src, ZipFile(handle, "w") as out:
            for lap, i, j, form, arm, method in queue(arms):
                if calls and len(calls) % (48 * len(arms) * 2) == 0:
                    print(lap, i, len(calls), flush=True)
                row = pages[i]
                req = row["questions"][j]
                desk.reader.model.optical.eye = arms[arm]
                header = dict(
                    stock.address(row, req, arm, form), method=method, lap=lap
                )
                r, assets = observe(src, header, req["q"], desk, fast)
                counts[(method, r["status"])] += 1
                native.emit(calls, out, stored, r, assets)

    files = {
        "answers.zip": c.install(s.W / "answers.zip", generate),
        "replies.gz": c.rows(s.W / "replies.gz", calls),
    }
    assert len(calls) == s.REPEAT * 192 * 3 * len(arms) * 2
    return dict(
        calls=len(calls),
        entries=len(stored),
        files=files,
        summary={
            m: {st: n for (k, st), n in counts.items() if k == m} for m in s.PATHS
        },
    )


def restore(meta):
    s.refocus.sources()
    tic = perf_counter()
    desk = leaf.restore("cuda", study=True)
    variants = {}
    if "focus1" in meta["weights"]:
        v = s.refocus.read("review", meta["focus"])
        seal = s.refocus.read("seal", s.refocus.read("result", v["result"])["seal"])
        pin = s.refocus.read("write", seal["write"])["models"]["focus1"]
        variants["focus1"] = s.refocus.read("focus1", pin)
    eyes = stock.cameras(desk, variants)
    assert list(eyes) == meta["weights"]
    torch.cuda.synchronize()
    standard = perf_counter()
    fast = reading_pace.Camera(desk)
    torch.cuda.synchronize()
    initialized = perf_counter()
    dummy = leaf.png(leaf.surface("请到二楼的大厅登记。", True).picture)
    for eye in eyes.values():
        desk.reader.model.optical.eye = eye
        for method in s.PATHS:
            warmed, active = issue(method, desk, fast, dummy, "大厅在几楼？")
            assert warmed.answer.status == "complete" and active == (
                method == "overlap"
            )
    torch.cuda.synchronize()
    return (
        desk,
        fast,
        eyes,
        dict(
            models=standard - tic,
            overlap=initialized - standard,
            warm=perf_counter() - initialized,
        ),
    )


@torch.inference_mode()
def main(review, focus):
    tic, b = s.begin("write", s.R / "write.py", *CODE, gpu=True)
    meta = s.admit(review, focus)
    assert not torch.cuda.is_initialized()
    stock.f.setup(s.SEED)
    start = s.refocus.old.energy()
    desk, fast, eyes, setup = restore(meta)
    with s.cmrc.edition() as q:
        data, pages = q.inputs(s.PRIOR)
        results = collect(desk, fast, eyes, data, pages)
    board = s.refocus.board(start)
    fingerprint = {k: stock.f.fingerprint(v) for k, v in eyes.items()}
    s.publish(
        "write",
        tic,
        b,
        **results,
        meta=meta,
        fingerprints=fingerprint,
        release=desk.stamp,
        board=board,
        setup=setup,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
