"""Cross both frozen questions with both chosen windows on the complete input view."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import cv2
import torch

from equisymbol import reading as api
from equisymbol.visual_dialogue import ink, reading
from research.follow_ink import machine as m
from research.visual_dialogue import responses
from . import study as s


def erase(page, box):
    if page.mode != "RGB":
        raise ValueError("Expected a three-channel input")
    result = page.copy()
    if box is not None:
        left, t, r, b = box
        if any(not isinstance(x, int) or isinstance(x, bool) for x in box) or not (
            0 <= left < r <= page.width and 0 <= t < b <= page.height
        ):
            raise ValueError("Invalid intervention")
        result.paste((255, 255, 255), (left, t, r, b))
    return result


def plan(page, pair, invoke):
    cache = {}
    views = []
    calls = []
    # Cache only equal RGB and equal question on this specific receipt.
    for arm in s.ARMS:
        for owner, initial in zip(s.KEYS, pair, strict=True):
            observation = initial["regions"][arm]
            box = observation["box"] if observation else None
            changed = erase(page, box)
            rgb = ink.visual_hash(changed)
            indices = []
            for q in s.KEYS:
                if (rgb, q) not in cache:
                    cache[rgb, q] = len(calls)
                    calls.append(invoke(changed, rgb, q))
                indices.append(cache[rgb, q])
            views.append(
                dict(arm=arm, owner=owner, box=box, visual=rgb, indices=indices)
            )
    return views, calls


def request(reader, store, seen, page, digest, q, grid):
    begin = m.now()
    with reader.model.lock:
        item = reader.camera.ingest(reading.png(page))
        if (
            item.picture().convert("RGB").tobytes() != page.tobytes()
            or item.picture().size != page.size
        ):
            raise ArithmeticError("Input changed on ingest")
        question = s.paper.QUESTIONS[q]
        stop = m.now()
        reply = reader.read(question, page=item, limit=s.paper.LIMIT)
        end = m.now()
    trace = reply.trail
    out = reply.turn.result.answer
    if (
        trace is None
        or trace.size != page.size
        or list(trace.grid) != grid
        or trace.rgb != digest
        or reply.turn.question.spelling() != question
        or trace.weights.shape != (len(out.feedback), grid[0] * grid[1])
    ):
        raise ValueError("Incorrect reader input or path")
    return dict(
        visual=trace.rgb,
        grid=trace.grid,
        question=q,
        prompt=s.c.digest(question),
        trace=trace.digest,
        scan_s=stop - begin,
        write_s=end - stop,
        limit=s.paper.LIMIT,
        **responses.archive(store, seen, out),
    )


def produce(reader, folder, a, b):
    items = []
    counts = Counter()
    seen = set()
    t = m.now()
    with ZipFile(folder / s.FILES[1], "x") as store:
        for i, page, pair in s.pages(a, b):
            grid = pair[0]["grid"]

            def answer(changed, rgb, q, g=grid):
                return request(reader, store, seen, changed, rgb, q, g)

            views, calls = plan(page, pair, answer)
            items.append(
                dict(
                    i=i,
                    source=pair[0]["source"],
                    visual=pair[0]["visual"],
                    views=views,
                    calls=calls,
                )
            )
            counts.update(
                pages=1,
                logical=8,
                physical=len(calls),
                decisions=sum(len(v["record"]["boundaries"]) for v in calls),
            )
            if (i + 1) % 10 == 0:
                print(
                    "pages",
                    i + 1,
                    "requests",
                    counts["physical"],
                    round(m.now() - t, 2),
                    flush=True,
                )
    counts.update(packets=len(seen))
    s.c.rows(folder / s.FILES[0], items)
    return dict(
        counts=counts,
        files={f: s.c.sha(folder / f) for f in s.FILES},
        wall_s=m.now() - t,
    )


def run(obs, original, release, protocol):
    tick = s.start("read", 20)
    if protocol != s.DESIGN or s.D.exists():
        raise ValueError("Expected a new registered run")
    model, a, b = s.bind(obs, original, release)
    pins = s.c.pins(
        [
            *s.sources(),
            s.ROOT / "read.py",
            s.f.R / "machine.py",
            "equisymbol/reading.py",
            *sorted(s.f.M.glob("*.py")),
            *model["bindings"],
        ]
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    s.W.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=s.W) as tmp:
        folder = Path(tmp) / "native"
        folder.mkdir()
        start = perf_counter()  # The reader acquires CUDA before the first synchronization.
        first = m.sample(0)
        with api.open_reader(model="page", device="0", replay=True) as reader:
            about = reader.model.about
            if any(about[k] != model["about"][k] for k in ("adapter", "parameters")):
                raise ValueError("Wrong model")
            loaded = m.sample(0)
            load_s = m.now() - start
            result = produce(reader, folder, a, b)
            last = m.sample(0)
            peak = torch.cuda.max_memory_allocated()
            if peak > 19 << 30:
                raise MemoryError("Allocation exceeds registered limit")
        s.c.verify(pins)
        folder.rename(s.D)
    s.save(
        "read",
        tick,
        pins,
        observer=obs,
        original=original,
        release=release,
        reader=about,
        meters=[first, loaded, last],
        load_s=load_s,
        peak=peak,
        total_j=m.consumed(first, last),
        inference_j=m.consumed(loaded, last),
        **result,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
