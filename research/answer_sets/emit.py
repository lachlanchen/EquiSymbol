"""Deliver both complete sets of bilingual answers before any reference join."""

from collections import Counter
from dataclasses import asdict
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import torch

from equisymbol import set_reader as product
from research.reading_reflow import study as optics
from research.turn_memory import learning as previous

from . import learning as l, pictures as p, study as s
from .study import c

CAMERA = "8e00b76243dcf82e1acde10b897dd777b7306615910228188413741f3cf851be"


def files():
    return [
        *l.files(),
        s.R / "emit.py",
        s.R / "pictures.py",
        s.R / "train.py",
        previous.s.R / "learning.py",
        optics.R / "study.py",
        optics.path("region"),
        s.path("pictures"),
        s.path("preflight"),
        *(s.path(name) for name in s.ARMS),
        *(
            s.E / (name + ".py")
            for name in (
                "set_reader",
                "turn_reader",
                "page_reflow",
                "window_system",
                "phrase_execution",
                "page_flow",
            )
        ),
        "tests/test_set_reader.py",
    ]


def table(x, selection):
    # A length with total below the threshold cannot have a winning group.
    # Store all 96 totals plus *every* cell, including zeros, at all visited lengths.
    totals = x.sum(axis=0, dtype=np.float64)
    selected = list(selection.inspected)
    columns = x[:, np.asarray(selected, dtype="i4") - 1]
    return totals.astype("<f8").tobytes() + columns.T.astype("<f8").tobytes()


def response(r, save):
    obs = r.observation
    cut = None
    if obs.photographed:
        a = obs.original
        cut = save(np.column_stack([a.boxes, a.choices]).astype("<i4").tobytes())
    items = []
    assert len(r.items) == len(r.mode.pooled)
    for piece, address in zip(r.items, r.mode.pooled, strict=True):
        original, display = piece.packets()
        assert (piece.left, piece.right) == (address.start, address.end)
        assert len(display.ink) == piece.right - piece.left == len(original.ink)
        items.append(
            dict(
                kind="quote",
                word=None,
                n=r.page,
                start=int(piece.left),
                stop=int(piece.right),
                boxes=None if piece.boxes is None else np.asarray(piece.boxes).tolist(),
                original=save(original.payload),
                display=save(display.payload),
                text=None if display.unidentified else "".join(display.characters),
                unreadable=len(display.unidentified),
                symbols=len(display.addresses),
                length=len(display.ink),
                probability=float(piece.probability),
            )
        )
    return dict(
        n=r.page,
        prompt=r.prompt,
        cut=cut,
        items=items,
        mode={**asdict(r.mode), "nearest_gap": float(r.mode.nearest_gap)},
        rates=save(table(r.proposal, r.mode)),
        timings=r.timings,
    )


def read(net, request, save):
    if request is None:
        return None, "unsupported", None
    t = perf_counter()
    try:
        result = net.ask(*request)
    except ValueError as err:
        return None, str(err), perf_counter() - t
    return response(result, save), None, perf_counter() - t


def describe(wall):
    if not wall:
        return {}
    return dict(
        sum=sum(wall),
        p50=float(np.median(wall)),
        p95=float(np.percentile(wall, 95)),
        maximum=max(wall),
    )


def inputs(pictures, first, pooled):
    book = s.read("pictures", pictures)
    assert book["verified"]
    fits = {k: s.read(k, h) for k, h in zip(s.ARMS, (first, pooled), strict=True)}
    assert fits["pooled"]["other"] == first
    assert all(
        v["verified"] and fits["first"]["pin"] == v["pin"] for v in fits.values()
    )
    assert fits["pooled"]["initial"] == fits["first"]["initial"]
    cfg = s.read("course", fits["first"]["course"])
    assert fits["pooled"]["course"] == fits["first"]["course"]
    pre = s.read("preflight", fits["first"]["pin"])
    assert cfg["verified"] and pre["verified"]
    camera = optics.read("region", CAMERA)
    optics.file(camera, "region.safetensors")
    return book, fits, camera["final"]


def packet(arm):
    return arm + "-replies.zip"


def listing(arm):
    return arm + "-responses.jsonl.gz"


def main(arm, pictures, first, pooled):
    assert arm in s.ARMS
    stage = "read-" + arm
    t, b = s.begin(stage, *files(), gpu=True)
    board = s.energy.energy()
    book, fits, camera = inputs(pictures, first, pooled)
    name = arm + ".safetensors"
    fit = fits[arm]
    data = list(s.rows(book, p.INDEX))
    paper = s.file(book, p.PAPER)
    assert len(data) == book["questions"]
    start = perf_counter()
    net = product.Reader.restore(
        s.file(fit, name),
        expected=fit["files"][name],
        joint=previous.RELEASE,
        camera=camera,
        device="cuda",
        graphs=True,
    )
    torch.cuda.synchronize()
    restore = perf_counter() - start
    logs = {}
    outputs = {}
    seen = set()

    def emit(f):
        with ZipFile(paper) as z, ZipFile(f, "w", allowZip64=True) as archive:

            def save(blob):
                k = c.digest(blob)
                if k not in seen:
                    seen.add(k)
                    archive.writestr(
                        ZipInfo(k), blob, compress_type=ZIP_DEFLATED, compresslevel=1
                    )
                return k

            def generate():
                times = {m: [] for m in p.VIEWS}
                counts = {m: Counter() for m in p.VIEWS}
                for item, a, q in p.pairs(data):
                    k = item["mode"]
                    req = p.material(z, a, q, k)
                    ans, err, elapsed = read(net, req, save)
                    count = counts[k]
                    count["records"] += 1
                    if req is not None:
                        times[k].append(elapsed)
                    if err is not None:
                        count["failure"] += 1
                        count["not_printable"] += int(req is None)
                    else:
                        assert ans is not None
                        count["items"] += len(ans["items"])
                        count["unreadable"] += sum(
                            int(x["text"] is None) for x in ans["items"]
                        )
                        count["refusals"] += int(not ans["items"])
                        count["successful"] += 1
                    if item["ordinal"] % 250 == 0:
                        print(
                            arm,
                            k,
                            item["ordinal"],
                            dict(count),
                            round(f.tell() / 1e6),
                            flush=True,
                        )
                    yield dict(
                        **item,
                        source=None if req is None else [c.digest(y) for y in req],
                        answer=ans,
                        error=err,
                        elapsed=elapsed,
                    )
                for k in p.VIEWS:
                    assert counts[k]["records"] == len(data)
                    assert len(times[k]) == book["eligible"][k]
                    logs[k] = dict(counts=dict(counts[k]), time=describe(times[k]))

            outputs[listing(arm)] = c.rows(s.W / listing(arm), generate())
            assert len(archive.infolist()) == len(seen)

    outputs[packet(arm)] = c.install(s.W / packet(arm), emit)
    size = sum((s.W / k).stat().st_size for k in outputs)
    used = sum(x.stat().st_size for x in s.W.rglob("*") if x.is_file())
    assert used < 18 << 30
    s.finish(
        stage,
        t,
        b,
        board=board,
        verified=True,
        arm=arm,
        pictures=pictures,
        first=first,
        pooled=pooled,
        weights=dict(model=fit["files"][name], joint=previous.RELEASE, camera=camera),
        files=outputs,
        bytes=size,
        study_bytes=used,
        logs=logs,
        packets=len(seen),
        restore=restore,
    )


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
