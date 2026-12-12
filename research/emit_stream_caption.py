"""Freeze all caption predictions before linking the two annotation cohorts."""

import argparse
from dataclasses import asdict
import time
import hashlib

import cv2
import torch

from radial.glyph_steady import SteadyCamera
from radial.stream_caption import cluster, CaptionReader
from radial.stream_column import Column
from radial.stream_page_series import column_like
from research.stream_roll import load
from research.train_stream_caption import verify, OUT, LOCAL, FIT, MODES, plates, read, write, sha
from research.stream_caption_pages import inputs, acquire
from research.emit_stream_routing import FREEZE as PAST, OUTPUT as OFFICIAL, PIXELS
from research.train_stream_routing import SUBJECT
from research.train_stream_column import expense, WEIGHTS, validated_fit

GUARD = "55e0f89e6fc9bd51fab171dc70747063da14f1cc9c58717600fa43c1939118e6"
DECISIONS = LOCAL / "decisions.json"
FREEZE = OUT / "freeze.json"
GROUPS = ("test", "new")


def versions(pin):
    meta = verify(pin)
    if (
        sha(PAST) != GUARD
        or sha(OFFICIAL) != read(PAST)["replies"]
        or sha(PIXELS) != read(PAST)["pixels"]
    ):
        raise ValueError("Previous book decisions missing")
    return meta, {str(f): sha(f) for f in (FIT, PAST, "research/emit_stream_caption.py")}


def crop_hash(plane, box):
    if box is None:
        return None
    return hashlib.sha256(plane.crop(box).convert("RGBA").tobytes()).hexdigest()


def generate(pin):
    if FREEZE.exists() or DECISIONS.exists():
        raise FileExistsError(FREEZE)
    t, c = time.perf_counter(), time.process_time()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    meta, links = versions(pin)
    nets = {k: CaptionReader.load(LOCAL / (k + ".safetensors"), meta[k]) for k in MODES}
    col = Column.load(load(SteadyCamera), WEIGHTS, validated_fit(SUBJECT)["model"])
    history = read(OFFICIAL)
    book = plates()
    result = {}
    for part in GROUPS:
        rows = []
        for r, old in zip(inputs(part), history[part], strict=True):
            original = acquire(r)
            page = book.read(original)
            assert (r["id"], r["png"], page.cells.fingerprint) == (old["id"], old["png"], old["reply"])
            assert page.active and page.vote.turns == 0 and page.plane.size == original.size
            assert column_like(page.items) == old["single"]
            indices = cluster(page.items)
            before = time.perf_counter()
            heads = col(page.cells.take(indices)) if indices else []
            elapsed = time.perf_counter() - before
            if old["single"]:
                assert [asdict(h) for h in heads] == old["readings"]["all"]
            start = time.perf_counter()
            records = nets["caption"](page)
            stamp = time.perf_counter() - start
            images = [dict(**asdict(x), rgba=crop_hash(original, x.box)) for x in records]
            rank = [meta["rank"].get(f"{len(indices)},{j}") for j in range(len(indices))]
            form = nets["form"](page)
            captions = [i.label for i in records]
            assert [x.index for x in form] == [x.index for x in records] == list(indices)
            rows.append(
                dict(
                    id=r["id"],
                    png=r["png"],
                    glyphs=page.cells.fingerprint,
                    indices=indices,
                    names=[asdict(x) for x in heads],
                    captions=images,
                    shapes=[asdict(x) for x in form],
                    arms=dict(
                        caption=captions,
                        shift=captions[1:] + captions[:1],
                        rank=rank,
                        form=[x.label for x in form],
                    ),
                    seconds=stamp,
                    subject_seconds=elapsed,
                )
            )
        result[part] = rows
        print(part, len(rows), round(time.perf_counter() - t, 3))
    write(DECISIONS, result)
    write(
        FREEZE,
        dict(
            fit=pin,
            bindings=links,
            base=GUARD,
            decisions=sha(DECISIONS),
            outputs={part: len(rows) for part, rows in result.items()},
            cost=expense(t, c),
        ),
    )
    print("sealed", sha(FREEZE))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pin")
    generate(p.parse_args().pin)
