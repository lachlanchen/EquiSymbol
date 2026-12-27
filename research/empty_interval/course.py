"""Compile photography and a deterministic reservoir of answerable older photographs."""

import sys
from collections import Counter, defaultdict
from time import perf_counter
import numpy as np
import torch
from equisymbol.ink_span import camera, eye
from research.ink_span import weights
from research.whole_intervals import course as original
from . import study as n
from .study import w, s, c

STORE = n.W / "optics"


def rank_of(row):
    return c.digest(f"empty-interval-replay/{row['question']}/{row['view']}")


def replay(file, base, earlier, records, labels, absent, links, total):
    lookup = list(c.consume(base / "pages.gz", earlier["files"]["pages.gz"]))
    hashes = [rank_of(v) for v in lookup]
    assert len(set(hashes)) == len(lookup) == earlier["views"] >= len(records) > 0
    order = sorted(range(len(lookup)), key=hashes.__getitem__)[: len(records)]
    with np.load(base / "addresses.npz", allow_pickle=False) as d:
        book, events = d["views"], d["gold"]
    with (base / "queries.bin").open("rb") as src:
        for ix in order:
            item = lookup[ix]
            i, view, offset, q, p, start, end = map(int, book[ix])
            assert (i, view) == (item["i"], item["view"])
            labels.append([tuple(map(int, t)) for t in events[ix] if t[0] >= 0])
            assert (start, end) in labels[-1]
            absent.append(False)
            records.append([-1 - i, view, total[0], q, p, start, end])
            links.append(dict(**item, replay_index=ix))
            src.seek(offset * eye.DIM * 2)
            length = (p + q) * eye.DIM * 2
            data = src.read(length)
            assert len(data) == length and file.write(data) == length
            total[0] += p + q


@torch.inference_mode()
def main(pin, previous):
    t, b = n.begin(
        "course",
        n.path("roster"),
        n.R / "course.py",
        n.R / "reserve.py",
        w.path("course"),
        w.R / "course.py",
        w.R / "reserve.py",
        s.R / "course.py",
        s.R / "weights.py",
        s.R / "sheets.py",
        s.S / "eye.py",
        s.S / "camera.py",
        s.EYE,
        s.file("scan"),
        "research/twin_print/draw.py",
        "equisymbol/visual_dialogue/ink.py",
        "research/train_stream_corpus.py",
        "research/named_drawings/study.py",
        gpu=True,
    )
    meta = n.read("roster", pin)
    assert meta["qualified"]
    earlier = w.read("course", previous)
    assert meta["whole_roster"] == earlier["roster"] and earlier["scan"] == w.OPTICS
    base = original.STORE
    for k, h in earlier["files"].items():
        c.check(base / k, h)
    scan = s.load("scan", w.OPTICS)
    inputs = list(c.consume(n.TRAIN, meta["files"][n.TRAIN.name]))
    assert len(inputs) == meta["counts"]["train"]["requests"]
    b.update(s.fonts())
    STORE.mkdir(mode=0o700)
    start = s.energy()
    net = weights.optical(scan).cuda()
    net.eye.trunk.to(memory_format=torch.channels_last)
    counts = defaultdict(Counter)
    records, labels, absent, links = [], [], [], []
    elapsed = perf_counter()
    total = [0]

    def write(file):
        pending = []

        def flush():
            if not pending:
                return
            raw = np.concatenate([x[0] for x in pending])
            X = torch.from_numpy(raw).cuda()
            box, query = net.eye(X)
            where = np.concatenate([x[1] for x in pending])
            r, z = torch.from_numpy(where.T.copy()).cuda()
            assert query.shape[1:] == (256, eye.DIM)
            out = query[r, z].half().contiguous().cpu().numpy()
            assert np.isfinite(out).all()
            file.write(out.astype("<f2", copy=False).tobytes())
            pending.clear()

        for i, v, page, dig, sites, record, match, extra, donor in original.samples(
            inputs, counts
        ):
            x = camera.line_array(page)
            if pending and sum(len(v[0]) for v in pending) + len(x) > 96:
                flush()
            first = sum(len(v[0]) for v in pending)
            pos = np.asarray(sites, dtype=np.int64) + np.asarray([first, 0])
            pending.append((x, pos))
            records.append([i, v, total[0], *record])
            is_empty = inputs[i]["absent"]
            labels.append([] if is_empty else match)
            absent.append(is_empty)
            assert not extra and donor is None
            links.append(
                dict(i=i, view=v, source=dig, question=inputs[i]["id"], donor=donor)
            )
            total[0] += len(sites)
            if len(records) % 2000 == 0:
                print(
                    "pages",
                    len(records),
                    "marks",
                    total[0],
                    "sec",
                    round(perf_counter() - elapsed, 2),
                    flush=True,
                )
        flush()
        assert len(records) == 2 * sum(v["admitted"] for v in counts.values())
        assert len({z["question"] for z in links}) * 2 == len(records)
        replay(file, base, earlier, records, labels, absent, links, total)

    files = {"queries.bin": c.install(STORE / "queries.bin", write)}
    assert (STORE / "queries.bin").stat().st_size == total[0] * eye.DIM * 2
    arrays = dict(
        views=np.asarray(records, np.int64),
        gold=original.dense(labels),
        empty=np.asarray(absent, np.bool_),
    )
    assert len(records) == 2 * sum(v["pages"] for v in counts.values())
    assert len(counts) == 2 and all(v["admitted"] > 0 for v in counts.values())
    files["addresses.npz"] = c.install(
        STORE / "addresses.npz", lambda f: np.savez(f, **arrays)
    )
    files["pages.gz"] = c.rows(STORE / "pages.gz", links)
    with np.load(STORE / "addresses.npz", allow_pickle=False) as out:
        assert all(np.array_equal(v, out[k]) for k, v in arrays.items())
    assert list(c.consume(STORE / "pages.gz", files["pages.gz"])) == links
    print("optics", len(records), total[0], dict(counts), flush=True)
    n.emit(
        "course",
        t,
        b,
        roster=pin,
        previous=previous,
        negative_photos=sum(absent),
        replay_photos=len(records) // 2,
        scan=w.OPTICS,
        files=files,
        device=s.measure(start),
        counts=dict(counts),
        views=len(records),
        positions=total[0],
        dtype="float16",
        bytes=sum((STORE / k).stat().st_size for k in files),
        sizes={k: list(z.shape) for k, z in arrays.items()},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
