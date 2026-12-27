"""Compile measured retinal vectors for supervised, ambiguity-aware quotation."""

from collections import defaultdict, Counter
from time import perf_counter
import sys
import numpy as np
import torch
from equisymbol.ink_span import camera, eye
from equisymbol.visual_dialogue import ink
from research.ink_span import weights, sheets, course
from . import study as w, reserve
from .study import c, s

STORE = w.W / "optics"


def locations(chars, word):
    spelling = "".join(word.split())
    if not spelling:
        return []
    here = chars.find(spelling)
    found = []
    while here >= 0:
        found.append((here, here + len(spelling) - 1))
        here = chars.find(spelling, here + 1)
    return found


def events(row, chars, family):
    match = locations(chars, row["primary"]["text"])
    assert match
    p = family.index(row)
    for candidate in family[p + 1 :] + family[:p]:
        if set(row["accepted"]).isdisjoint(candidate["accepted"]):
            other = locations(chars, candidate["primary"]["text"])
            if other and set(match).isdisjoint(other):
                return match, other, candidate["id"]
    return match, [], None


def samples(allrows, counts):
    family = defaultdict(list)
    for row in allrows:
        family[row["p"]].append(row)
    for index, row in enumerate(allrows):
        d = counts[row["source"]]
        d["inputs"] += 1
        compiled = []
        failure = None
        a = row["primary"]
        for v in row["views"]:
            try:
                page, units = sheets.form(row["p"], row["q"], s.STYLES[v])
            except (ValueError, IndexError, OSError):
                failure = "unprintable"
                break
            dig = ink.visual_hash(page)
            if row["photo"]:
                assert row["photo"][v] == dig
            parts, why = course.supervision(units, a["left"], a["right"])
            if why:
                failure = why
                break
            chosen, sites, record = parts
            chars = "".join(m.ch for m in chosen if m.role == 1)
            gold, other, donor = events(row, chars, family[row["p"]])
            assert record[2:] in gold
            compiled.append((index, v, page, dig, sites, record, gold, other, donor))
        if failure:
            d[failure] += 1
            continue
        assert compiled
        d["admitted"] += 1
        for item in compiled:
            d["pages"] += 1
            d["multiple"] += int(len(item[6]) > 1)
            d["competition"] += bool(item[7])
            yield item


def dense(rows):
    a = np.full((len(rows), max(1, max(map(len, rows))), 2), -1, np.int16)
    for i, r in enumerate(rows):
        if r:
            a[i, : len(r)] = r
    return a


@torch.inference_mode()
def main(pin):
    t, b = w.begin(
        "course",
        w.path("roster"),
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
    meta = w.read("roster", pin)
    scan = s.load("scan", w.OPTICS)
    inputs = list(c.consume(reserve.FILE, meta["files"][reserve.FILE.name]))
    assert len(inputs) == meta["count"]
    b.update(s.fonts())
    STORE.mkdir(mode=0o700)
    start = s.energy()
    net = weights.optical(scan).cuda()
    net.eye.trunk.to(memory_format=torch.channels_last)
    counts = defaultdict(Counter)
    records, labels, others, links = [], [], [], []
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

        for i, v, page, dig, sites, record, match, extra, donor in samples(
            inputs, counts
        ):
            x = camera.line_array(page)
            if pending and sum(len(v[0]) for v in pending) + len(x) > 96:
                flush()
            first = sum(len(v[0]) for v in pending)
            pos = np.asarray(sites, dtype=np.int64) + np.asarray([first, 0])
            pending.append((x, pos))
            records.append([i, v, total[0], *record])
            labels.append(match)
            others.append(extra)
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

    files = {"queries.bin": c.install(STORE / "queries.bin", write)}
    assert (STORE / "queries.bin").stat().st_size == total[0] * eye.DIM * 2
    arrays = dict(
        views=np.asarray(records, np.int64), gold=dense(labels), other=dense(others)
    )
    assert len(records) == sum(v["pages"] for v in counts.values())
    assert len(counts) == 5 and all(v["admitted"] > 0 for v in counts.values())
    files["addresses.npz"] = c.install(
        STORE / "addresses.npz", lambda f: np.savez(f, **arrays)
    )
    files["pages.gz"] = c.rows(STORE / "pages.gz", links)
    with np.load(STORE / "addresses.npz", allow_pickle=False) as out:
        assert all(np.array_equal(v, out[k]) for k, v in arrays.items())
    assert list(c.consume(STORE / "pages.gz", files["pages.gz"])) == links
    print("optics", len(records), total[0], dict(counts), flush=True)
    w.emit(
        "course",
        t,
        b,
        roster=pin,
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
