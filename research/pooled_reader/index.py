"""Align each original training cell to the piece carrying its final byte.

No rendering, model inference or development requests. Only the questions and
articles are written in the teacher's vocabulary. The files stay on this host.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from radial.stream_codec import StreamCodec
from radial.stream_actions import Alphabet
from radial.stream_visual_slots import ASSETS, REV, PIN
from research import enroll_stream_parallel as pairs
from research import prepare_stream_parallel as older
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from research.train_ilm_prediction import COURSE

PUBLIC = Path("evidence/stream-v1/pooled-reader")
PRIVATE = Path(".local/stream-v1/pooled-reader")
PROTOCOL = "b99471458e6f0727d2d4319d4bd191b675a58e727240f82f0b063d5521b2ec47"
SCHEDULE = "28fa04b26a6ad2345bcd5f046d276c1900c61b6ae5b2f0236564f483473f4609"
OLD = "882d47b869e65b3fea0b9deae3461406b47b6d1a2e960ab779af89516c462f33"
REPORT = PUBLIC / "alignment.json"
DIRECTORY = PRIVATE / "alignment"
FILE = ("rows", "pieces", "endings")
DTYPE = np.dtype(
    [(k, "<u4") for k in ("group", "row", "base", "length", "first", "total", "question", "nq", "np")]
)
CODES = (
    "research/pooled_reader/index.py",
    "radial/stream_actions.py",
    "radial/stream_codec.py",
    "radial/stream_visual_slots.py",
    "research/prepare_stream_pointer.py",
    "research/prepare_stream_visual_selection.py",
    "research/stream_mixed_material.py",
    "research/prepare_stream_parallel.py",
    "research/enroll_stream_parallel.py",
    "research/stream_legend.py",
    "research/stream_exam_kit.py",
)


def bindings():
    if not __debug__ or sha(PUBLIC / "protocol.md") != PROTOCOL or sha(ASSETS) != PIN:
        raise ValueError("Changed reader or teacher protocol")
    raw = pairs.raw("drcd/DRCD_training.json")
    if sha(raw) != pairs.PINS["drcd/DRCD_training.json"] or sha(older.REPORT) != SCHEDULE:
        raise ValueError("Changed train collection or schedule")
    if sha(pairs.PUBLIC / "jobs.json") != COURSE:
        raise ValueError("Unregistered visual curriculum")
    if sha(pairs.REPORT) != older.MATERIAL or sha(pairs.old.SOURCE) != OLD:
        raise ValueError("Changed input roster")
    return dict(
        protocol=PROTOCOL,
        scripts={f: sha(f) for f in CODES},
        qwen_revision=REV,
        qwen_manifest=PIN,
        english=OLD,
        chinese=older.MATERIAL,
        drcd=sha(raw),
        course=COURSE,
        schedule=SCHEDULE,
    )


class Typed:
    def __init__(self):
        src = pairs.old.prior
        self.codec = StreamCodec.load(src.ASSETS / "bytes.json")
        self.index = np.memmap(src.FOLDER / "index", src.DT, "r")
        self.words = np.memmap(src.FOLDER / "tokens", "<u2", "r")

    def source(self, row):
        src = pairs.old.prior
        tag = int(row["old"])
        a, b = self.index[tag - 1], self.index[tag]
        assert not a["turn"] and b["turn"] == 1 and not a["view"] and b["view"] == 1
        assert all(a[k] == b[k] for k in ("source", "row", "q", "n", "task"))
        assert row["task"] == a["task"] and row["question"] == int(a["q"])
        at = int(a["tokens"])
        ids = self.words[at : at + int(a["m"])].tolist()
        q = src.prior.content(src.USER, ids, self.codec)
        p = src.prior.content(src.PICTURE, ids, self.codec)
        assert len(q) == row["question"] and len(p) == row["page"]
        return q, p


def original():
    """Reconstruct stored order by input identity without selecting on an answer."""
    pairs.old.signed(OLD)
    older.verify(SCHEDULE)
    doc = pairs.closed(older.MATERIAL)
    index, keys = pairs.old.rows()
    book = Typed()
    chinese = {}
    for j, row in enumerate(index):
        assert j == row["example"]
        q, p = book.source(row)
        if row["task"] == 0:
            yield 0, j, q, p
        else:
            chinese[pairs.digest(f"cmrc/{j}")] = q, p
    source = read(pairs.raw("drcd/DRCD_training.json"))
    for _, page in pairs.named(source["data"]):
        for item in page["qas"]:
            k = pairs.digest("drcd/" + item["id"])
            assert k not in chinese
            chinese[k] = item["question"], page["context"]
    indexed = np.fromfile(older.STORE / "roster", older.INDEX)
    physical = np.memmap(older.STORE / "index", "<u2", "r")
    for j, r in enumerate(pairs.rows(doc, "training")):
        q, p = chinese.pop(r["uid"])
        assert pairs.digest(q) == r["prompt"] and pairs.digest(p) == r["passage"]
        assert len(q) == len(r["question"]) and len(p) == len(r["original"]) == len(r["alternate"])
        group = dict(cmrc=1, drcd=2)[r["corpus"]]
        for h, key in enumerate(("original", "alternate")):
            saved = indexed[2 * j + h]
            start = int(saved["keys"])
            assert saved["task"] == group and saved["example"] == 2 * j + h
            assert int(saved["question"]) == len(q) and int(saved["page"]) == len(p)
            assert np.array_equal(physical[start : start + len(q) + len(p)], r["question"] + r[key])
        yield group, j, q, p


def align(text, codec):
    """Partition cumulative scalar byte ends with the cumulative piece ends."""
    if not text:
        raise ValueError("Empty source field")
    pieces = codec.encode(text)
    sizes = np.fromiter((len(codec.words[i]) for i in pieces), "<u4", len(pieces))
    ends = sizes.cumsum()
    letters = np.frombuffer(text.encode("utf-32le"), dtype="<u4")
    widths = 1 + (letters >= 128).astype("<u4") + (letters >= 2048) + (letters >= 65536)
    positions = widths.cumsum()
    ix = np.searchsorted(ends, positions, side="left")
    assert int(ends[-1]) == len(text.encode("utf-8")) == int(positions[-1]) and ix[-1] == len(pieces) - 1
    assert np.all(ends[ix] >= positions)
    assert np.all(ends[ix] - sizes[ix] < positions)
    return pieces, ix.astype("<u4")


def index(destination, inputs, codec):
    separator = codec.encode("\n")
    assert len(separator) == 1
    total = base = 0
    history = hashlib.sha256()
    rows = []
    counts = {group: Counter() for group in range(3)}
    longest = 0
    with (destination / "pieces").open("xb") as ids, (destination / "endings").open("xb") as cells:
        for group, j, q, p in inputs:
            left, a = align(q, codec)
            right, b = align(p, codec)
            pieces = left + separator + right
            glyphs = len(q) + len(p)
            width = len(pieces)
            ends = np.concatenate((a, b + len(left) + 1)) + base
            assert (
                2 <= glyphs <= 960
                and len(ends) == glyphs
                and ends[0] >= base
                and ends[-1] + 1 == base + width
            )
            assert min(pieces) >= 0 and max(pieces) < 151643 and base + width < 2**32
            assert not np.any(ends == base + len(left))
            longest = max(longest, width)
            records = np.asarray(
                [group, j, base, width, total, glyphs, len(q), len(left), len(right)], dtype="<u4"
            )
            history.update(records.tobytes())
            for s in (q, p):
                history.update(hashlib.sha256(s.encode("utf8")).digest())
            rows.append(records)
            ids.write(np.asarray(pieces, dtype="<u4").tobytes())
            cells.write(ends.astype("<u4", copy=False).tobytes())
            counts[group].update(
                requests=1,
                scalars=glyphs,
                question=len(q),
                pieces=width,
                shared=int(np.count_nonzero(ends[1:] == ends[:-1])),
                multiple=int(
                    np.count_nonzero(np.diff(a.astype("i8"), prepend=-1) > 1)
                    + np.count_nonzero(np.diff(b.astype("i8"), prepend=-1) > 1)
                ),
            )
            base += width
            total += glyphs
            if len(rows) % 20000 == 0:
                print("mapped", len(rows), total, base, flush=True)
    records = np.stack(rows)
    records.tofile(destination / "rows")
    return dict(
        requests=len(records),
        scalars=total,
        pieces=base,
        max_pieces=longest,
        collections={k: dict(counts[j]) for j, k in enumerate(("squad", "cmrc", "drcd_train"))},
        original_sha256=history.hexdigest(),
        separator=separator[0],
    )


def check(report):
    if [x["requests"] for x in report["collections"].values()] != [57820, 9608, 20538]:
        raise ValueError("Incorrect cohort")
    x = np.fromfile(DIRECTORY / "rows", DTYPE)
    assert len(x) == report["requests"] == 87966
    raw = pairs.old.rows()[0]
    raw = raw[raw["task"] == 0]
    assert np.array_equal(x["row"][:57820], raw["example"])
    assert np.array_equal(x["question"][:57820], raw["question"])
    assert np.array_equal(x["total"][:57820], raw["question"] + raw["page"])
    chinese = np.fromfile(older.STORE / "roster", older.INDEX)[::2]
    assert np.array_equal(x["question"][57820:], chinese["question"])
    assert np.array_equal(x["total"][57820:], chinese["question"] + chinese["page"])
    assert np.array_equal(x["row"][57820:], np.arange(30146))
    assert np.array_equal(x["base"], np.cumsum(x["length"]) - x["length"])
    assert np.array_equal(x["first"], np.cumsum(x["total"]) - x["total"])
    assert x["length"].sum() == report["pieces"] and x["total"].sum() == report["scalars"]
    assert (x["length"] == x["nq"] + x["np"] + 1).all() and x["length"].max() == report["max_pieces"]
    ids = np.memmap(DIRECTORY / "pieces", "<u4", "r")
    assert len(ids) == report["pieces"] and (ids[x["base"] + x["nq"]] == report["separator"]).all()
    assert (DIRECTORY / "endings").stat().st_size == 4 * report["scalars"]
    return x


def certify(pin):
    if not pin or sha(REPORT) != pin:
        raise ValueError("Need the external alignment hash")
    r = read(REPORT)
    assert r["bindings"] == bindings() and r["files"] == {k: sha(DIRECTORY / k) for k in FILE}
    return r, check(r)


def main(pin):
    start = perf_counter()
    root = cpu()
    if pin != PROTOCOL or REPORT.exists() or DIRECTORY.exists():
        raise ValueError("Need a fresh private index and the public registration")
    b = bindings()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    alphabet = Alphabet.qwen(None)
    DIRECTORY.mkdir(parents=True, exist_ok=False)
    record = index(DIRECTORY, original(), alphabet)
    check(record)
    files = {k: sha(DIRECTORY / k) for k in FILE}
    cost = receipt(root, start)
    assert not cost["swap_bytes"]
    write(REPORT, dict(bindings=b, **record, files=files, cost=cost))
    print("aligned", sha(REPORT), record["requests"], record["pieces"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
