"""Reconstruct token-start supervision on the original physical-position roster."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

import numpy as np

from radial.stream_codec import StreamCodec, LIMIT
from research import prepare_stream_reading_layer as base
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha

PUBLIC = base.PUBLIC / "expansion"
LOCAL = base.LOCAL / "expansion"
RULE = "9a61dc52a55202369293b051205bd9c0cca5f42eb9c7e4d11c6e5643911386b6"
OLD = "f055644cdfb530f9c3dfcb332bdfdec8864a860eb7a29dc52ed34519e4b40bf3"
HERE = "research/prepare_stream_expansion.py"
CARD = PUBLIC / "alignment.json"
TABLE = LOCAL / "alignment"
SIZE = 4096
SLOTS = 4
SPLITS = ("fit", "dev")


def verified(rule):
    if not __debug__ or rule != RULE or sha(PUBLIC / "design.md") != RULE:
        raise ValueError("Need the original protocol")
    return base.verified(OLD)


def bindings():
    return {
        str(file): sha(file)
        for file in [
            HERE,
            base.CODE,
            base.DOC,
            base.HERE,
            PUBLIC / "design.md",
            "radial/stream_codec.py",
        ]
    }


def join(strings, codec, check):
    # The start byte owns the address even if the last byte is on a later cell.
    if any(not 1 <= len(s) <= base.SIZE for s in strings):
        raise ValueError("Invalid supervision span")
    rows = [codec.encode(s) for s in strings]
    ids = np.fromiter((x for row in rows for x in row), dtype="<u2")
    assert ids.size and ids.max() < LIMIT
    source = "".join(strings)
    parts = np.frombuffer(source.encode("utf8"), np.uint8)
    codes = np.array(list(map(len, codec.vocabulary)), np.uint16)
    size = codes[ids]
    assert size.min() > 0 and size.sum() == len(parts)
    first = np.cumsum(size, dtype=np.int64) - size
    offsets = np.cumsum((parts & 192) != 128) - 1
    starts = offsets[first]
    assert starts[0] == 0 and offsets[-1] == len(source) - 1
    # Verify every seam, every byte and every legal count, independently of the cumulative sum.
    seams = np.cumsum([0] + [len(x) for x in rows])
    boundaries = np.cumsum([0] + [len(x) for x in strings])
    assert np.array_equal(starts[seams[:-1]], boundaries[:-1])
    assert b"".join(map(codec.vocabulary.__getitem__, ids.tolist())) == source.encode()
    n = np.bincount(starts, minlength=len(source))
    assert n.max() <= SLOTS
    rank = np.arange(len(ids)) - (np.cumsum(n) - n)[starts]
    assert rank.min() == 0 and rank.max() < SLOTS
    result = np.zeros((len(source), SLOTS), "<u2")
    result[starts, rank] = ids + 1
    assert np.array_equal(result[result != 0], ids + 1)
    for i in check:
        piece = codec.project(strings[i])
        cur = result[boundaries[i] : boundaries[i + 1]]
        owners, slots = np.nonzero(cur)
        assert np.array_equal(owners, [a for a, b in piece.spans])
        assert tuple(cur[owners, slots] - 1) == piece.ids
    return result, n, np.diff(seams)


def material(tmp, split, pointer, codec):
    rows = np.load(base.FILES / (split + ".npy"), allow_pickle=False)
    labels = np.memmap(base.FILES / (split + ".u16"), "<u2", "r")
    known = labels != base.UNK
    x = np.memmap(pointer, "<u4", "r")
    assert (
        len(x) == len(labels)
        and np.all(rows["n"] >= 1)
        and np.array_equal(rows["offset"], np.cumsum(rows["n"]) - rows["n"])
    )
    alpha = (base.FILES / "alphabet.txt").read_text()
    codepoints = np.fromiter(map(ord, alpha), dtype=np.uint32)
    hist = np.zeros((2, SLOTS + 1), np.int64)
    lengths = Counter()
    checked = 0
    with (tmp / (split + ".u16")).open("wb") as f:
        for i in range(0, len(rows), SIZE):
            block = rows[i : i + SIZE]
            start = int(block[0]["offset"])
            end = start + int(block["n"].sum())
            mask = known[start:end]
            assert np.array_equal(codepoints[labels[start:end][mask]], x[start:end][mask])
            raw = x[start:end].tobytes().decode("utf-32le")
            cut = np.cumsum([0, *block["n"]])
            pieces = [raw[a:b] for a, b in zip(cut[:-1], cut[1:], strict=True)]
            probes = (
                range(len(block)) if split == "dev" else sorted({0, len(block) // 2, len(block) - 1})
            )
            y, n, lens = join(pieces, codec, probes)
            checked += len(probes)
            lengths.update(map(int, lens))
            for good in (False, True):
                hist[int(good)] += np.bincount(n[mask == good], minlength=SLOTS + 1)
            f.write(y.tobytes())
            if i % (64 * SIZE) == 0:
                print("aligned", split, i, end, flush=True)
    assert sum(lengths.values()) == len(rows) and hist.sum() == len(x)
    return dict(
        pieces=len(rows),
        characters=len(x),
        starts=hist.tolist(),
        addresses=int(hist.sum(0) @ np.arange(SLOTS + 1)),
        length_counts={str(k): v for k, v in sorted(lengths.items())},
        independent_pieces=checked,
    )


def verify(pin):
    if not __debug__ or sha(CARD) != pin:
        raise ValueError("Need the original alignment")
    doc = read(CARD)
    assert doc["bindings"] == bindings()
    assert all(sha(TABLE / k) == v for k, v in doc["files"].items())
    return doc


def main(rule):
    unit = cpu()
    start = perf_counter()
    if TABLE.exists() or CARD.exists():
        raise FileExistsError(TABLE)
    old = verified(rule)
    codec = StreamCodec.load(base.CODE)
    episodes = read(base.episodes.RELEASE)
    assert episodes["alphabet"] == codec.sha
    LOCAL.mkdir(parents=True, exist_ok=True)
    seen = set()
    groups = set()
    report = {}
    with TemporaryDirectory(dir=LOCAL) as d:
        tmp = Path(d)
        for split in SPLITS:
            rec, _, groups = base.stage(split, tmp, episodes, codec, groups, seen)
            raw = tmp / (split + ".utf32")
            indices = tmp / (split + ".npy")
            assert sha(raw) == old[split]["text_sha256"]
            assert sha(indices) == old["files"][indices.name]
            assert all(old[split][k] == v for k, v in rec.items())
            print("verified", split, len(seen), perf_counter() - start, flush=True)
            indices.unlink()
            if split == "dev":
                del seen
            report[split] = material(tmp, split, raw, codec)
            raw.unlink()
        doc = dict(bindings=bindings(), files={k.name: sha(k) for k in sorted(tmp.iterdir())}, **report)
        tmp.rename(TABLE)
    doc["cost"] = receipt(unit, start)
    write(CARD, doc)
    print(sha(CARD), doc["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
