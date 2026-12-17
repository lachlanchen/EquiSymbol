"""Align the original target-free requests to teacher positions without cropping."""

from __future__ import annotations

from collections import Counter
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
import resource
import sys
import time

import numpy as np
from . import paths as d

TABLE = np.dtype([("at", "<u4"), ("width", "<u2"), ("first", "<u2"), ("keep", "u1")])
PIECE = np.dtype([("id", "<u4"), ("left", "<i2"), ("right", "<i2")])
FILES = ("rows.bin", "tokens.bin", "paired.npy")
PUBLIC = d.OUT / "alignment.json"
LOCAL = d.HOME / "alignment"


def pieces():
    # Private optional wheel. Teacher training has no runtime dependency on this module.
    layer = d.HOME.parent / "coordinate-teacher" / "python"
    if layer.is_dir():
        sys.path.insert(0, str(layer))
    import sentencepiece as sp

    engine = sp.SentencePieceProcessor(model_file=str(d.assets() / "sentencepiece.bpe.model"))
    assert len(engine) == 250000 and engine.unk_id() == 0
    return engine


def identifier(i):
    # XLM-R reserves 0, 1, 2, 3 for BOS, PAD, EOS and UNK.
    if i == 0:
        return 3
    if not 3 <= i < 250000:
        raise ValueError("Unexpected sentencepiece control token")
    return int(i) + 1


def trimmed(text, left, right):
    if not 0 <= left <= right <= len(text):
        raise ValueError("Misaligned sentencepiece offset")
    while left < right and text[left].isspace():
        left += 1
    while left < right and text[right - 1].isspace():
        right -= 1
    if left == right:
        return -1, -1
    return left, right


def encode(engine, q, p):
    if not q or not p or len(q) + len(p) > 960:
        raise ValueError("Require a complete visual training page")
    prompt = engine.encode(q, out_type=int)
    passage = engine.encode_as_immutable_proto(p)
    first = len(prompt) + 3
    if first + len(passage.pieces) + 1 > d.WINDOW:
        return None, 0, Counter(long=1)
    empty = (-1, -1)
    tokens = [(0, *empty), *((identifier(i), *empty) for i in prompt), (2, *empty), (2, *empty)]
    seen = set()
    nonempty = False
    count = Counter()
    for piece in passage.pieces:
        i, j = piece.begin, piece.end
        if piece.surface != p[i:j]:
            raise ValueError("Surface is not the addressed sequence of glyphs")
        a, b = trimmed(p, i, j)
        ident = identifier(piece.id)
        tokens.append((ident, a, b))
        count["source_tokens"] += 1
        count["unknown"] += int(ident == 3)
        if a < 0:
            count["empty_or_space"] += 1
            continue
        if (a, b) in seen:
            count["repeated"] += 1
        seen.add((a, b))
        count["changed_surface"] += int(piece.piece.replace("▁", " ").strip() != p[a:b])
        nonempty |= b - a <= d.SPAN
    if not nonempty:
        count["no_interval"] += 1
        return None, 0, count
    tokens.append((2, *empty))
    count["usable"] += 1
    count["positions"] += len(tokens)
    return np.array(tokens, PIECE), first, count


def join(table, tokens, hashes, pairs):
    keep = np.zeros(len(pairs), bool)
    reasons = Counter()
    for j, (a, b) in enumerate(pairs):
        left, right = table[a], table[b]
        if not left["keep"] or not right["keep"]:
            reasons["unavailable"] += 1
        elif hashes[a] != hashes[b]:
            reasons["different_text"] += 1
        else:

            def core(row):
                start = int(row["at"])
                return tokens[start + int(row["first"]) : start + int(row["width"])]

            if not np.array_equal(core(left), core(right)):
                reasons["different_alignment"] += 1
            else:
                keep[j] = True
                reasons["usable"] += 1
    return keep, reasons


def quality(index, usable, pair_count):
    counts = {}
    acceptable = int(usable.sum()) * 10 >= 8 * d.COUNT and 10 * int(pair_count) >= 6 * d.PAIRS
    for lang, zh in [("zh", True), ("en", False)]:
        chosen = np.isin(index["group"], [k for k, n in enumerate(d.NAMES) if (n in d.ZH) == zh])
        total, kept = int(chosen.sum()), int(usable[chosen].sum())
        counts[lang] = {"total": total, "usable": kept}
        acceptable &= total > 0 and kept * 2 >= total
    return counts, bool(acceptable)


def main(reg, plan):
    started = time.perf_counter()
    if (reg, plan) != (d.PROTOCOL, d.PLAN):
        raise ValueError("Changed preparation")
    sources = d.source("align.py", "paths.py")
    geom, index, sites, pairs = d.raw()
    engine = pieces()
    LOCAL.mkdir(exist_ok=False, parents=True)
    table = np.zeros(d.COUNT, dtype=TABLE)
    hashes = []
    counts = {n: Counter() for n in d.NAMES}
    total = 0
    with gzip.open(d.COURSE / "rows.jsonl.gz", "rt", encoding="utf8") as stream, (
        LOCAL / "tokens.bin"
    ).open("xb") as out:
        for i, (record, line) in enumerate(zip(index, stream, strict=True)):
            row = json.loads(line)
            name = row["corpus"]
            q, p = row["question"], row["passage"]
            assert (d.NAMES[record["group"]], int(record["q"]), int(record["p"])) == (
                name,
                len(q),
                len(p),
            )
            pos = int(record["address"])
            assert sites[pos : pos + int(record["count"])].tolist() == row["sites"]
            hashes.append(sha256(p.encode("utf8")).digest())
            data, first, events = encode(engine, q, p)
            counts[name].update(events)
            counts[name]["rows"] += 1
            if data is not None:
                table[i] = (total, len(data), first, 1)
                out.write(data.tobytes())
                total += len(data)
            if (i + 1) % 25000 == 0:
                print("aligned", i + 1, d.COUNT, round(time.perf_counter() - started, 1), flush=True)
    assert len(hashes) == d.COUNT
    table.tofile(LOCAL / "rows.bin")
    stream = np.memmap(LOCAL / "tokens.bin", mode="r", dtype=PIECE)
    assert total == len(stream)
    kept, reasons = join(table, stream, hashes, pairs)
    np.save(LOCAL / "paired.npy", kept, allow_pickle=False)
    usable = table["keep"].astype(bool)
    languages, valid = quality(index, usable, int(kept.sum()))
    assert sources == d.source(*sources)
    d.save(
        PUBLIC,
        dict(
            protocol=reg,
            plan=plan,
            origin=geom["bindings"]["population"],
            model=d.MODEL,
            revision=d.REVISION,
            assets=d.ASSETS,
            code=sources,
            private={n: d.digest(LOCAL / n) for n in FILES},
            versions={n: version(n) for n in ("numpy", "sentencepiece")},
            total=d.COUNT,
            usable=int(usable.sum()),
            languages=languages,
            collections=counts,
            pairs=reasons,
            positions=total,
            qualified=valid,
            cost=dict(
                seconds=time.perf_counter() - started,
                maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                output_bytes=sum((LOCAL / n).stat().st_size for n in FILES),
            ),
        ),
    )


def load(pin):
    record = d.read(PUBLIC, pin)
    if (
        not record["qualified"]
        or record["protocol"] != d.PROTOCOL
        or record["code"] != d.source(*record["code"])
        or record["assets"] != d.ASSETS
    ):
        raise ValueError("Unqualified projection")
    for f in FILES:
        d.check(LOCAL / f, record["private"][f])
    table = np.fromfile(LOCAL / "rows.bin", TABLE)
    stream = np.memmap(LOCAL / "tokens.bin", mode="r", dtype=PIECE)
    keep = np.load(LOCAL / "paired.npy", allow_pickle=False)
    assert table.shape == (d.COUNT,) and int(table["keep"].sum()) == record["usable"]
    assert (
        len(stream) == record["positions"]
        and keep.shape == (d.PAIRS,)
        and int(keep.sum()) == record["pairs"]["usable"]
    )
    return record, table, stream, keep


if __name__ == "__main__":
    main(*sys.argv[1:])
