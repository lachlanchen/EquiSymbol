"""Independently materialize each full paragraph and decode every returned address."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from time import perf_counter
import struct
import sys
from zipfile import ZipFile
import numpy as np
from radial.stream_folio import Folio
from research import emit_stream_question_innovation as run, audit_stream_scroll as geometry
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write

CHECK = run.PUBLIC / "audit.json"


def choice(q, n, blocks):
    # Separate full double-precision canvas. Release and replay use different reductions.
    frames = geometry.expected(q, n)
    accum = np.zeros((n, 96))
    votes = np.zeros_like(accum, dtype=np.int32)
    bias = 0.0
    for i, ((left, r), x) in enumerate(zip(frames, blocks, strict=True)):
        mask = geometry.sheet(r - left)
        assert x.shape == mask.shape and np.isfinite(x[mask]).all() and np.isneginf(x[~mask]).all()
        if i:
            old, end = frames[i - 1]
            narrow = geometry.sheet(end - left)
            diff = x[: end - left][narrow].astype(np.float64) - blocks[i - 1][left - old :][
                narrow
            ].astype(np.float64)
            bias += float(diff.mean())
        accum[left:r][mask] += x[mask].astype(np.float64) - bias
        votes[left:r][mask] += 1
    kept = votes > 0
    assert np.array_equal(kept, geometry.sheet(n))
    accum[~kept] = -np.inf
    accum[kept] /= votes[kept]
    winner = geometry.choice(accum)
    aliases = np.count_nonzero(accum == winner[-1])
    return winner, int(aliases), sum(int(np.isfinite(v).sum()) for v in blocks)


def check(replies, sources, folder, expected):
    drift, count, ties, stops, long = 0.0, 0, 0, 0, 0
    seen = set()
    totals = Counter()
    with (folder / "logits.bin").open("rb") as f, ZipFile(folder / "answers.zip") as z:
        for (row, q, p), source in zip(sources, replies, strict=True):
            assert (
                row == {k: v for k, v in source.items() if k != "arms"}
                and tuple(source["arms"]) == run.ARMS
            )
            nq, n = map(len, (q, p))
            spans = geometry.expected(nq, n)
            long += int(len(spans) > 1)
            for model, answer in source["arms"].items():
                blocks = geometry.planes(answer, f)
                assert [(u["start"], u["start"] + u["n"]) for u in answer["logits"]] == spans
                (left, r, score), num, visits = choice(nq, n, blocks)
                assert (
                    geometry.unpack(answer["packet"]) == (left, r) == (answer["left"], answer["right"])
                )
                assert answer["stop"] == "edge" and abs(answer["score"] - score) < 1.0e-9
                drift = max(drift, abs(answer["score"] - score))
                ties += int(num > 1)
                stops += 1
                count += visits
                piece = Folio(p.cells[left:r])
                assert piece.fingerprint == answer["picture"]
                raw = struct.pack("<I", r - left) + b"".join(
                    struct.pack("<II", v.width, v.height) + v.rgba for v in piece.cells
                )
                uid = sha256(raw).hexdigest()
                assert uid == answer["rgba"]
                if uid not in seen:
                    assert z.read(uid) == raw
                    seen.add(uid)
                totals[model] += 1
        assert not f.read(1) and len(seen) == len(z.namelist()) and seen == set(z.namelist())
    assert (
        expected["unique"] == len(seen) and expected["scores"] == count and expected["answers"] == stops
    )
    assert dict(totals) == dict.fromkeys(run.ARMS, len(replies))
    return dict(
        max_error=drift, answers=stops, tied=ties, unique=len(seen), checked=count, long_views=long
    )


def main(pin):
    if CHECK.exists():
        raise FileExistsError(CHECK)
    cg = cpu()
    t = perf_counter()
    signed, replies = run.sealed(pin)
    stats = check(replies, run.data.requests(), run.DEST, signed)
    assert stats["long_views"] == 684
    proof = dict(
        freeze=pin, **stats, source=sha(__file__), geometry=sha(geometry.__file__), cost=receipt(cg, t)
    )
    write(CHECK, proof)
    print(sha(CHECK), stats)


if __name__ == "__main__":
    main(*sys.argv[1:])
