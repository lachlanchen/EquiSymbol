"""A source-only map between teacher patches and anonymous printed occurrences.

No encoder calls. Absence, an ordinary blank patch and the sentinel after
the end are different. Compare all 256 bytes before sharing an address.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from research.emit_stream_inline import cpu, receipt
from research.pooled_reader import index
from research.stream_legend import sha, read, write

PUBLIC = Path("evidence/stream-v1/glyph-context/")
PRIVATE = Path(".local/stream-v1/glyph-context/")
PROTOCOL = "744c809f8f3d959a4978d46f8084514f22c5c6d0375738fc02575b5b5a49c010"
METHOD = "b34be00aa3d60066319239fd3c87650fa8478a6addbdf7c675febd987a0c5c3b"
INDEX = "0a5d451e0f5123a14551e3cdb3716fa5067ec9089cd3a093b7090b9da3be2eaa"
REPORT = PUBLIC / "positions.json"
DIRECTORY = PRIVATE / "positions"
FILES = ("patches", "keys", "groups", "rotated", "reserve")
COLLECTIONS = ("squad", "cmrc", "drcd_train")
MAX = 960


def bindings():
    if not __debug__ or sha(PUBLIC / "protocol.md") != PROTOCOL or sha(PUBLIC / "methods.md") != METHOD:
        raise ValueError("Methods changed")
    return dict(
        protocol=PROTOCOL,
        method=METHOD,
        alignment=INDEX,
        code={
            f: sha(f)
            for f in (
                "research/glyph_context/addresses.py",
                "research/pooled_reader/index.py",
                "research/stream_page_quotation.py",
                "research/enroll_stream_parallel.py",
                "research/prepare_stream_parallel.py",
                "research/prepare_stream_pointer.py",
                "research/stream_legend.py",
            )
        },
    )


def pixels(bank):
    if bank.dtype != np.float16 or bank.ndim != 2 or bank.shape[1] != 256:
        raise ValueError("Require historical thumbnail rows")
    result = (bank.astype("f") * 255).round().astype("u1")
    if not np.array_equal((result.astype("f") / 255).astype("f2"), bank) or result[0].any():
        raise ValueError("Could not recover exact bytes")
    return result


def join(en, zh):
    images = np.concatenate([pixels(a)[1:] for a in (en, zh)])
    # Exact comparison of fixed-width byte strings, including embedded zeroes.
    patches, reverse = np.unique(images.view("V256").reshape(-1), return_inverse=True)
    raw = np.zeros((len(patches) + 1, 256), "u1")
    raw[1:] = patches.view("u1").reshape(-1, 256)
    assert len(raw) < 2**16
    keys = (reverse.reshape(-1) + 1).astype("<u2")
    assert np.array_equal(raw[keys], images)
    return raw, tuple(np.concatenate([np.zeros(1, "<u2"), x]) for x in np.split(keys, [len(en) - 1]))


def group(ids, question):
    """Return local group IDs and half-cycle successors in request order."""
    n = len(ids)
    if not 0 < question < n <= MAX or ids.dtype != np.uint16 or not ids.min():
        raise ValueError("Bad field boundaries or image key")
    field = ids.astype("i4")
    field[question:] += 1 << 16
    perm = np.argsort(field, kind="stable")
    values = field[perm]
    starts = np.flatnonzero(np.r_[True, values[1:] != values[:-1]])
    sizes = np.diff(np.r_[starts, n])
    classes = np.empty(n, "<u2")
    classes[perm] = np.repeat(np.arange(len(starts), dtype="<u2"), sizes)
    left = starts[classes]
    index = np.empty(n, "<u2")
    index[perm] = np.arange(n, dtype="<u2")
    multiplicity = sizes[classes]
    target = perm[left + (index - left + multiplicity // 2) % multiplicity].astype("<u2")
    assert np.array_equal(field[target], field)
    assert np.array_equal(index == index[target], multiplicity == 1)
    return classes, target, sizes


def passages(ink):
    return int.from_bytes(sha256(ink).digest()[:8], "big") % 10 == 0


def banks():
    base, plan = index.pairs, index.older
    base.material.verify(base.SOURCE)
    base.old.signed(index.OLD)
    plan.verify(index.SCHEDULE)
    en, keys = base.old.rows()
    zh = np.fromfile(plan.STORE / "roster", plan.INDEX)
    other = np.memmap(plan.STORE / "index", "<u2", "r")
    a = np.load(base.material.lens.DIR / "bank.npy", allow_pickle=False)
    b = np.load(plan.STORE / "bank.npy", allow_pickle=False)
    rows, mapping = join(a[:, 128:], b)
    return rows, ((en, keys, mapping[0]), (zh, other, mapping[1]))


def encode(rows, dest):
    images, corpora = banks()
    images.tofile(dest / "patches")
    output = {
        k: np.memmap(dest / k, "<u2", "w+", shape=int(rows["total"].sum()))
        for k in ("keys", "groups", "rotated")
    }
    counts = [Counter() for _ in COLLECTIONS]
    held = np.zeros(len(rows), "u1")
    for i, line in enumerate(rows):
        group_id = int(line["group"])
        pair = int(group_id != 0)
        records, ids, mapping = corpora[pair]
        item = records[(1 + pair) * int(line["row"])]
        n, q = int(line["total"]), int(line["question"])
        start = int(item["keys"])
        assert (
            int(item["task"]) == group_id and int(item["question"]) == q and int(item["page"]) == n - q
        )
        patch_ids = mapping[ids[start : start + n]]
        labels, swap, lengths = group(patch_ids, q)
        section = slice(int(line["first"]), int(line["first"]) + n)
        output["keys"][section] = patch_ids
        output["groups"][section] = labels
        output["rotated"][section] = swap
        held[i] = passages(images[patch_ids[q:]])
        repeated = int(sum_small(lengths))
        counts[group_id].update(
            rows=1,
            validation=int(held[i]),
            positions=n,
            groups=len(lengths),
            pairs=int((lengths * (lengths - 1)).sum() // 2),
            repeated=repeated,
            repeated_validation=repeated * int(held[i]),
            singleton=int((lengths == 1).sum()),
            groups_two=int((lengths == 2).sum()),
            groups_three_or_more=int((lengths >= 3).sum()),
        )
    for matrix in output.values():
        matrix.flush()
    assert output["keys"].min() > 0
    held.tofile(dest / "reserve")
    return dict(
        patches=len(images) - 1,
        positions=len(output["keys"]),
        rows=len(rows),
        reserved=int(held.sum()),
        groups={k: dict(v) for k, v in zip(COLLECTIONS, counts, strict=True)},
    )


def sum_small(lengths):
    return lengths[lengths > 1].sum()


def inputs(receipt):
    n = receipt["positions"]
    return (
        np.memmap(DIRECTORY / "patches", "u1", "r", shape=(receipt["patches"] + 1, 256)),
        *(np.memmap(DIRECTORY / k, "<u2", "r", shape=n) for k in FILES[1:4]),
        np.fromfile(DIRECTORY / "reserve", "u1"),
    )


def certified(pin, strict=True):
    if not pin or sha(REPORT) != pin:
        raise ValueError("Confirm the external position register")
    doc = read(REPORT)
    assert doc["bindings"] == bindings() and doc["files"] == {k: sha(DIRECTORY / k) for k in FILES}
    if strict:
        _, rows = index.certify(INDEX)
        assert (
            doc["rows"] == len(rows) == 87966
            and doc["positions"] == int(rows["total"].sum()) == 53646087
        )
    return doc


def main(pin):
    start = perf_counter()
    root = cpu()
    if pin != METHOD or REPORT.exists() or DIRECTORY.exists():
        raise ValueError("Require fresh authenticated positions")
    b = bindings()
    _, rows = index.certify(INDEX)
    DIRECTORY.mkdir(exist_ok=False, parents=True)
    info = encode(rows, DIRECTORY)
    out = {k: sha(DIRECTORY / k) for k in FILES}
    cost = receipt(root, start)
    assert not cost["swap_bytes"]
    write(REPORT, dict(bindings=b, **info, files=out, cost=cost))
    print("positions", sha(REPORT), info["patches"], info["positions"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
