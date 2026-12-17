"""Preserve the question, every field and every position in both training views."""

from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import os
import json
import numpy as np

from radial.ilm.paper import BookInput
from radial.stream_unlabelled_reader import camera
from equisymbol import scan_plane as plane, page_memory as pm
from equisymbol.phrase_runs import Lexicon, WIDTH
from research.document_reading import supervision as s, training_words as originals
from research.one_field import common
from research.stream_legend import read, write, sha

PUBLIC = Path("evidence/stream-v1/page-memory")
PRIVATE = Path(".local/stream-v1/page-memory")
OUT = PUBLIC / "training.json"
DATA = PRIVATE / "projection"
RULE = "1b7b5580483030a20485b11d3a2bad1726869b7d66fa047603cf50e447b6b6a1"
FIELDS = "9fe3088b9bb123ed1f6122931a6a8a2b478283cbce8e1960632e3669e2ad602d"
HEADER = Path(".local/stream-v1/visual-phrases/bound/model.json")
PREFIX = "93ca2c688c1c233b5423ff34fb0513e1e3acf10325d006782480fd47bc0a15fc"
CODE = (
    "equisymbol/page_memory.py",
    "equisymbol/phrase_reader.py",
    "equisymbol/evidence_reader.py",
    "equisymbol/phrase_runs.py",
    "equisymbol/phrase_runs.cpp",
    "equisymbol/scan_plane.py",
    "equisymbol/scan_intervals.py",
    "research/document_reading/supervision.py",
    "research/document_reading/training_words.py",
    "research/page_memory/prepare.py",
)
FILES = ("words.i16", "lengths.i16", "owners.i16")


def lexicon():
    assert __debug__ and sha(HEADER) == PREFIX
    spec = read(HEADER)["files"]["phrases"]
    file = HEADER.parent / spec["path"]
    assert sha(file) == spec["sha256"]
    doc = read(file)
    return Lexicon(doc["keys"], doc["scores"]), doc["hashes"], spec["sha256"]


def bind():
    assert sha(PUBLIC / "protocol.md") == RULE
    training = s.verify(FIELDS)
    assert training["views"] == 73412 and training["active"] == 37120 and training["questions"] == 37366
    trie, hashes, pin = lexicon()
    return dict(
        protocol=RULE,
        supervision=FIELDS,
        source=PREFIX,
        lexicon=pin,
        compiler=trie.compilation,
        code={k: sha(k) for k in CODE},
    )


def verified(pin):
    if not __debug__ or not pin or sha(OUT) != pin:
        raise ValueError("Need complete measured training projection")
    result = read(OUT)
    assert result["bindings"] == bind()
    assert {k: sha(DATA / k) for k in FILES} == result["files"]
    return result


def table(keys, views, fields):
    # The original training archive includes a reserved optical diagnostic.
    # Print only the admitted training IDs, in their authenticated order.
    with open(s.DIR / "ledger.jsonl") as source:
        admitted = {json.loads(line)["question"] for line in source}
    assert len(admitted) == 37366
    questions = {
        int(r["questionId"]): r["question"]
        for r in originals.source()
        if int(r["questionId"]) in admitted
    }
    assert set(questions) == admitted
    photos = plane.Table()
    printer = BookInput("trained")
    total = 0
    with open(s.DIR / "ledger.jsonl") as ledger:
        for line in ledger:
            r = json.loads(line)
            if r["view"] == "observed":
                q = r["question"]
                cells = printer.stream(questions.pop(q)).blind().cells
                assert plane.signature(cells) == r["query"]
                query = photos.query(cells)
            assert q == r["question"] and r["query_length"] == len(query)
            if r["status"] == "used":
                assert total == r["index"]
                offset, n, *_ = views[total]
                for field in fields[offset : offset + n]:
                    i = field[0]
                    assert (
                        field[-1] == total
                        and field[1] == len(query)
                        and np.array_equal(keys[i : i + len(query)], query)
                    )
                total += 1
    assert not questions and total == len(views)
    sensor = SimpleNamespace(eye=camera(device="cpu").eval().requires_grad_(False), device="cpu")
    np.testing.assert_array_equal(
        photos.bank(sensor).numpy(), np.load(s.DIR / "ink.npy", allow_pickle=False)
    )
    return photos


def verify_runs(groups, sizes, keys, gap):
    """Every local owner refers to the correct source and the actual run."""
    lengths = sizes.sum(1)
    n = int(lengths.sum())
    assert len(groups.owners) == n and len(keys) == n
    owners = groups.owners & 1023
    who = np.repeat(np.arange(len(sizes)), lengths)
    assert (owners < groups.lengths[who]).all()
    labels = groups.words[who, owners]
    assert np.all(labels >= 3)
    assert np.array_equal(keys == gap, (groups.owners & (1 << 12)) > 0)
    assert np.array_equal(labels == 3, (groups.owners & (1 << 13)) > 0)
    start = np.cumsum(lengths) - lengths
    assert np.all(owners[start + sizes[:, 0] - 1] + 2 < owners[start + sizes[:, 0]])
    changes = np.r_[False, owners[1:] < owners[:-1]]
    changes[start] = False
    assert not changes.any()


def main():
    cg, t = common.setup([OUT, DATA], cpu=True)
    receipt = bind()
    trie, hashes, _ = lexicon()
    keys = np.memmap(s.DIR / "ids.i32", "<i4", mode="r")
    windows = np.fromfile(s.DIR / "fields.i64", "<i8").reshape(-1, 8)
    views = np.fromfile(s.DIR / "queries.i64", "<i8").reshape(-1, 6)
    lookup = table(keys, views, windows)
    ids = pm.dictionary(lookup.photos, hashes)
    assert len(ids) == 103 and ids[1] == trie.gap and not ids[0] and not ids[96]
    assert np.all(ids[1:96] != 0)
    sizes = windows[:, 1:3]
    totals = sizes.sum(1)
    assert len(windows) == 137542 and np.array_equal(np.cumsum(totals) - totals, windows[:, 0])
    assert totals.sum() == len(keys)
    print("verified question pictures and alphabet", len(lookup.photos), flush=True)
    DATA.mkdir()
    fallback = 0
    with open(DATA / "words.i16", "xb") as words, open(DATA / "owners.i16", "xb") as owners, open(
        DATA / "lengths.i16", "xb"
    ) as out:
        for i in range(0, len(windows), 2048):
            rows = sizes[i : i + 2048]
            cursor = windows[i, 0]
            physical = ids[keys[cursor : cursor + rows.sum()]]
            fallback += int((physical == 0).sum())
            group = trie.group(physical, rows)
            verify_runs(group, rows, physical, trie.gap)
            for v, output in zip(
                (group.words, group.owners, group.lengths), (words, owners, out), strict=True
            ):
                assert v.max() <= 32767
                v.astype("<i2", copy=False).tofile(output)
    lengths = np.fromfile(DATA / "lengths.i16", "<i2")
    assert len(lengths) == len(windows) and 6 <= lengths.min() <= lengths.max() <= WIDTH
    assert (DATA / "words.i16").stat().st_size == len(lengths) * WIDTH * 2
    assert (DATA / "owners.i16").stat().st_size == len(keys) * 2
    hist = {str(k): int((views[:, 1] == k).sum()) for k in sorted(set(views[:, 1]))}
    x = dict(
        questions=len(views),
        unique=37120,
        fields=len(windows),
        glyphs=len(keys),
        run_positions=int(lengths.sum()),
        longest=int(lengths.max()),
        unlisted=fallback,
        windows_per_view=hist,
        observed=int((views[:, 5] == 0).sum()),
        hashes=len(hashes),
        matched_atlas=int(np.sum(ids[1:96] != 0)),
    )
    assert x["observed"] == 36600 and sum(hist.values()) == 73412
    meta = dict(
        bindings=receipt,
        inventory=x,
        files={f: sha(DATA / f) for f in FILES},
        cost=common.cpu_cost(cg, t),
    )
    write(OUT, meta)
    print(x, meta["cost"], sha(OUT), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
