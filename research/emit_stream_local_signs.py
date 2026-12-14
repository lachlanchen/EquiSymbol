"""Re-select on archived scores without reading target assignments or refitting."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys

from radial.stream_local_signs import choose
from radial.stream_inline import Mark, in_order, extract
from radial.stream_exchange import dumps, loads
from research import emit_stream_neighbors as old
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write

PRIOR = "4d782acff9755e19c5b635c7fc8bc994f87c1acb4f1bc6bff09f80c2c38f8103"
PLAN = "53cfeb45e7c91d3c5efcd89afc3dc05c4ba44eb79b7788ec080ae1fcbcef1be4"
OUT = old.fit.PUBLIC / "local"
HOME = old.fit.HERE / "local"
RUN = HOME / "selection"
FREEZE = OUT / "freeze.json"
MODES = ("ordinary", "global", "local")
CODE = (
    "radial/stream_local_signs.py",
    "tests/test_stream_local_signs.py",
    "research/emit_stream_local_signs.py",
    "research/stream_exam_kit.py",
    "research/emit_stream_inline.py",
)


def code():
    if not __debug__ or sha(OUT / "design.md") != PLAN:
        raise ValueError("Changed study design")
    return {k: sha(k) for k in CODE}


def material():
    record = old.validate(PRIOR)
    records = load_rows(old.FOLDER / old.RECORDS, record["files"][old.RECORDS])
    for (series, i, key, im), r in zip(old.pictures(), records, strict=True):
        assert [series, i, key, list(im.size)] == [r["collection"], r["id"], r["key"], r["size"]]
        yield im, r, r["arms"]["parent"], record["bindings"]["threshold"]


def proposed(base):
    return tuple(Mark(tuple(b[:4]), b[4]) for b in base["proposed"])


def select(im, candidates, threshold, mode):
    seen = choose(candidates, threshold, mode)
    ordered = [m for line in in_order(seen) for m in line]
    indices = [candidates.index(m) for m in ordered]
    assert len(set(indices)) == len(seen)
    cells = extract(im, seen)
    assert len(cells) == len(ordered)
    for g, m in zip(cells.cells, ordered, strict=True):
        assert g.rgba == im.crop(m.box).convert("RGBA").tobytes()
    return indices, cells


def generate(folder):
    _, joint = old.language()
    seconds = Counter()
    counts = Counter()
    proposals = Counter()
    trees = Counter()
    emitted = set()
    with ZipFile(folder / "ink.zip", "x") as z:

        def pages():
            for ordinal, (im, r, base, t) in enumerate(material()):
                items = proposed(base)
                start = ordinal % len(MODES)
                arms = {}
                for name in MODES[start:] + MODES[:start]:
                    begin = perf_counter()
                    indices, cells = select(im, items, t, name)
                    elapsed = perf_counter() - begin
                    seconds[name] += elapsed
                    proposals[name] += len(cells)
                    digest = None
                    if len(cells):
                        tape = dumps(joint.encode(cells))
                        digest = sha256(tape).hexdigest()
                        if digest not in emitted:
                            z.writestr(ZipInfo(digest), tape)
                            emitted.add(digest)
                        replay = joint.read(loads(tape, joint))
                        assert not any(a or b for a, b in replay.errors)
                        assert replay.cells.fingerprint == cells.fingerprint
                    if name == "ordinary":
                        assert digest == base["tape"] and len(base["marks"]) == len(cells)
                        assert [v["rgba"] for v in base["marks"]] == [g.digest for g in cells.cells]
                    arms[name] = dict(indices=indices, ink=digest, seconds=elapsed)
                    trees[name] += int(bool(indices))
                normal, broad, local = [set(arms[m]["indices"]) for m in MODES]
                assert normal <= local <= broad and bool(normal) == bool(local)
                counts[r["collection"]] += 1
                yield dict(series=r["collection"], id=r["id"], key=r["key"], arms=arms)

        ledger = save_rows(folder / "choices.jsonl.gz", pages())
    assert counts == read(old.OUT)["counts"]
    return dict(
        files={"choices.jsonl.gz": ledger, "ink.zip": sha(folder / "ink.zip")},
        counts=counts,
        elapsed=seconds,
        pictures=proposals,
        positive=trees,
        streams=len(emitted),
    )


def verify(pin):
    if not pin or sha(FREEZE) != pin:
        raise ValueError("Missing selection receipt")
    record = read(FREEZE)
    assert record["design"] == PLAN and record["code"] == code() and record["source"] == PRIOR
    assert all(sha(RUN / k) == h for k, h in record["files"].items())
    return record


def main(pin):
    t = perf_counter()
    cg = cpu()
    assert pin == PLAN and not RUN.exists() and not FREEZE.exists()
    HOME.mkdir(parents=True, exist_ok=True)
    before = code()
    with TemporaryDirectory(dir=HOME) as tmp:
        folder = Path(tmp) / "sealed"
        folder.mkdir()
        record = generate(folder)
        stats = receipt(cg, t)
        assert stats["seconds"] < 2700 and before == code()
        folder.rename(RUN)
        write(FREEZE, dict(**record, source=PRIOR, design=PLAN, code=before, cost=stats))
    print(sha(FREEZE), record["pictures"], stats, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
