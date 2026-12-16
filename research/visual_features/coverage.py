"""Supply extra shuffled printings of the reference shapes. Read no test pages."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from research.line_eye import material as m, train as old
from research.line_context import reprint
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha

PUBLIC = Path("evidence/stream-v1/visual-features/")
PRIVATE = Path(".local/stream-v1/visual-features/")
PROTOCOL = "f31d6075a856c8679213133e16f558baab267242e59e821a926d8a4ded9f7b74"
METHOD = "e09de1447e5185ca728c3c095a74c036fb93be7ffad6c01136dd0ed82f39b0c7"
RESERVED = "7bf937095d6f9520817ce55997aa9a28ed3a8b2a5a2dfd135cd623a4eacf3a16"
ALTERNATE = "5f604cdd87750c0a957e97eb3d8794209454c1de3c5519ecef6e7d2f002cf309"
PLAN = PUBLIC / "coverage.json"
DATA = PRIVATE / "coverage"
SEED = 602931
PASS = {"regular": 19, "book": 21, "light": 24, "heavy": 26, "ming": 29, "kai": 33}


def sources(plan):
    if (
        not __debug__
        or plan != PROTOCOL
        or sha(PUBLIC / "protocol.md") != plan
        or sha(PUBLIC / "learning.md") != METHOD
    ):
        raise ValueError("Verify the original training plan")
    assert sha(PUBLIC.parent / "visual-reading" / "sources.json") == RESERVED
    assert sha(m.MATERIAL) == old.TRAIN and sha(reprint.NOTE) == ALTERNATE
    assert read(reprint.NOTE)["inputs"] == reprint.bindings()
    assert sha(m.STORE / "labels.u16") == read(m.MATERIAL)["files"]["labels.u16"]
    assert sha(m.PLATE) == m.TILES
    return dict(
        plan=plan,
        method=METHOD,
        reservation=RESERVED,
        first=old.TRAIN,
        second=ALTERNATE,
        alphabet=m.TILES,
        source=sha(__file__),
        faces=PASS,
        seed=SEED,
    )


def batches():
    letters = m.support()
    assert len(letters) == 28534
    rng = Random(SEED)
    for face, size in PASS.items():
        ids = list(range(1, len(letters)))
        rng.shuffle(ids)
        for j in range(0, len(ids), 10):
            row = ids[j : j + 10]
            row += ids[: 10 - len(row)]
            result, cause, added = reprint.stamp(row, [letters[i] for i in row], face, size, 0)
            if result is not None:
                _, track, _ = result
                assert np.array_equal(np.frombuffer(track, np.uint16)[:10], np.array(row) + 1)
            yield face, cause, result, added


def count(folder):
    raw = np.memmap(folder / "labels.u16", mode="r", dtype="<u2")
    return np.bincount(raw, minlength=m.KEYS + 2)[1:]


def describe(path):
    slots = count(m.STORE)
    extra = count(path)
    assert slots.sum() == old.LENGTH and len(slots) == len(extra) == 28534 and not extra[0]
    n = int(extra.sum()) // 10
    assert n > 1000 and extra.sum() == n * 10
    raw = np.memmap(path / "lines.u8", mode="r", dtype="u1", shape=(n, 32, m.WIDTH))
    sites = np.memmap(path / "centers.f32", mode="r", dtype="<f4", shape=(n, m.CAP, 2))
    assert np.isfinite(sites).all() and (sites[:, :10, 1] > 0).all() and np.all(sites[:, 10:] == 0)
    assert np.all(np.diff(sites[:, :10, 0] // 2, axis=1) >= 1)
    assert (sites[:, :, 0] >= 0).all() and (sites[:, :, 0] < m.WIDTH).all()
    for j in range(0, n, 1024):
        assert (raw[j : j + 1024].max((1, 2)) > 0).all()
    return dict(
        rows=n,
        extra_marks=int(extra.sum()),
        original=int(slots[1:].sum()),
        original_distinct=int((slots[1:] > 0).sum()),
        extra_distinct=int((extra > 0).sum()),
        newly_observed=int(((slots == 0) & (extra > 0)).sum()),
        no_exposure=int(((slots + extra) == 0).sum()),
        distribution={str(k): int(v) for k, v in enumerate(np.bincount(extra[1:]))},
    )


def verify(pin):
    if not __debug__ or sha(PLAN) != pin:
        raise ValueError("Verify coverage release")
    doc = read(PLAN)
    assert sources(PROTOCOL) == doc["bindings"] and describe(DATA) == doc["coverage"]
    assert {f: sha(DATA / f) for f in m.FILES} == doc["files"]
    return doc


def main(plan):
    t = perf_counter()
    root = cpu()
    b = sources(plan)
    if PLAN.exists() or DATA.exists():
        raise FileExistsError("Keep existing training pages")
    PRIVATE.mkdir(exist_ok=True, parents=True)
    counts = {name: Counter() for name in PASS}
    with TemporaryDirectory(dir=PRIVATE) as tmp:
        path = Path(tmp) / "pages"
        path.mkdir()
        with ExitStack() as stack:
            files = [stack.enter_context((path / f).open("xb")) for f in m.FILES]
            for face, reason, result, n in batches():
                counts[face][reason] += 1
                if result is not None:
                    for handle, buf in zip(files, result, strict=True):
                        handle.write(buf)
                    counts[face]["fallback_marks"] += n
        report = describe(path)
        pins = {k: sha(path / k) for k in m.FILES}
        path.rename(DATA)
    write(PLAN, dict(bindings=b, coverage=report, per_face=counts, files=pins, cost=receipt(root, t)))
    verify(sha(PLAN))
    print(report, sha(PLAN), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
