"""Count positions in complementary training folds using only the physical palette."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys
import numpy as np

from radial import stream_ink_counts as reader
from research import stream_transfer_books as bank, train_stream_question_transfer as previous
from research.stream_legend import sha, write, read
from research.emit_stream_inline import cpu, receipt

PUB = Path("evidence") / reader.BASE
HOME = Path(".local") / reader.BASE
FILES = ("counts.bin", "features.npz", "fit.npz", "student.npz", "dev.npz")
BASE = "00000a3270e50726c37b101efd2e738010b81ed1f00fb3fbca17b93cab387dcd"
ARCHIVE = "ce798625e9c6c453aa452db7d372d8763a45a56ecc4fafca769fcd4e9104a346"
PUBLIC = PUB / "counts.json"
FOLDS = 8
GROUP = 8192


def authenticated():
    if not __debug__ or sha(PUB / "protocol.md") != reader.PLAN:
        raise ValueError("Original plan required")
    old = previous.valid(BASE)
    book = bank.verify(old["data"])
    return dict(
        plan=reader.PLAN,
        fit=BASE,
        book=old["data"],
        files={
            str(path): sha(path)
            for path in (Path(__file__).relative_to(Path.cwd()), Path("radial/stream_ink_counts.py"))
        },
        inputs={p: book["files"][p] for p in ("fit.npz", "student.npz", "dev.npz", "palette.npz")},
    )


def canonical(ink):
    palette = reader.marks(ink)
    keys = sorted(set(palette))
    address = {v: i for i, v in enumerate(keys)}
    ids = np.array([address[x] for x in palette], dtype="<u4")
    _, positions = np.unique(ids, return_index=True)
    assert np.array_equal(ink, ink[positions[ids]])
    return keys, ids


def fingerprint(query, boundary):
    dig = sha256(int(boundary).to_bytes(4, "little"))
    dig.update(query)
    return dig.digest()


def observe(at, keys, query, answers, rows):
    """Inside means in the union, including repeated or overlapping appearances."""
    npos = np.cumsum(rows[:, 1], dtype=np.int64)
    origins = rows[:, 0] - rows[0, 0]
    if np.any(origins + rows[:, 1] != npos) or npos[-1] != len(query):
        raise ValueError("Requests do not partition their occupied cells")
    groups = np.repeat(np.arange(len(rows)), rows[:, 4])
    if not (
        np.all(answers[:, 0] >= 0)
        and np.all(answers[:, 0] <= answers[:, 1])
        and np.all(answers[:, 1] < rows[groups, 1])
    ):
        raise ValueError("Off-paper title")
    indices = origins[groups, None] + answers
    inside = np.zeros(len(query) + 1, dtype=np.int32)
    np.add.at(inside, indices[:, 0], 1)
    np.add.at(inside, indices[:, 1] + 1, -1)
    membership = np.cumsum(inside[:-1], dtype=np.int32) > 0
    first = indices[rows[:, 3] - rows[0, 3]]
    questions = np.empty(len(rows), dtype="V32")
    titles = np.empty_like(questions)
    for i, (a, b, q, (x, y)) in enumerate(
        zip(origins.tolist(), npos.tolist(), rows[:, 2].tolist(), first.tolist(), strict=True)
    ):
        questions[i] = fingerprint(query[a:b], q)
        titles[i] = sha256(query[x : y + 1]).digest()
    folds = questions.view(np.uint8).reshape(-1, 32)[:, 0] % FOLDS
    if at is not None:
        v = np.repeat(folds, rows[:, 1]).astype(np.int64)
        p = 2 * (len(keys) * v + query) + ~membership
        at += np.bincount(p, minlength=at.size).reshape(at.shape)
    return questions, titles, int(membership.sum())


def table(name, keys, ids, states):
    with np.load(bank.DIR / (name + ".npz"), allow_pickle=False) as data:
        rows = data["row"]
        valid = data["valid"]
        raw = data["cells"]
    assert raw.min() >= 0 and raw.max() < len(ids)
    assert np.all(rows[:, 4] >= 1)
    assert np.all(rows[:, 3] + rows[:, 4] == np.cumsum(rows[:, 4]))
    assert rows[0, 0] == 0 and np.all(rows[:, 0] + rows[:, 1] == np.cumsum(rows[:, 1]))
    assert len(raw) == rows[-1, 0] + rows[-1, 1] and rows[-1, 3] + rows[-1, 4] == len(valid)
    n = len(rows)
    qs = np.empty(n, dtype="V32")
    titles = np.empty_like(qs)
    count = 0
    for j in range(0, n, GROUP):
        batch = rows[j : j + GROUP]
        a = int(batch[0, 0])
        b = int(batch[-1, 0] + batch[-1, 1])
        lab = valid[batch[0, 3] : batch[-1, 3] + batch[-1, 4]]
        qs[j : j + GROUP], titles[j : j + GROUP], total = observe(
            states, keys, ids[raw[a:b]], lab, batch
        )
        count += total
    folds = qs.view(np.uint8).reshape(-1, 32)[:, 0] % FOLDS
    with (HOME / (name + ".npz")).open("xb") as f:
        np.savez(f, fold=folds, questions=qs, titles=titles)
    return dict(
        requests=n, occupied=len(raw), inside=count, folds=np.bincount(folds, minlength=FOLDS).tolist()
    )


def outside(states):
    pooled = states.sum(0)
    remaining = pooled[None] - states
    assert (remaining >= 0).all() and np.array_equal(remaining.sum(0), (FOLDS - 1) * pooled)
    return pooled, remaining


def verify(pin):
    if not pin or sha(PUBLIC) != pin:
        raise ValueError("Counters need an external digest")
    doc = read(PUBLIC)
    assert doc["bindings"] == authenticated()
    assert doc["files"] == {k: sha(HOME / k) for k in FILES}
    return doc


def main(pin):
    t = perf_counter()
    cg = cpu()
    assert pin == reader.PLAN and not PUBLIC.exists()
    pins = authenticated()
    with np.load(bank.DIR / "palette.npz", allow_pickle=False) as f:
        ink = f["ink"]
    keys, ids = canonical(ink)
    HOME.mkdir(parents=True, exist_ok=True)
    blocks = {}
    states = np.zeros((FOLDS, len(keys), 2), dtype=np.int64)
    for name in ("fit", "student", "dev"):
        blocks[name] = table(name, keys, ids, None if name == "dev" else states)
        print(name, blocks[name], round(perf_counter() - t, 2), flush=True)
    assert sum(blocks[d]["requests"] for d in ("fit", "student")) == 3705187
    pooled, remaining = outside(states)
    assert int(pooled.sum()) == sum(blocks[d]["occupied"] for d in ("fit", "student"))
    assert int(pooled[:, 0].sum()) == sum(blocks[d]["inside"] for d in ("fit", "student"))
    with (HOME / "counts.bin").open("xb") as dest:
        dest.write(reader.store_counts(keys, pooled))
    features = reader.signals(np.concatenate([remaining, pooled[None]], axis=0))
    with (HOME / "features.npz").open("xb") as dest:
        np.savez(dest, features=features[:, ids], states=states)
    ledger = reader.Ledger((HOME / "counts.bin").read_bytes())
    assert np.array_equal(ledger.encode(ink)[:, 256:], features[-1, ids])
    overlap = (pooled > 0).sum(-1)
    report = dict(
        bindings=pins,
        blocks=blocks,
        palette=len(ink),
        shapes=len(keys),
        observed=len(ledger.values),
        inside_only=int(((pooled[:, 0] > 0) & (overlap == 1)).sum()),
        both=int((overlap == 2).sum()),
        outside_only=int(((pooled[:, 1] > 0) & (overlap == 1)).sum()),
        bytes=(HOME / "counts.bin").stat().st_size,
        files={k: sha(HOME / k) for k in FILES},
        cost=receipt(cg, t),
    )
    assert report["cost"]["swap_bytes"] == 0
    write(PUBLIC, report)
    print(sha(PUBLIC), report["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
