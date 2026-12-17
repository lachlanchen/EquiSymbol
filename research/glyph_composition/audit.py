"""Independent check of all visual minibatches for one training pass."""

from time import perf_counter
import numpy as np

from equisymbol.visible_spans import Table
from research.stream_legend import sha, write
from research.emit_stream_inline import cpu, receipt
from . import source as d, material as m


TRAIN = "c887eced44e3586e6635bd38326774140cfdf3f384de5661dbee9b6cfa13858a"
OUT = d.OUT / "schedule.json"


def inspect(data, c, p):
    batch = data(p)
    source = data.source.numpy()
    obs = data.observation.numpy()
    r = c.records[p.ids]
    rows = np.repeat(np.arange(len(r)), r[:, 4])
    j = np.arange(len(rows)) - np.repeat(r[:, 4].cumsum() - r[:, 4], r[:, 4])
    valid = batch.valid.numpy()
    live = batch.live.numpy()
    assert live.sum() == len(rows) == p.steps and live[rows, j].all()
    assert np.array_equal(valid.sum(1), r[:, 3]) and valid.sum() == p.marks
    b = np.repeat(np.arange(len(r)), r[:, 3])
    pos = np.arange(p.marks) - np.repeat(r[:, 3].cumsum() - r[:, 3], r[:, 3])
    src = source[r[b, 0] + pos]
    assert np.array_equal(batch.obs.numpy()[b, pos], obs[src])
    assert len(np.flatnonzero(batch.obs.numpy()[~valid])) == 0
    width, first, one, count = c.events[r[rows, 1] + j].T
    assert np.array_equal(batch.width.numpy()[rows, j], width)
    assert np.array_equal(batch.literal.numpy()[rows, j], data.literal.numpy()[one])
    assert np.array_equal(batch.count.numpy()[rows, j], count)
    assert np.array_equal(width == 0, r[rows, 4] == j + 1)
    # Recover complete ordered position lists by stitching consecutive
    # examples' original occurrence records, without using their pack logic.
    rep = np.repeat(np.arange(len(count)), count)
    col = np.arange(len(rep)) - np.repeat(count.cumsum() - count, count)
    offsets = (
        r[:, 2]
        - count.cumsum()[r[:, 4].cumsum() - 1]
        + np.add.reduceat(count, r[:, 4].cumsum() - r[:, 4])
    )
    expected = data.occurrences.numpy()[offsets[rows[rep]] + np.arange(len(rep))]
    assert np.array_equal(batch.starts.numpy()[rows[rep], j[rep], col], expected)
    assert np.array_equal(expected[col == 0], first[count > 0])
    assert np.all(expected + width[rep] <= r[rows[rep], 3])
    keep = width > 0
    rr = rows[keep]
    xx = r[rr, 0] + np.maximum(first[keep], 0)
    last = width[keep] - 1
    k = np.stack([xx, xx + last // 3, xx + (2 * last) // 3, xx + last], 1)
    v = source[k]
    use = first[keep] < 0
    v[use] = one[keep][use, None]
    assert np.array_equal(batch.history.numpy()[rr, j[keep]], obs[v])
    return len(rep)


def audit():
    t = perf_counter()
    cg = cpu()
    if OUT.exists():
        raise FileExistsError(OUT)
    d.verify(TRAIN)
    c = m.Course()
    data = m.Material(c, "cpu")
    schedule = []
    for i in range(m.PASSES):
        batches = c.epoch(i)
        meta = dict(
            epoch=i + 1,
            count=len(batches),
            order=m.digest(batches),
            requests=sum(len(p.ids) for p in batches),
            marks=sum(p.marks for p in batches),
            events=sum(p.steps for p in batches),
            padded=sum(len(p.ids) * p.n for p in batches),
        )
        if i == 0:
            hits = sum(inspect(data, c, p) for p in batches)
            assert hits == 13344412
        assert (meta["requests"], meta["marks"], meta["events"]) == (129440, 59966875, 1027331)
        schedule.append(meta)
    assert len(set(r["order"] for r in schedule)) == len(schedule)
    # Size only. First 64 articles from each task in storage order.
    palette = np.load(d.DATA / "palette.npy").tolist()
    src = data.source.numpy()
    lengths = {}
    for kind in range(9):
        sizes = []
        repeats = []
        unique = []
        for a, _, _, n, _, _ in c.records[c.records[:, -1] == kind][:64]:
            cuts, left, right = Table(src[a : a + n].tolist(), palette).index
            repeats.append(len(left))
            unique.append(len(cuts))
            sizes.append(int(n * (n - 1) // 2))
        lengths[kind] = dict(
            inputs=len(sizes), all=sum(sizes), repeated=sum(repeats), classes=sum(unique)
        )
    cost = receipt(cg, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    document = dict(
        bindings={
            "inputs": TRAIN,
            "code": {
                str(p): sha(p)
                for p in (
                    d.CODE / "audit.py",
                    d.CODE / "material.py",
                    "equisymbol/glyph_composition.py",
                    "equisymbol/visible_spans.py",
                )
            },
        },
        first_pass_positions=hits,
        schedule=schedule,
        intervals=lengths,
        cost=cost,
    )
    write(OUT, document)
    print("packed", hits, cost, sha(OUT))


if __name__ == "__main__":
    audit()
