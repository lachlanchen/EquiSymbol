"""Release aggregate eligibility and exposure counts. Tapes stay in the local store."""

import sys
import numpy as np
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
from research.emit_stream_inline import cpu, receipt
from research import schedule_stream_visible as z
from research.stream_legend import sha, write


def record(root, k, info, c, method):
    for field, v in (("rows", info.rows), ("batch", info.batch)):
        np.save(root / (str(k) + "-" + field + ".npy"), v, allow_pickle=False)
    back = z.load_table(root, k)
    assert np.array_equal(back.batch, info.batch) and np.array_equal(back.rows, info.rows)
    label = c.kind[info.rows]
    stats = {}
    for j, name in enumerate(z.SOURCES):
        if method == "dev" and name == "illustrated":
            continue
        ids = info.rows[label == j]
        a = c.amounts(ids)
        count = 1 if method == "all" else z.BOOST.get(name, 0)
        if method == "dev":
            count = 1
        if count:
            assert np.unique(ids).size * count == len(ids)
        else:
            assert not len(ids)
        stats[name] = dict(passes=count, **a)
    amounts = info.describe()
    for key in ("actions", "inputs", "outputs", "requests"):
        assert sum(x[key] for x in stats.values()) == amounts[key]
    print("admitted", method, amounts, flush=True)
    return dict(method=method, totals=amounts, collections=stats)


def main(design, ordinary, illustrated):
    start = perf_counter()
    cg = cpu()
    if (
        z.TABLE.exists()
        or z.CARD.exists()
        or not __debug__
        or sha(z.DESIGN) != design
        or z.POLICY != design
        or ordinary != z.ACTIONS
    ):
        raise ValueError("Use new destination and registered design")
    z.books.certify(illustrated)
    z.plan.certify(ordinary)
    z.data.checked(z.plan.INDEX)
    book = z.data.strict()
    pins = {
        str(k): sha(k)
        for k in (
            z.DESIGN,
            z.books.OUT,
            z.plan.CARD,
            z.data.ROWS,
            z.data.TYPED,
            z.data.original.RELEASE,
            "research/prepare_stream_visible.py",
            "research/schedule_stream_visible.py",
            "research/stream_visible_training.py",
            "research/stream_episodes.py",
            "radial/stream_visible_reply.py",
            "radial/stream_visual_encoder.py",
            "research/stream_visual_pretraining.py",
        )
    }
    corpus = z.sheet("fit", book)
    validation = z.sheet("dev", book)
    skipped = corpus.groups() < 0
    rejected = {
        name: corpus.amounts(np.flatnonzero((corpus.kind == j) & skipped))
        for j, name in enumerate(z.SOURCES)
    }
    with TemporaryDirectory(dir=z.data.HERE, prefix="allocate-") as tmp:
        root = Path(tmp) / "private"
        root.mkdir()
        layers = []
        for i, method in enumerate(z.STAGES):
            plan = z.build(corpus, method, i)
            result = record(root, i, plan, corpus, method)
            if method == "all":
                assert len(plan.rows) + int(skipped.sum()) == len(corpus)
            layers.append(result)
        monitor = record(root, "dev", z.build(validation, "dev", 700), validation, "dev")
        assert all(sha(k) == v for k, v in pins.items())
        public = dict(
            design=design,
            ordinary=ordinary,
            illustrated=illustrated,
            bindings=pins,
            rejected=rejected,
            dev=monitor,
            stages=layers,
            seed=z.SEED,
            files={q.name: sha(q) for q in sorted(root.iterdir())},
            cost=receipt(cg, start),
        )
        root.rename(z.TABLE)
    write(z.CARD, public)
    print("batches", sha(z.CARD), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
