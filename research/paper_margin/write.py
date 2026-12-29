"""Generate complete stop records and response files. No access to reference passages."""

from collections import Counter
from time import perf_counter
import sys
from zipfile import ZipFile

import torch

from equisymbol import leaf, paper_margin
from research.glyph_measure import write as w
from research.press_test import native
from . import study as s
from .study import c, g


def readers(desk, record):
    trained = w.trained([record["models"][m] for m in g.RUNS])
    old = w.readers(desk, trained)
    systems = {k: old[k] for k in s.ALL[:4]}
    for stage, canonical in (("crop", False), ("frame", True)):
        for seed in "12":
            q = old["flow" + seed]
            systems[stage + seed] = paper_margin.Optics(
                q.eye, q.method, q.stamp, canonical
            )
    assert tuple(systems) == s.ALL
    return systems


def cycle(i):
    ix = i % len(s.ALL)
    return s.ALL[ix:] + s.ALL[:ix]


def collect(desk, systems, data, source):
    rows = []
    saved = set()
    counts = Counter()

    def pack(f):
        with ZipFile(f, "w") as z, s.photos(data) as picture:
            pos = 0
            for item in source:
                encoded = {form: picture(item, form) for form in s.FORMS}
                for question in item["questions"]:
                    for form, raw in encoded.items():
                        for name in cycle(pos):
                            record, assets = w.run(
                                systems[name], desk, raw, item, question, form, name
                            )
                            native.emit(rows, z, saved, record, assets)
                            counts[name, record["status"]] += 1
                        pos += 1
                if item["i"] % 8 == 7:
                    print(item["i"] + 1, len(rows), len(saved), flush=True)

    files = {
        w.PACK: c.install(s.W / w.PACK, pack),
        w.LEDGER: c.rows(s.W / w.LEDGER, rows),
    }
    assert len(rows) == len(source) * 2 * len(s.FORMS) * len(s.ALL)
    return dict(
        calls=len(rows),
        files=files,
        entries=len(saved),
        statuses={k: {a: v for (m, a), v in counts.items() if m == k} for k in s.ALL},
    )


@torch.inference_mode()
def main(reservation):
    t, b = s.begin(
        "write",
        s.R / "write.py",
        s.PROGRAM,
        g.R / "write.py",
        g.R / "train.py",
        s.path("reservation"),
        gpu=True,
    )
    data, source = s.sources(reservation)
    d = g.read("write", s.PREVIOUS)
    b = b | d["bindings"]
    assert d["reservation"] == s.RESERVE
    w.f.setup(612333)
    first = g.old.old.energy()
    start = perf_counter()
    desk = leaf.restore("cuda", study=True)
    systems = readers(desk, d)
    torch.cuda.synchronize()
    loaded = perf_counter() - start
    start = perf_counter()
    for reader in systems.values():
        reader.read(
            desk,
            leaf.png(leaf.surface("从一幅图中取出答案。", True).picture),
            "问题是什么？",
        )
    torch.cuda.synchronize()
    warm = perf_counter() - start
    report = collect(desk, systems, data, source)
    assert all(w.f.fingerprint(q.eye) == q.stamp for q in systems.values())
    cost = g.old.board(first)
    assert torch.cuda.max_memory_allocated() < 23 << 30
    s.finish(
        "write",
        t,
        b,
        reservation=reservation,
        prior=s.PREVIOUS,
        n=len(source),
        reader=desk.stamp,
        load=loaded,
        warm=warm,
        board=cost,
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
