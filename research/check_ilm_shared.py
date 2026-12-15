"""One-core paired test of shared projected glyphs against actual visual reader states."""

from collections import Counter
from statistics import median
from time import perf_counter, perf_counter_ns
import os
import sys
import numpy as np

from research import check_ilm_grid as first
from research.emit_stream_inline import cpu, receipt
from research.emit_stream_horizon import sources, XQUAD, MLQA
from research.stream_legend import sha, read, write
from radial.ilm import shared, grid
from radial.ilm.forecast import PredictiveReader
from radial import continuous_page as native, stream_scroll as scroll

HOME = first.BASE / "reuse"
RESULT = HOME / "result.json"
FILES = (
    *first.CODE,
    "research/check_ilm_shared.py",
    "research/emit_stream_horizon.py",
    "radial/ilm/shared.py",
    "radial/stream_field_cpu.cpp",
    "radial/stream_glance_cpu.py",
    "radial/stream_thumbnail.cpp",
    "radial/stream_glance_cpu.cpp",
    "radial/continuous_page.py",
    "radial/stream_scroll.py",
)
FIELDS = ("torch", "project")
TIMES = ("single", "shared", "warm")
PASSES = 7


def verify_selection(ref, cache, q, erase, counts):
    truth = []

    def reference(a, b, scores):
        truth.append((a, b, scores))

    official = ref.predict(q, cache.cells, erased=erase, record=reference)[0]["aligned"]

    def same(a, b, scores):
        l0, r0, old = truth.pop(0)
        assert (a, b) == (l0, r0)
        assert np.array_equal(np.isfinite(old), np.isfinite(scores))
        assert np.all(np.isneginf(scores[~np.isfinite(old)]))
        active = np.isfinite(old)
        counts["windows"] += 1
        counts["legal"] += int(active.sum())
        counts["differing_scores"] += int(np.count_nonzero(old != scores))
        counts["max_drift"] = max(
            counts["max_drift"], float(np.max(np.abs(old[active] - scores[active])))
        )

    got = cache.select(q, erased=erase, record=same)
    assert not truth
    counts["requests"] += 1
    counts["address"] += int((got.left, got.right) == (official.left, official.right))
    counts["packet"] += int(got.packet == official.packet)
    counts["pixels"] += int(got.visual == official.visual)
    counts["maxima"] += int(got.score == official.score)
    assert got.visual == scroll.Address.receive(got.packet)[0].cells(cache.cells)


def equal(c):
    return c["requests"] == c["pixels"] == c["packet"] == c["address"]


def compare(x, y, words):
    peak = max(float(np.abs(u.cells.numpy() - v.cells.numpy()).max()) for u, v in zip(x, y, strict=True))
    assert all(u.coverage == v.coverage and u.windows == v.windows for u, v in zip(x, y, strict=True))
    errs = {}
    for n in first.STEPS:
        bounds = [(i * words // n, (i + 1) * words // n) for i in range(n)]

        def loss(pair):
            return float(grid.align(*(f.regions(bounds).double() for f in pair)))

        errs[str(n)] = abs(loss(x) - loss(y))
    return peak, errs


def sweep(actions, check):
    names = list(actions)
    scale = {k: [] for k in names}
    for i in range(-1, PASSES):
        order = names[::-1] if i % 2 == 1 else names
        for k in order:
            start = perf_counter_ns()
            v = actions[k]()
            dt = perf_counter_ns() - start
            check(k, v)
            del v
            if i >= 0:
                scale[k].append(dt)
    return scale


def timed(reader, ref, learned, source, original):
    counts = Counter()
    stats = []
    for (loc, p, qs), e in zip(first.cases(source), original, strict=True):
        tape = learned.stream(p).blind()
        query = [learned.stream(q).blind() for q in qs]
        assert (
            [x.fingerprint for x in query] == e["query"]
            and tape.fingerprint == e["fingerprint"]
            and loc == e["address"]
        )
        qv = [x.visual for x in query]
        view = reader.page(tape)
        for question in qv:
            for erased in (True, False):
                verify_selection(ref, view, question, erased, counts)

        def full():
            return tuple(grid.encode(learned, query, tape, kind=k) for k in ("whole", "erased"))

        def optimized():
            obs = reader.page(tape).fields(qv)
            return obs.grid("whole"), obs.grid("erased")

        known = full()
        test = optimized()
        error, loss = compare(known, test, len(tape))

        def verify_field(name, got):
            other = known if name == "torch" else test
            for a, b in zip(got, other, strict=True):
                assert (a.coverage, a.windows) == (b.coverage, b.windows) and np.array_equal(
                    a.cells.numpy(), b.cells.numpy()
                )

        fields = sweep(dict(torch=full, project=optimized), verify_field)

        def existing():
            return [ref.select(v, tape.cells) for v in qv]

        def shared(cached):
            block = view if cached else reader.page(tape)
            return [block.select(v) for v in qv]

        expect = existing()

        def same(name, got):
            assert all(
                g.packet == r.packet and g.visual == r.visual for g, r in zip(got, expect, strict=True)
            )

        price = sweep(
            dict(single=existing, shared=lambda: shared(False), warm=lambda: shared(True)), same
        )
        stats.append(
            dict(
                length=len(tape),
                queries=list(map(len, query)),
                unique=len(view.bank),
                bytes=view.learned_bytes,
                peak=error,
                loss=loss,
                times_ns=fields | price,
            )
        )
        print(source, len(stats), error, max(loss.values()), flush=True)
    typical = {}
    for name in (*FIELDS, *TIMES):
        typical[name] = median([median(page["times_ns"][name]) for page in stats]) / 1e6
    ratios = {}
    for baseline, new in (("torch", "project"), ("single", "shared"), ("single", "warm")):
        diff = [
            a - b
            for page in stats
            for a, b in zip(page["times_ns"][baseline], page["times_ns"][new], strict=True)
        ]
        ratios[new] = dict(
            median_gain_ms=median(diff) / 1e6,
            positive=sum(t > 0 for t in diff),
            trials=len(diff),
            ratio=typical[baseline] / typical[new],
        )
    return dict(verified=counts, summary_ms=typical, contrasts=ratios, pages=stats)


def main(plan, pin):
    t = perf_counter()
    c = cpu()
    assert __debug__ and len(os.sched_getaffinity(0)) == 1 and not RESULT.exists()
    assert sha(HOME / "protocol.md") == plan and sha(first.BASE / "result.json") == pin
    a = read(first.BASE / "result.json")
    files = {k: sha(k) for k in FILES}
    assert a["eligible"] and all(files[k] == v for k, v in a["pin"].items())
    start = perf_counter()
    lib = shared.library()
    mid = perf_counter()
    reader = shared.Reader.bundled()
    ref = native.Reader(reader.eye)
    stop = perf_counter()
    learned = PredictiveReader.bundled()
    learned.context
    assert learned.pin == a["model"] == sha(learned.path)
    prior = perf_counter()
    data = {
        name: timed(reader, ref, learned, name, entry["pages"]) for name, entry in a["pages"].items()
    }
    all_pages = [x for summary in data.values() for x in summary["pages"]]
    ok = (
        max(x["peak"] for x in all_pages) < 0.002
        and max(max(x["loss"].values()) for x in all_pages) < 0.005
    )
    panels = {}
    for collection, language, num, q, p in sources():
        key = collection + "/" + language
        result = panels.setdefault(key, Counter())
        model = reader.page(p)
        for erased in (False, True):
            verify_selection(ref, model, q, erased, result)
        if result["requests"] % 512 == 0:
            print(key, result["requests"], flush=True)
    assert sum(c["requests"] for c in panels.values()) == 6566
    valid = all(equal(z) for z in [*panels.values(), *(s["verified"] for s in data.values())])
    fast = {
        k: all(e["contrasts"][k]["median_gain_ms"] > 0 for e in data.values())
        for k in ("project", "shared", "warm")
    }
    cost = receipt(c, t)
    assert cost["seconds"] < 3600 and cost["swap_bytes"] == 0
    write(
        RESULT,
        dict(
            plan=plan,
            study=pin,
            source=files,
            model=learned.pin,
            xquad=XQUAD,
            mlqa=MLQA,
            device=next(iter(os.sched_getaffinity(0))),
            passes=PASSES,
            library=lib.digest,
            bytes=lib.bytes,
            compile=mid - start,
            restore=stop - mid,
            torch_restore=prior - stop,
            panels=panels,
            timed=data,
            answers=valid,
            geometry=ok,
            faster=fast,
            cost=cost,
        ),
    )
    print(sha(RESULT), valid, ok, fast, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
