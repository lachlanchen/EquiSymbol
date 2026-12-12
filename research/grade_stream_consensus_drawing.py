"""Grade the original frames. The material rejection and proposal count both matter."""

from time import perf_counter
from zipfile import ZipFile
from collections import defaultdict
import sys
import numpy as np

from research.emit_stream_consensus_drawing import (
    PANELS,
    PLAN,
    OPTICS,
    TRACER,
    FREEZE,
    WORK,
    OUT,
    keys,
    paths,
    cpu,
    receipt,
    sha,
    write,
    donors,
    stamp,
    restore,
)
from research.grade_stream_consensus import (
    RESULT as CONSENSUS,
    TEMP as TEMPORARY,
    routing,
    GATE,
    GUARD,
    verify,
)
from research.grade_stream_whole_drawing import (
    soft,
    comparison,
    SEED,
    RESULT as FIRST,
    SCORES as ORIGINAL,
    CROP,
    ROOT,
    take,
    arrays,
    panel,
    rows,
    hits,
    dice,
    Folio,
    load_rows,
    save_rows,
)

SOURCES = "de9f41542e144f025f468a04df21f976cd3ae4065f0c1355f19240b25a343602"
ARCHIVE = "da0ac1ba1a709bd2e38bdf3e3f1f41a2b80eaebd22529f959904f376acc36b96"
CAMERA = "009d0cdc173cd4c33ac6f46f592c1a92948b03efc7514f813f5a7b7b010637cb"
RESULT = OUT / "result.json"
SCORES = WORK / "scores.jsonl.gz"


def effects(now, past):
    if not np.array_equal(now[:, 0], past[:, 0]):
        raise ValueError("mismatched denominators")

    def diff(n, b):
        return soft(n)[..., 0] - soft(b)[..., 0]

    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = []
    for _ in range(100):
        ix = rng.integers(len(now), size=(100, len(now)))
        draws.append(diff(now[ix].sum(1), past[ix].sum(1)))
    return dict(
        change=float(diff(now.sum(0), past.sum(0))),
        ci=np.quantile(np.concatenate(draws), [0.025, 0.975]).tolist(),
    )


def grade(k, info, data, meta, loc, gate, prev, store, art):
    first = store["panels"][k]
    cells = panel(store["source"], k)
    labels = {p.index: i for i, p in enumerate(cells)}
    assert len(labels) == len(cells)
    truth = take(art, cells, "facsimile") == 0
    assert sha(ROOT.parent / (k + "-image.npz")) == first["arrays"]
    with np.load(ROOT.parent / (k + "-image.npz"), allow_pickle=False) as base:
        supplied = dice(base["brush"], truth)
    archive, tables = paths(k)
    assert sha(archive) == meta["original_and_prediction"] and sha(tables) == meta["arrays"]
    with np.load(tables, allow_pickle=False) as t:
        sizes = t["counts"]
        brush = t["brush"]
        assert stamp(brush) == meta["ink"] and np.array_equal(donors(sizes), t["donor"])
        masks = (brush, t["base"], brush[t["donor"]])
    tally = []
    evaluations = []
    seen = set()
    idx = 0
    references = rows(info, k, "reference")
    with ZipFile(archive) as z:
        index = defaultdict(list)
        for name in z.namelist():
            kind, ordinal, file = name.split("/")
            index[kind, int(ordinal)].append(name)

        def load(kind, j):
            return Folio.join(z.read(name) for name in index[kind, j])

        for j, (row, offer, expected, q, accepted) in enumerate(
            zip(references, data, sizes, loc, gate, strict=True)
        ):
            ids = [labels[r["address"]] for r in row["sites"]]
            assert row["piece"] == q["piece"] == offer["sample"]["piece"]
            assert not seen.intersection(ids) and all(cells[a].piece == row["piece"] for a in ids)
            assert accepted["key"] == offer["sample"]["raw"]
            seen.update(ids)
            n = int(expected)
            assert n == len(offer["camera"]["rects"])
            pairs = hits(row, offer["camera"])
            if pairs != q["camera"]:
                raise ValueError("different assignment")
            if n:
                assert load("original", j).fingerprint == offer["camera"]["original"]
                out = load("prediction", j)
                assert np.array_equal(
                    np.stack([v.pixels()[:, :, 0] == 0 for v in out.cells]), brush[idx : idx + n]
                )
            else:
                assert not index["prediction", j] and not index["original", j]
            matches = pairs["edges"]
            sums = np.zeros(4)
            linked = []
            if matches:
                a, b, _ = zip(*matches, strict=True)
                ix = np.array(ids)[list(a)]
                jy = idx + np.asarray(b)
                v = [dice(m[jy], truth[ix]) for m in masks] + [supplied[ix]]
                sums = np.stack(v).sum(1)
                linked = [list(x) for x in zip(a, b, *(e.tolist() for e in v), strict=True)]
            ok = bool(offer["admitted"] and accepted["decision"])
            row_score = [len(ids), n, len(matches), int(ok), *sums.tolist()]
            evaluations.append(row_score)
            tally.append(dict(part=k, ordinal=j, whole=row_score, linked=linked))
            idx += n
    if idx != len(brush) or len(seen) != len(truth):
        raise ValueError("incomplete roster")
    matrix = np.array(evaluations, dtype=np.float64)
    past = np.array([r["whole"] for r in prev], dtype=np.float64)
    result = dict(
        all=comparison(matrix, False),
        automatic=comparison(matrix, True),
        improvement=effects(matrix, past),
    )
    return result, tally


def main(pin):
    start = perf_counter()
    cg = cpu()
    release = verify(FREEZE, pin)
    if (
        RESULT.exists()
        or SCORES.exists()
        or release["code"] != keys()
        or PLAN != release["plan"]
        or sha(OUT / "plan.md") != PLAN
    ):
        raise ValueError("release")
    previous = verify(FIRST, ARCHIVE)
    detector = verify(CONSENSUS, CAMERA)
    reference = verify(OUT.parents[2] / "result.json", SOURCES)
    art = verify(CROP, reference["freeze"])
    assert release["fit"] == TRACER == art["fit"] and release["camera"] == OPTICS == detector["freeze"]
    assert detector["gate"] == GUARD
    info, data = restore(OPTICS)
    decisions, _, _ = routing(verify(GATE, GUARD)["freeze"])
    camera = list(load_rows(TEMPORARY / "grades.jsonl.gz", detector["rows"]))
    prev = list(load_rows(ORIGINAL, previous["ledger"]))
    truth = arrays(("facsimile",))["facsimile"]
    observations = []
    results = {}
    for k in PANELS:

        def subset(r):
            return [v for v in r if v["part"] == k]

        result, detail = grade(
            k,
            info,
            data[k],
            release["panels"][k],
            subset(camera),
            decisions[k],
            subset(prev),
            art,
            truth,
        )
        assert result["automatic"]["matched"] == detector["parts"][k]["scales"]["after_both"]["matched"]
        results[k] = result
        observations.extend(detail)
        print(k, result, flush=True)
    chosen = bool(reference["paired_pass"] and all(v["all"]["accepted"] for v in results.values()))
    active = bool(
        detector["automatic"]
        and reference["paired_pass"]
        and all(v["automatic"]["accepted"] for v in results.values())
    )
    write(
        RESULT,
        dict(
            plan=PLAN,
            freeze=pin,
            measurement=sha("research/grade_stream_whole_drawing.py"),
            code=sha(__file__),
            previous=ARCHIVE,
            reference=SOURCES,
            detector=CAMERA,
            seed=SEED,
            draws=10000,
            results=results,
            requested=chosen,
            automatic=active,
            ledger=save_rows(SCORES, observations),
            cost=receipt(cg, start),
        ),
    )
    print(sha(RESULT), chosen, active)


if __name__ == "__main__":
    main(*sys.argv[1:])
