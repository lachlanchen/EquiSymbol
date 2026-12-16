"""Accuracy of the returned physical intervals, with paired article-level uncertainty."""

from __future__ import annotations
from collections import defaultdict
import sys
from time import perf_counter
import numpy as np

from research import grade_stream_parallel as previous
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows
from . import verify, emit


PRIOR = "5ffa6541bc8c08e08393e7d6b8cb01a3d75e830cc8f667c5f7f03b9bc5a536d8"
RESULT = emit.PUBLIC / "result.json"
LEDGER = emit.PUBLIC / "grades.jsonl.gz"
NAMES = (*emit.NAMES, "more", "together", "pages")
TESTS = (
    ("predict", "direct"),
    ("predict", "displaced"),
    *((m, ref) for m in ("predict", "direct") for ref in ("more", "together", "pages")),
    *((m, m + emit.OFF) for m in emit.train.MODES),
)
MAIN = ("extra/same/en", "extra/same/zh", "development/original/zh")
SEED = 8127202
DRAWS = 10000
BASE = 40566178


def group(rows):
    out = defaultdict(list)
    for r in rows:
        scopes = [r["section"]]
        if r["section"] == "development":
            scopes.extend(s for s in ("screened", "article_screened") if r["exposure"][s])
        if r["section"] == "extra":
            scopes.append(r["panel"])
        for s in scopes:
            out[s + "/" + r["view"] + "/" + r["language"]].append(r)
    return out


def archive(records):
    assert sha(previous.RESULT) == PRIOR
    frozen = read(previous.RESULT)
    assert frozen["freeze"] == emit.PREVIOUS
    fields = ("section", "uid", "view", "language", "slot", "article", "sizes", "q_pixels", "p_pixels")
    for r, ref in zip(records, load_rows(previous.GRADES, frozen["ledger"]), strict=True):
        assert all(r[k] == ref[k] for k in fields)
        r["arms"].update({k: ref["arms"][k] for k in NAMES if k not in emit.NAMES})
        assert tuple(r["arms"]) == NAMES
    return frozen["ledger"]


def compare(y, names, docs, seed, reps=DRAWS):
    """Uniform resampling over articles. Each resampled question has one vote."""
    _, ids = np.unique(np.asarray(docs), return_inverse=True)
    nc = int(ids.max() + 1)
    size = np.bincount(ids)
    counts = np.zeros((nc, y.shape[1]), dtype=np.int64)
    np.add.at(counts, ids, y)
    rng = np.random.Generator(np.random.PCG64(seed))
    blocks = []
    for i in range(0, reps, 250):
        n = min(reps - i, 250)
        j = rng.integers(nc, size=(n, nc)) + np.arange(n)[:, None] * nc
        weights = np.bincount(j.reshape(-1), minlength=n * nc).reshape(n, nc)
        blocks.append((weights @ counts) / (weights @ size)[:, None])
    z = np.concatenate(blocks)
    return {k: y[:, j] for j, k in enumerate(names)}, {k: z[:, j] for j, k in enumerate(names)}


def delta(a, b, x, y):
    return dict(
        delta=float(a.mean() - b.mean()),
        wins=int((a > b).sum()),
        losses=int((a < b).sum()),
        interval=np.percentile(x - y, [2.5, 97.5]).tolist(),
    )


def summarize(ys, draws, docs, erased):
    total = len(docs)
    scores = {
        k: dict(
            correct=int(ys[k].sum()),
            fraction=float(ys[k].mean()),
            interval=np.percentile(draws[k], [2.5, 97.5]).tolist(),
        )
        for k in NAMES
    }
    tests = {a + "-" + b: delta(ys[a], ys[b], draws[a], draws[b]) for a, b in TESTS}
    erasures = {}
    if erased:
        for k in NAMES:
            other = k + "/erased"
            erasures[k] = dict(
                **delta(ys[k], ys[other], draws[k], draws[other]), removed=int(ys[other].sum())
            )
    return dict(
        questions=total, articles=len(set(docs)), scores=scores, contrasts=tests, erasure=erasures
    )


def array(rows):
    return np.asarray([[r["arms"][k]["exact"] for k in NAMES] for r in rows], dtype=np.int8)


def panel(items, erased, seed, dual, reps):
    y = array(items)
    names = list(NAMES)
    docs = [r["article"] for r in items]
    if erased:
        # DRCD erases a physical question before observation. In the two
        # MLQA rosters the original question is erased after observation.
        for intact, blank in zip(items, erased, strict=True):
            assert all(
                intact[key] == blank[key] for key in ("uid", "p_pixels", "article", "slot", "sizes")
            )
            assert (intact["q_pixels"] == blank["q_pixels"]) == (intact["section"] != "development")
        y = np.concatenate([y, array(erased)], axis=1)
        names.extend(k + "/erased" for k in NAMES)
    ys, draws = compare(y, names, docs, seed, reps)
    out = summarize(ys, draws, docs, bool(erased))
    if dual:
        assert docs[::2] == docs[1::2] and len(set(docs)) == len(docs) // 2
        assert all(x["slot"] == i % 2 for i, x in enumerate(items))
        good, bad = y[0::2] * y[1::2], (1 - y[0::2]) * (1 - y[1::2])
        rates, replicas = compare(good, names, docs[::2], seed, reps)
        out["both"] = summarize(rates, replicas, docs[::2], bool(erased))
        out["neither"] = {k: int(bad[:, j].sum()) for j, k in enumerate(NAMES)}
    return out, draws


def evaluate(rows, reps=DRAWS):
    groups = group(rows)
    assert [len(groups[k]) for k in MAIN] == [498, 705, 606]
    panels = {}
    primary = []
    rest = sorted(k for k in groups if k not in MAIN and "/erased/" not in k)
    for j, k in enumerate([*MAIN, *rest]):
        section, view, language = k.split("/")
        erased = (
            groups.get("/".join((section, "erased", language)))
            if view in ("same", "mixed", "original")
            else None
        )
        result, dist = panel(groups[k], erased, SEED + j, section == "mixed", reps)
        panels[k] = result
        if k in MAIN:
            primary.append(dist)
    means = {k: float(np.mean([panels[g]["scores"][k]["fraction"] for g in MAIN])) for k in NAMES}
    curves = {k: np.mean([d[k] for d in primary], axis=0) for k in NAMES}
    contrasts = {
        a + "-" + b: dict(
            delta=means[a] - means[b],
            interval=np.percentile(curves[a] - curves[b], [2.5, 97.5]).tolist(),
        )
        for a, b in TESTS
    }

    def limits(a, b):
        return contrasts[a + "-" + b]["interval"][0] > 0

    def retained(a, b):
        return all(panels[g]["contrasts"][a + "-" + b]["delta"] >= -0.03 - 1e-12 for g in MAIN)

    def uses_question(a):
        return all(panels[g]["erasure"][a]["interval"][0] > 0 for g in MAIN)

    p = dict(
        aligned=limits("predict", "direct"),
        specific=limits("predict", "displaced"),
        retention=retained("predict", "direct"),
        erasure=uses_question("predict"),
    )
    d = dict(
        improvement=limits("direct", "more"),
        retention=retained("direct", "more"),
        erasure=uses_question("direct"),
    )
    cost = {}
    for k in ("direct", "predict"):
        per = {g: panels[g]["contrasts"][k + "-pages"]["interval"][0] >= -0.03 - 1e-12 for g in MAIN}
        cost[k] = dict(per_panel=per, comparable=all(per.values()) and 100 * emit.train.COUNT <= BASE)
    decision = dict(
        prediction=all(p.values()),
        architecture=all(d.values()),
        predict=p,
        direct=d,
        parameters_ratio=BASE / emit.train.COUNT,
        quality_at_100x=cost,
    )
    return dict(panels=panels, macro=means, contrasts=contrasts, decision=decision)


def code():
    return {
        k: sha(k)
        for k in sorted(
            {*previous.FILES, "research/answer_prediction/grade.py", "research/grade_stream_parallel.py"}
        )
    }


def main(pin, proof):
    t = perf_counter()
    c = cpu()
    if not __debug__ or RESULT.exists() or LEDGER.exists():
        raise FileExistsError(RESULT)
    spec, items = verify.checked(pin, proof)
    before = code()
    assert sha(emit.prior.FREEZE) == emit.PREVIOUS
    rows = list(previous.outcomes(items, read(emit.prior.FREEZE), {}))
    assert len(rows) == spec["requests"] == 6752
    controls = archive(rows)
    result = evaluate(rows)
    h = save_rows(LEDGER, rows)
    assert list(load_rows(LEDGER, h)) == rows and before == code() and pin == sha(emit.FREEZE)
    write(
        RESULT,
        dict(
            **result,
            answers=pin,
            proof=proof,
            controls=controls,
            prior=PRIOR,
            seed=SEED,
            draws=DRAWS,
            ledger=h,
            code=before,
            cost=receipt(c, t),
        ),
    )
    print(result["decision"], sha(RESULT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
