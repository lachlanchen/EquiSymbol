"""Train one contrastive page score from TRAIN photos grouped by content."""

from collections import defaultdict
from time import perf_counter
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp

from equisymbol.document_eye import index as ix, observe
from research.document_eye import streams, atlas
from . import study as b
from .study import c, z

WIDTH = 128
COEF = 1e-4
MODELS = "shelf.json"


def loss(w, x, labels):
    scores = x @ w
    which = np.arange(len(labels)), labels
    raw = float((logsumexp(scores, axis=1) - scores[which]).mean())
    p = softmax(scores, axis=1)
    p[which] -= 1.0
    gradient = (p.ravel() @ x.reshape(-1, len(w))) / len(labels) + COEF * w
    return raw + 0.5 * COEF * (w @ w), gradient


def fit(x, labels, indices):
    start = perf_counter()
    features = x.reshape(-1, ix.DIM)
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale == 0] = 1.0
    features = (x - mean) / scale
    retained = np.ascontiguousarray(features[:, :, indices])
    init = np.zeros(len(indices), dtype=float)
    baseline, _ = loss(init, retained, labels)
    result = minimize(
        loss,
        init,
        args=(retained, labels),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 300, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not result.success and result.nit < 300:
        raise ArithmeticError(str(result.message))
    vector = np.zeros(ix.DIM)
    vector[list(indices)] = result.x
    model = ix.Ranker(mean, scale, vector)
    logits = model.scores(x)
    assert np.isfinite(logits).all() and result.fun <= baseline + 1e-9
    return model, dict(
        initial=float(baseline),
        objective=float(result.fun),
        gradient=float(abs(result.jac).max()),
        iterations=int(result.nit),
        converged=bool(result.success),
        train_top1=int((np.argmax(logits, axis=1) == labels).sum()),
        fitted=len(indices),
        seconds=perf_counter() - start,
    )


def grouped(units, width=WIDTH):
    mapping = defaultdict(list)
    for j, u in enumerate(units):
        mapping[u["sha"]].append(j)
    order = sorted(mapping, key=lambda key: c.digest("reading-library/v1/" + key))
    if len(order) < width:
        raise ValueError("Not enough distinct pages")
    for i in range(0, len(order), width):
        focus = order[i : i + width]
        all_keys = focus + order[: width - len(focus)]
        assert len(set(all_keys)) == width
        yield (
            [mapping[k][0] for k in all_keys],
            [(j, answer) for answer, k in enumerate(focus) for j in mapping[k]],
        )


def training(rec):
    start = perf_counter()
    src = z.read("patches", rec["original"])
    units = list(z.lines(rec, streams.PAGES))
    codes = atlas.as_map(src, atlas.QUESTIONS, "<i4", (-1,))
    ink = atlas.as_map(rec, streams.SENSE, "<f4", (-1, observe.CHANNELS))

    def page(i):
        r = units[i]
        data = ink[r["visual"] : r["visual"] + r["seen"]]
        assert c.digest(data.tobytes()) == r["stream"]
        return data

    def question(i):
        r = units[i]
        return observe.sharp(codes[r["ask"] : r["ask"] + r["q"]])

    features = np.zeros((len(units), WIDTH, ix.DIM), np.float64)
    labels = np.full(len(units), -1, int)
    count = pages = work = 0
    timing = []
    for numbers, queries in grouped(units):
        now = perf_counter()
        index = ix.Index.build(page(j) for j in numbers)
        mid = perf_counter()
        for k, correct in queries:
            assert labels[k] == -1 and units[k]["sha"] == units[numbers[correct]]["sha"]
            features[k], cost = index.features(question(k))
            work += cost["visits"]
            labels[k] = correct
            count += 1
        pages += len(numbers)
        timing.append((mid - now, perf_counter() - mid))
        if len(timing) % 8 == 1:
            print(count, "queries", round(perf_counter() - start, 2), "s", flush=True)
    assert count == len(units) == rec["counts"]["questions"] and labels.min() >= 0
    assert np.isfinite(features).all()
    return (
        features,
        labels,
        dict(
            groups=len(timing),
            width=WIDTH,
            entries=pages,
            photos=len({u["sha"] for u in units}),
            questions=count,
            empty=sum(not u["seen"] for u in units),
            visits=work,
            indexing_s=sum(d[0] for d in timing),
            question_s=sum(d[1] for d in timing),
            seconds=perf_counter() - start,
            features=c.digest(features.data),
            labels=c.digest(labels.data),
        ),
    )


def main(roster, streams_pin, package_pin):
    tick, pins = b.start(
        "fit",
        b.path("roster"),
        b.R / "fit.py",
        z.path("streams"),
        z.path("patches"),
        z.path("package"),
        z.R / "streams.py",
        z.R / "atlas.py",
        b.S / "observe.py",
    )
    enrolled = b.read("roster", roster)
    assert enrolled["n"] == b.N and enrolled["prior"] == b.PRIOR
    rec = z.read("streams", streams_pin)
    package = z.read("package", package_pin)
    assert rec["calibration"] == package["calibration"]
    features, labels, counts = training(rec)
    models, statistics = {}, {}
    for key, keep in ix.ORDER.items():
        model, info = fit(features, labels, keep)
        models[key] = model.record()
        statistics[key] = info
        print(key, info, flush=True)
    asset = dict(
        format="EquiSymbol/Shelf/1",
        reader=package["files"]["page-reader-v1.json"],
        models=models,
    )
    out = c.save(b.W / MODELS, asset)
    restored = c.read(b.W / MODELS, out)
    for k, v in restored["models"].items():
        headline = ix.Ranker.from_record(v).scores(features).argmax(axis=1)
        assert int(sum(headline == labels)) == statistics[k]["train_top1"]
    b.publish(
        "fit",
        tick,
        pins,
        roster=roster,
        streams=streams_pin,
        package=package_pin,
        counts=counts,
        training=statistics,
        files={MODELS: out},
        bytes=(b.W / MODELS).stat().st_size,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
