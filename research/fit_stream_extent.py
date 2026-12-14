"""An independent likelihood fit over recorded image-interval scores. No inference."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from radial.stream_extent import Correction, features, spacing
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows

ROOT = Path("evidence/stream-v1/page-encoder/extent/")
PLAN = ROOT / "protocol.md"
OUT = ROOT / "fit.json"
PIN = "5b53c0aeb5af498f9368539696e600c38eaf9f938c6e496a07697c5d3fec6751"
PANEL = "88123410c809c6963e2e229edb4083029f119b58dce4bb35c377d892d9f5dff9"
PREV = "ad908bb63f0d7a9870217044a6e93b6ac8d5e6a404201192b33c6424e468c2dc"
FROZEN = "9150ba1d7c2003e80d89db6a872fbdccfc07a5b817c37d247f0451c703de708a"
CODE = ("research/fit_stream_extent.py", "radial/stream_extent.py")


def binding():
    if not __debug__ or sha(PLAN) != PIN:
        raise ValueError("Unrecognized method")
    return dict(plan=PIN, result=PREV, panel=PANEL, outputs=FROZEN, files={f: sha(f) for f in CODE})


@dataclass
class Example:
    doc: str
    index: int
    lang: str
    track: str
    blank: float
    scores: np.ndarray
    positions: tuple
    physical: str
    arms: dict
    photo: object


def archived(*, track=None):
    from research import grade_stream_page_quotation as g

    old = g.old
    assert sha(g.OUT) == PREV and read(g.OUT)["freeze"] == FROZEN
    assert (
        sha(old.sources.REPORT) == PANEL
        and sha(old.sources.KEY) == read(old.sources.REPORT)["references"]
    )
    sources = old.sources.inputs(PANEL)
    refs = read(old.sources.KEY)
    prior = load_rows(g.LEDGER, read(g.OUT)["ledger"])
    freeze, answers = g.trial.validate(FROZEN)
    _, joint = g.trial.lexicon()
    pages = {}
    face = old.marks.Face("eval")
    with (g.trial.FOLDER / "pages.logits").open("rb") as fin:
        for i, (output, row) in enumerate(zip(answers, prior, strict=True)):
            assert row["index"] == output["index"] == i and row["view"] == output["view"]
            m = output["sizes"][1]
            assert m == row["length"]
            raw = fin.read(m * g.W * 4)
            assert sha256(raw).hexdigest() == output["scores"]["pages"]
            if row["view"] != "mixed" or (track is not None and row["task"] != track):
                continue
            doc = row["doc"]
            source = sources[doc]
            assert source["track"] == row["task"] and source["language"] == row["lang"]
            assert doc == source["index"] == refs[doc]["index"]
            if doc not in pages:
                p = old.marks.paint(
                    joint, face, source["key"], "mixed", source["context"]
                ).strip_labels()
                pages[doc] = p, spacing(p)
            p, blend = pages[doc]
            assert p.fingerprint == output["p_pixels"] and m == len(p)
            pos = g.earlier.occurrences(source["context"], refs[doc]["labels"][row["slot"]])
            gold = tuple((i, j) for i, j in pos if j - i <= g.W)
            assert gold
            original = output["arms"]["pages"]
            g.verify_score(raw, m, original)
            a, b = original["left"], original["right"]
            previous = row["arms"]["pages"]
            assert previous["left"] == a and previous["answer_length"] == b - a
            assert p.take(range(a, b)).fingerprint == previous["sha256"] == original["sha256"]
            assert ((a, b) in gold) == previous["literal"] == previous["exact"]
            yield Example(
                str(doc),
                i,
                row["lang"],
                row["task"],
                blend,
                np.frombuffer(raw, "<f4").reshape(m, g.W),
                gold,
                p.fingerprint,
                output["arms"],
                p,
            )
        assert not fin.read(1)


@dataclass
class Batch:
    base: np.ndarray
    x: np.ndarray
    y: np.ndarray
    fraction: float


def matrix(x):
    z, feat = features(x.scores)
    mask = np.isfinite(z)
    idx = np.zeros_like(mask)
    for i, j in x.positions:
        idx[i, j - i - 1] = True
        assert mask[i, j - i - 1]
    y = np.flatnonzero(idx[mask])
    assert len(y) > 0
    return Batch(z[mask], feat[mask], y, x.blank)


def objective(beta, data):
    """Strictly convex on the correction coefficients, with a common shortcut score."""
    d = len(beta) // 2
    assert d in (2, 5) and 2 * d == len(beta)
    total = 0.0
    grad = np.zeros_like(beta)
    for item in data:
        u = item.fraction
        x = item.x[:, :d]
        v = (1 - u) * beta[:d] + u * beta[d:]
        z = item.base + x @ v
        peak = z.max()
        p = np.exp(z - peak)
        mass = p.sum()
        total += peak + np.log(mass) - z[item.y].mean()
        delta = (p @ x) / mass - x[item.y].mean(0)
        grad[:d] += (1 - u) * delta
        grad[d:] += u * delta
    return float(total / len(data) + 0.005 * (beta @ beta)), grad / len(data) + 0.01 * beta


def fit(data, d):
    init = np.zeros(2 * d)
    initial, _ = objective(init, data)
    result = minimize(
        objective,
        init,
        args=(data,),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-8, "ftol": 1e-15, "maxiter": 200, "maxls": 50},
    )
    loss, g = objective(result.x, data)
    top = float(abs(g).max())
    if not bool(result.success) or top >= 0.0001 or not np.isfinite(loss) or loss > initial + 1e-12:
        raise RuntimeError(f"Fit did not converge: {result.message}, max gradient {top}")
    model = Correction(tuple(result.x))
    return dict(
        coefficients=list(model.coefficients),
        initial=initial,
        regularized_loss=loss,
        gradient_norm_inf=top,
        iterations=int(result.nit),
        calls=int(result.nfev),
    )


def gradient_check(data):
    points = data[:3] + data[-3:]
    b = np.random.default_rng(9320).normal(0, 0.05, 10)
    delta = 1e-5
    g = objective(b, points)[1]

    def score(b):
        return objective(b, points)[0]

    estimated = np.array([(score(b + v) - score(b - v)) / (2 * delta) for v in np.eye(len(b)) * delta])
    error = float(np.max(abs(g - estimated)))
    assert error < 1e-7
    return error


def main():
    from research.emit_stream_inline import cpu, receipt

    start = perf_counter()
    cg = cpu()
    spec = binding()
    if OUT.exists():
        raise FileExistsError(OUT)
    samples = list(archived(track="new"))
    assert len(samples) == 344 and len({x.doc for x in samples}) == 172
    stored = [matrix(x) for x in samples]
    print(len(stored), sum(len(d.base) for d in stored), "legal positions", flush=True)
    sanity = gradient_check(stored)
    models = {}
    for arm, d in (("length", 2), ("nested", 5)):
        before = perf_counter()
        entry = fit(stored, d)
        models[arm] = entry | dict(seconds=perf_counter() - before)
        print(arm, entry, flush=True)
    info = dict(
        bindings=spec,
        models=models,
        rows=[
            dict(
                index=x.index,
                doc=x.doc,
                lang=x.lang,
                source=x.physical,
                spacing=x.blank,
                labels=len(x.positions),
            )
            for x in samples
        ],
        gradient_check=sanity,
        cost=receipt(cg, start),
    )
    write(OUT, info)
    print(sha(OUT))


if __name__ == "__main__":
    main()
