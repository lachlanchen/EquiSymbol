"""One global, supervised plate decision before running the fixed local reader."""

from pathlib import Path
from collections import Counter
import os
import resource
import time

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from radial.stream_routing import views, preview, WIDTH, SIDE, PageGate
from research.stream_book_routing import OUT, roster, acquire, sha, write, SOURCES
from research.review_stream_routing import CLOSED
from research.train_stream_column import links as column_links, validated_fit

SOURCE = "3aab2ab9e11e3d12b01f2a2d90435ef158c4ccde96b5fb85f8422af5b7ab139e"
ANNOTATIONS = "5cbae45276076ee57569e59884334ce3d01dc5b2e0b8b5b0d55604cac14ca90b"
SUBJECT = "abe7e176d15defb30fb891adfa20638d863ca1f3fcd03d7ca2273f73ef8d338a"
FIT = OUT / "fit.json"
WEIGHT = OUT / "gate.npz"
PENALTY = (1e-5, 1e-4, 0.001, 0.01)
SEED = 9368022


def links():
    if sha(SOURCES) != SOURCE or sha(CLOSED) != ANNOTATIONS:
        raise ValueError("Unexpected source or reference inventory")
    validated_fit(SUBJECT)
    files = [
        Path("research/train_stream_routing.py"),
        Path("radial/stream_routing.py"),
        Path("tests/test_stream_routing.py"),
        OUT / "study.md",
        OUT / "features.md",
        SOURCES,
        CLOSED,
    ]
    return {**column_links(), **{str(f): sha(f) for f in files}}


def augment(g, ratio, rng):
    s = rng.uniform(0.96, 1.095)
    matrix = cv2.getRotationMatrix2D((SIDE / 2, SIDE / 2), rng.uniform(-2, 2), s)
    matrix[:, 2] += rng.uniform(-5, 5, size=2)
    field = cv2.warpAffine(g, matrix, (SIDE, SIDE), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if rng.random() < 0.45:
        field = cv2.GaussianBlur(field, (3, 3), rng.uniform(0.25, 0.95))
    field = field * rng.uniform(0.78, 1.15) + rng.normal(0, 0.012, field.shape).astype("f4")
    return field.clip(0, 1), ratio


def design(part):
    if part not in ("fit", "dev"):
        raise ValueError("No held pages")
    rng = np.random.default_rng(SEED)
    feats = []
    labels = []
    pages = roster(part, SOURCE)
    for rec in pages:
        page, ratio = preview(acquire(rec))
        plate = int(rec["positive_source"])
        n = (4 if plate else 1) if part == "fit" else 0
        for j in range(n + 1):
            g, r = augment(page, ratio, rng) if j else (page, ratio)
            feats.append(views(g, r))
            labels.append([plate, 0, 0, 0])
    return (
        np.vstack(feats),
        np.array(labels, dtype="f8").ravel(),
        dict(
            pages=len(pages),
            views=4 * len(feats),
            positives=sum(i[0] for i in labels),
            sources=Counter(r["book"] for r in pages),
        ),
    )


def objective(w, x, y, penalty):
    v = x @ w
    u = 0.5 * np.where(y > 0, 1 / y.sum(), 1 / (len(y) - y.sum()))
    reg = w.copy()
    reg[-1] = 0.0
    return float(u @ (np.logaddexp(0.0, v) - y * v) + 0.5 * penalty * (reg @ reg)), (
        u * (expit(v) - y)
    ) @ x + penalty * reg


def rate(scores, y, p, threshold):
    z = scores.reshape(-1, 4)
    peak = z.max(1)
    chosen = z.argmax(1)
    accept = peak >= threshold
    pos = y.reshape(-1, 4)[:, 0] == 1
    correct = accept & (chosen == 0)
    false = int(accept[~pos].sum())
    return dict(
        threshold=float(threshold),
        penalty=float(p),
        correct=int(correct[pos].sum()),
        false=false,
        missed=int((~accept & pos).sum()),
        rotated=int((accept & (chosen != 0) & pos).sum()),
        positive=int(pos.sum()),
        negative=int((~pos).sum()),
        qualifies=bool(100 * false <= int((~pos).sum())),
    )


def key(r):
    return (r["correct"] / r["positive"], -r["false"], r["threshold"], r["penalty"])


def main():
    if FIT.exists() or WEIGHT.exists():
        raise FileExistsError("Keep the earlier selection")
    start = time.monotonic()
    c0 = time.process_time()
    cv2.setNumThreads(1)
    pins = links()
    x, y, fit = design("fit")
    q, g, dev = design("dev")
    print(x.shape, q.shape, fit, dev, flush=True)
    assert x.shape[1] == q.shape[1] == WIDTH
    states = {}
    grid = []
    logs = []
    for p in PENALTY:
        res = minimize(
            objective,
            np.zeros(WIDTH),
            args=(x, y, p),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 140, "gtol": 1e-9, "ftol": 1e-12},
        )
        if res.status not in (0, 1) or not np.isfinite(res.x).all() or not np.isfinite(res.fun):
            raise ValueError(res.message)
        states[p] = res.x
        logs.append(
            dict(
                updates=res.nit,
                converged=bool(res.success),
                cost=float(res.fun),
                norm=float(np.linalg.norm(res.x)),
                gradient=float(np.linalg.norm(res.jac)),
                penalty=p,
            )
        )
        pred = expit(q @ res.x)
        grid.extend(rate(pred, g, p, j / 100) for j in range(5, 96, 5))
        print(logs[-1], flush=True)
    approved = [entry for entry in grid if entry["qualifies"]]
    winner = max(approved or grid, key=key)
    gate = PageGate(states[winner["penalty"]], winner["threshold"])
    assert links() == pins
    np.savez(WEIGHT, weights=gate.w, threshold=gate.threshold)
    assert np.array_equal(PageGate.load(WEIGHT, sha(WEIGHT)).w, gate.w)
    assert winner == rate(expit(q @ gate.w), g, winner["penalty"], gate.threshold)
    write(
        FIT,
        dict(
            seed=SEED,
            bindings=pins,
            fit=fit,
            dev=dev,
            parameters=WIDTH,
            bytes=WEIGHT.stat().st_size,
            grid=grid,
            run=os.getenv("INVOCATION_ID"),
            training=logs,
            selected=winner,
            model=sha(WEIGHT),
            wall=time.monotonic() - start,
            cpu=time.process_time() - c0,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    print(sha(FIT), winner)


if __name__ == "__main__":
    main()
