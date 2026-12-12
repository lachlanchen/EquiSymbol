"""One CPU logistic decision, trained on generated English and Chinese print."""

from __future__ import annotations
import os
import time
import sys
import gc
import hashlib
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from radial.stream_script_switch import features, Gate
from research.train_stream_contrast import Corpus, signatures, admit, receipt
from research.stream_legend import write, sha, read

SEED = 20261231
PUBLIC = Path("evidence/stream-v1/inline/switch/")
LOCAL = Path(".local/stream-v1/inline/switch/")
PLAN = "2702d08035a3179586b855a2a2a871492ff52565c98765d064a8c358b9c9a111"
REGIONS = "556bcb3bc89abd08e00424c39cce8b1ec7540032cded417b982d717ccb40ec22"
REV = "470af44983816d600a659a89a8e8465982007829a02245a861e5d285f643a86f"
FIT = PUBLIC / "fit.json"


def paths():
    codes = {
        a: sha(a)
        for a in (
            "research/train_stream_script_switch.py",
            "radial/stream_script_switch.py",
            "radial/stream_sight.py",
            "radial/stream_regions.py",
            "radial/stream_print.py",
        )
    }
    if sha(PUBLIC / "plan.md") != PLAN:
        raise ValueError("Different calibration")
    for k, h in [("regions", REGIONS), ("contrast", REV)]:
        if sha(PUBLIC.parent / k / "freeze.json") != h:
            raise ValueError("Expected historical detector")
    return {**signatures(), **codes}


def examples(part, n):
    t = time.perf_counter()
    src = Corpus(part)
    src.r.seed(SEED + (1 if part == "dev" else 0))
    digest = hashlib.sha256()
    design = []
    for i in range(n):
        latin = bool(i % 2)
        page, _ = src.draw(latin=latin, put=bool((i // 2) % 2), large=(i // 4) % 8 != 0)
        digest.update(page.tobytes())
        design.append(features(page))
        if (i + 1) % 1024 == 0:
            print(part, i + 1, round(time.perf_counter() - t, 2))
    a = np.stack(design)
    b = np.arange(n) % 2
    return (
        a,
        b,
        dict(arm=part, source=digest.hexdigest(), columns=a.shape[1], n=n, tally=dict(src.tally)),
    )


def train(x, y):
    mu = x.mean(0)
    std = x.std(0).clip(min=0.005)
    a = np.column_stack(((x - mu) / std, np.ones(len(x))))

    def fun(w):
        pred = a @ w
        nll = np.logaddexp(0.0, pred) - y * pred
        penalty = np.r_[w[:-1] * 0.8, 0.0]
        return nll.sum() + 0.5 * (penalty @ w), a.T @ (expit(pred) - y) + penalty

    sol = minimize(
        fun, np.zeros(a.shape[1]), jac=True, method="L-BFGS-B", options=dict(ftol=1e-13, maxiter=600)
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    w = sol.x[:-1] / std
    gate = Gate(np.r_[w, sol.x[-1] - w @ mu])
    np.testing.assert_allclose(x @ gate.w[:-1] + gate.w[-1], a @ sol.x, atol=1e-10)
    return gate, dict(steps=sol.nit, objective=sol.fun)


def summary(model, x, y):
    p = expit(x @ model.w[:-1] + model.w[-1])
    return {
        label: dict(
            rows=int((y == v).sum()),
            correct=int(((y == v) & ((p >= 0.5) == y)).sum()),
            accuracy=float(((p >= 0.5) == y)[y == v].mean()),
        )
        for v, label in enumerate(("zh", "en"))
    }


def main(pin):
    from PyQt5.QtWidgets import QApplication

    start = time.perf_counter()
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication([])
    cg = admit()
    cv2.setNumThreads(1)
    if not app or pin != PLAN or FIT.exists():
        raise ValueError("study")
    binds = paths()
    x, y, source = examples("fit", 4096)
    model, solver = train(x, y)
    if len(model.w) >= 256:
        raise RuntimeError("gate grew")
    gc.collect()
    x2, y2, dev = examples("dev", 1024)
    freeze = read(PUBLIC.parent / "regions" / "freeze.json")
    fit = PUBLIC.parent / "regions" / "fit.json"
    assert sha(fit) == freeze["fit"] and paths() == binds
    write(
        FIT,
        dict(
            study=pin,
            seed=SEED,
            inputs=binds,
            train=source,
            validation=dev,
            parameters=len(model.w),
            gate=model.w.tolist(),
            solution=solver,
            fit=summary(model, x, y),
            dev=summary(model, x2, y2),
            votes=read(fit)["files"]["weights"],
            contrast=REV,
            levels=freeze["thresholds"],
            cost=receipt(cg, start),
        ),
    )
    print("finished", sha(FIT), read(FIT)["dev"], read(FIT)["cost"])


if __name__ == "__main__":
    main(sys.argv[1])
