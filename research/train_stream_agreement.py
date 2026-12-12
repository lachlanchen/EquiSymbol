"""Fit a script-independent verifier using only identities of matching decisions."""

import math
import time

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from PIL import Image

from radial.stream_agreement import extra, project, Agreement
from radial.stream_print_label import PrintLabels
from radial.stream_plate import Item
from research.stream_caption_pages import labeled, acquire, read, sha, write
from research.review_stream_agreement import P, D, RECEIPT
from research.read_stream_caption import start, CONFIG, links, PIN, match, expense

REG = "5b89d8be8432d068008a2dc974bbfe69da864d03085be69814892d370317430d"
SETTINGS = "343824a61ca31a034758f79eb9caaff7b1fcdc5a71af6b8bdfa9143c4e0cda8a"
SEED = 41878
LAMBDAS = (0.03, 0.3, 3.0, 30.0)
LEVELS = (0.70, 0.8, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995)
STORE = D / "observed.json"
MODEL = P / "verifier.json"
FIT = P / "fit.json"


def checks():
    if sha(RECEIPT) != REG or sha(CONFIG) != SETTINGS or links() != read(CONFIG)["bindings"]:
        raise ValueError("Changed reference or preceding benchmark")
    paths = (
        P / "verifier.md",
        P / "study.md",
        RECEIPT,
        CONFIG,
        "research/train_stream_agreement.py",
        "tests/test_stream_agreement.py",
        "radial/stream_agreement.py",
    )
    return {**links(), **{str(p): sha(p) for p in paths}}


def scanner():
    cam, caption, book = start()
    return PrintLabels.load(cam, caption, CONFIG, SETTINGS), book


def variation(rng, image, k):
    if not k:
        return image
    width, height = image.size
    x = 255 - np.asarray(image)
    angle = rng.uniform(-0.48, 0.48)
    rot = cv2.getRotationMatrix2D((width * 0.73, height / 2), angle, 1.0)
    x = cv2.warpAffine(x, rot, image.size)
    if k == 1:
        x = cv2.GaussianBlur(x, (5, 5), rng.uniform(0.30, 1.30))
    if k == 2:
        x = cv2.resize(x, None, fx=0.65, fy=0.65, interpolation=cv2.INTER_AREA)
        x = cv2.resize(x, image.size, interpolation=cv2.INTER_LINEAR)
    if k == 3:
        n = max(1, round(rng.uniform(1, 2.6)))
        x = cv2.erode(x, np.ones((n, n), "u1"))
    x = x.astype("f4") * rng.uniform(0.76, 1.24) + rng.standard_normal(
        x.shape, dtype="f4"
    ) * rng.uniform(0.0, 6.0)
    return Image.fromarray(255 - np.clip(x, 0, 255).astype("u1"))


def observe(reader, book, part):
    if part not in ("fit", "dev"):
        raise ValueError("Only prior training and calibration")
    rng = np.random.default_rng(SEED)
    seen = []
    for i, (r, marks) in enumerate(labeled(part, PIN)):
        image = acquire(r)
        if part == "fit":
            units = [Item(1.0, "column", rect) for rect, word in marks]
            refs = dict(enumerate(s for _, s in marks))
        else:
            page = book.read(image)
            assert page.vote.turns == 0
            units = page.items
            refs = {j: marks[i][1] for i, j, _ in match([q[0] for q in marks], [u.box for u in units])}
        for k in range(4 if part == "fit" else 1):
            view = variation(rng, image, k)
            labels = reader.caption.read(view, units)
            result = reader.read(view, units, labels)
            for (vec, stable), u in zip(extra(reader.eye, result), result, strict=True):
                true = refs.get(u.index)
                seen.append(
                    dict(
                        id=r["id"],
                        png=r["png"],
                        i=u.index,
                        variant=k,
                        weights=vec.tolist(),
                        agreed=stable,
                        whole=u.whole.label,
                        open=u.open,
                        gold=true,
                        accepted=int(bool(u.open and true and true == u.open)),
                    )
                )
        if i % 16 == 15:
            print(part, i + 1, len(seen))
    return seen


def logistic(x, y, lam):
    center = x.mean(0)
    center[1] = 0.0
    scale = x.std(0).clip(min=1e-3)
    scale[1] = 1.0
    x = (x - center) / scale

    def grad(beta):
        logits = x @ beta
        reg = lam * beta
        reg[1] = 0.0
        loss = np.logaddexp(0.0, np.where(y > 0, -logits, logits)).sum() + 0.5 * reg @ beta
        return float(loss), x.T @ (expit(logits) - y) + reg

    fit = minimize(
        grad,
        np.zeros(x.shape[1]),
        method="BFGS",
        jac=True,
        options=dict(maxiter=800, gtol=2.0e-6),
    )
    if not fit.success or not math.isfinite(fit.fun):
        raise ValueError(str(fit.message))
    return np.stack((center, scale, fit.x)), dict(
        loss=float(fit.fun), steps=fit.nit, gradient=float(np.linalg.norm(fit.jac))
    )


def assess(data, p, level):
    result = {}
    for k in ("ordinary", "withheld"):
        ok = wrong = 0
        for r, num in zip(data, p, strict=True):
            whole = r["whole"] if k == "ordinary" else None
            value, _ = project(whole, r["open"], num, r["agreed"], level)
            if value:
                ok += value == r["gold"]
                wrong += value != r["gold"]
        result[k] = dict(correct=ok, wrong=wrong, utility=ok - 5 * wrong)
    return result


def verify(pin):
    if not pin or sha(FIT) != pin:
        raise ValueError("Unexpected agreement model")
    f = read(FIT)
    if f["bindings"] != checks() or f["model"] != sha(MODEL) or f["features"] != sha(STORE):
        raise ValueError("Damaged fit")
    return f


def run():
    if FIT.exists() or MODEL.exists():
        raise FileExistsError(FIT)
    t, c = time.perf_counter(), time.process_time()
    prior = checks()
    recovered = STORE.exists()
    if recovered:
        if sha(STORE) != "85618150c54136da77cca27ed872590f8ac200f4dff200480168f01e7ea9713e":
            raise ValueError("Only resume from the observed feature file")
        data = read(STORE)
        train, dev = data["fit"], data["dev"]
    else:
        reader, book = scanner()
        train, dev = (observe(reader, book, k) for k in ("fit", "dev"))
        write(STORE, dict(fit=train, dev=dev))
    x = np.array([v["weights"] for v in train])
    y = np.array([v["accepted"] for v in train])
    values = np.array([v["weights"] for v in dev])
    tests = []
    candidates = {}
    for lam in LAMBDAS:
        model, fit = logistic(x, y, lam)
        candidates[lam] = model
        p = Agreement(None, model, 0.5).probabilities(values)
        for level in LEVELS:
            trial = assess(dev, p, level)
            tests.append(dict(penalty=lam, threshold=level, fit=fit, **trial))

    def key(v):
        score = v["ordinary"]["utility"] + v["withheld"]["utility"]
        return score, v["ordinary"]["utility"], v["threshold"], v["penalty"]

    choice = max(tests, key=key)
    write(MODEL, dict(threshold=choice["threshold"], state=candidates[choice["penalty"]].tolist()))
    write(
        FIT,
        dict(
            bindings=prior,
            seed=SEED,
            training=len(x),
            method="BFGS",
            recovered_from=dict(
                revision="7274e0a",
                original_run="59ec61fc869a4f2ba05af0d3410a37fb",
                cpu_seconds=54.093,
                status="L-BFGS-B reached 500 iterations after completing the optical feature extraction",
            )
            if recovered
            else None,
            parameters=x.shape[1],
            training_hits=int(y.sum()),
            development=len(dev),
            features=sha(STORE),
            model=sha(MODEL),
            bytes=MODEL.stat().st_size,
            tests=tests,
            choice=choice,
            cost=expense(t, c),
        ),
    )
    verify(sha(FIT))
    print("sealed", sha(FIT), choice)


if __name__ == "__main__":
    run()
