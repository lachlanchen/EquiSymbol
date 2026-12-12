"""Fit and seal the whole-image material gate without reading any evaluation pictures."""

from dataclasses import replace
from hashlib import sha256
from itertools import islice
from pathlib import Path
import math
import sys
import time

from scipy.special import expit
from scipy.optimize import minimize
import numpy as np

from research.check_stream_folio_gate import pages
from research.stream_tablets import pictures
from research.stream_rubbings import cpu, receipt, sha, source, images, verify, write
from research.stream_impressions import PIN, STUDY, WORK
from research.stream_clay_material import DATA, LOCAL, PUBLIC, PLAN
from radial.stream_material import Material, features
from radial.stream_locator import RegionLayer

PHOTO = "2d5f4e0c9d912c8cd9f711f6587997de8f2d0cfc15f005b05f750d330a543778"
RUBBING = "1ae2feae1b4348acbfe22d87cde3ec0d8223e32803a6a929efd68dd5ad12208b"
LOCATOR = "6bd1e13c8fba094090a40f360d79836d7c89de4727293d21be4a03665f8a8f2a"
STUDY_RESULT = "b8c599ccb58eec76185ce795e4df94b8b0f8b8cb1476cb5a57118afa15e236ed"
PAGES = "b0ff0cf4f11b2d24be3c6b8bcc0f369d321a990a5c75b06f572e55cfa5ab835b"
FIT = PUBLIC / "fit.json"
WEIGHTS = LOCAL / "material.json"
LOG = LOCAL / "training.json"


def binding():
    paths = [
        __file__,
        "radial/stream_material.py",
        "radial/stream_locator.py",
        "research/stream_rubbings.py",
        "research/stream_tablets.py",
        "research/stream_clay_material.py",
        "research/check_stream_folio_gate.py",
    ]
    return {Path(p).name: sha(p) for p in paths}


def signature(im):
    rgb = im.convert("RGB")
    return sha256((str(rgb.size) + "/").encode() + rgb.tobytes()).hexdigest()


def collect(info):
    for part in ("fit", "dev"):
        for name, im in pictures(part, PIN):
            yield part, "photo", im
    for r, im in pages("dev"):
        dev = sha256(("clay-paper-1/" + r["sha"]).encode("ascii")).digest()[0] < 64
        yield "dev" if dev else "fit", "paper", im
    for split, n, part in (("train", 128, "fit"), ("dev", 32, "dev")):
        for r, im in islice(images(info, split), n):
            yield part, "rubbing", im


def solve(x, y):
    means = x.mean(0)
    scales = x.std(0).clip(0.0001, None)
    z = (x - means) / scales
    a = np.where(y, 1 / y.sum(), 1 / (~y).sum())

    def cost(w):
        logits = z @ w[:-1] + w[-1]
        loss = a @ (np.logaddexp(0.0, logits) - y * logits) + 0.02 * (w[:-1] @ w[:-1])
        err = (expit(logits) - y) * a
        return loss, np.r_[err @ z + 0.04 * w[:-1], err.sum()]

    r = minimize(
        cost,
        np.zeros(x.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options=dict(gtol=1e-10, ftol=1e-15, maxiter=1000),
    )
    if not r.success or np.abs(r.jac).max() > 0.000001:
        raise RuntimeError(str(r.message))
    return Material(means, scales, r.x[:-1], float(r.x[-1]), 0.0), dict(
        loss=float(r.fun), max_gradient=float(np.abs(r.jac).max()), steps=r.nit
    )


def select(model, values):
    threshold = math.nextafter(
        max(r["score"] for r in values if r["part"] == "dev" and r["kind"] != "photo"), math.inf
    )
    return replace(model, minimum=threshold)


def main(plan):
    start = time.perf_counter()
    cg = cpu()
    if (
        any(p.exists() for p in (FIT, LOG, WEIGHTS))
        or plan != PLAN
        or sha(PUBLIC / "plan.md") != PLAN
        or sha(DATA) != PHOTO
    ):
        raise ValueError("inconsistent training path")
    info = source(RUBBING)
    rows = []
    x = []
    y = []
    # Keep feature vectors only. The reference photo verification visits originals in collect().
    views = []
    for part, kind, im in collect(info):
        f = features(im)
        views.append(f)
        if part == "fit":
            x.append(f)
            y.append(kind == "photo")
        rows.append(dict(part=part, kind=kind, image=signature(im)))
    assert len(rows) == 31 + 7 + 302 + 160
    assert not {r["image"] for r in rows if r["part"] == "dev"}.intersection(
        r["image"] for r in rows if r["part"] == "fit"
    )
    m, report = solve(np.stack(x), np.asarray(y))
    for r, f in zip(rows, views, strict=True):
        r["score"] = m.intercept + math.fsum((m.coefficients * ((f - m.means) / m.scales)).tolist())
    m = select(m, rows)
    write(WEIGHTS, m.dump())
    restored = Material.load(WEIGHTS, expected=sha(WEIGHTS))
    assert restored.dump() == m.dump()
    write(LOG, rows)
    counts = {}
    for part in ("fit", "dev"):
        counts[part] = {}
        for kind in ("photo", "paper", "rubbing"):
            subset = [r["score"] for r in rows if r["part"] == part and r["kind"] == kind]
            counts[part][kind] = dict(
                n=len(subset),
                accepted=sum(s >= m.minimum for s in subset),
                interval=[min(subset), max(subset)],
            )
    d = counts["dev"]
    passed = d["photo"]["accepted"] >= 6 and not d["paper"]["accepted"] and not d["rubbing"]["accepted"]
    write(
        FIT,
        dict(
            plan=PLAN,
            photos=PHOTO,
            clay=PIN,
            rubbings=RUBBING,
            locator=LOCATOR,
            pages=PAGES,
            implementation=binding(),
            parameters=m.coefficients.size + 1,
            standardizers=2 * m.coefficients.size,
            log=sha(LOG),
            minimum=m.minimum,
            solution=report,
            counts=counts,
            qualified=passed,
            weights=sha(WEIGHTS),
            resources=receipt(cg, start),
        ),
    )
    print(sha(FIT), passed, counts, flush=True)


def restore(pin):
    meta = verify(FIT, pin)
    if (
        binding() != meta["implementation"]
        or sha(LOG) != meta["log"]
        or sha(PUBLIC / "plan.md") != meta["plan"]
        or sha(DATA) != PHOTO
    ):
        raise ValueError("different camera")
    gate = Material.load(WEIGHTS, expected=meta["weights"])
    if gate.minimum != meta["minimum"]:
        raise ValueError("different threshold")
    loc = verify(STUDY / "fit.json", LOCATOR)
    reader = RegionLayer.load(
        None, WORK / loc["chosen"] / "model.json", expected=loc["private_release"], device="cpu"
    )
    return gate, reader, meta


if __name__ == "__main__":
    main(*sys.argv[1:])
