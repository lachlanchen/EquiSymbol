"""A second independently fitted whole-picture gate. Only train and development images."""

from dataclasses import replace
import math
import sys
import time

import numpy as np
from research.train_stream_material import collect, signature, features, solve, Material, RUBBING, PIN
from research.stream_rubbings import images, source, cpu, receipt, verify, write, sha, ROOT, PUBLIC

OUT = PUBLIC / "media"
TEMP = ROOT / "media"
PLAN = "fcc0445131cb7fe99321e80f3ea4b2f045db5382e08f6e07c51970335c1ef34b"
LOG = TEMP / "learning.json"
FIT = OUT / "fit.json"
WEIGHTS = TEMP / "media.json"


def implementation():
    return {
        key: sha(key)
        for key in [
            "research/train_stream_rubbing_gate.py",
            "radial/stream_material.py",
            "research/train_stream_material.py",
            "research/stream_rubbings.py",
            "research/stream_tablets.py",
            "research/check_stream_folio_gate.py",
        ]
    }


def material(info):
    for subset, role, pic in collect(info):
        if role != "rubbing":
            yield subset, role, pic
    seen = set()
    for _, image in images(info, "train"):
        key = signature(image)
        if key not in seen:
            seen.add(key)
            yield "fit", "rubbing", image
        if len(seen) == 1024:
            break
    for _, image in images(info, "dev"):
        yield "dev", "rubbing", image


def main(plan):
    start = time.perf_counter()
    group = cpu()
    if plan != PLAN or sha(OUT / "plan.md") != PLAN or any(p.exists() for p in (LOG, FIT, WEIGHTS)):
        raise ValueError("Changed registration or repeated fit")
    info = source(RUBBING)
    rows = []
    matrix = []
    for part, role, im in material(info):
        rows.append(dict(part=part, role=role, signature=signature(im)))
        matrix.append(features(im))
    assert len(rows) == 1024 + 442 + 302 + 38
    assert not {r["signature"] for r in rows if r["part"] == "fit"}.intersection(
        r["signature"] for r in rows if r["part"] == "dev"
    )
    x = np.stack(matrix)
    y = np.array([r["role"] == "rubbing" for r in rows])
    train = np.array([r["part"] == "fit" for r in rows])
    model, sol = solve(x[train], y[train])
    s = np.array(
        [
            model.intercept
            + math.fsum((model.coefficients * ((v - model.means) / model.scales)).tolist())
            for v in matrix
        ]
    )
    low = float(np.quantile(s[y & ~train], 0.05))
    high = float(s[~y & ~train].max())
    level = max(math.nextafter(high, math.inf), 0.5 * (low + high))
    model = replace(model, minimum=level)
    for r, val in zip(rows, s, strict=True):
        r["score"] = float(val)
    write(WEIGHTS, model.dump())
    write(LOG, rows)
    report = {}
    for part in ["fit", "dev"]:
        report[part] = {}
        for role in ["rubbing", "paper", "photo"]:
            a = [r["score"] for r in rows if r["part"] == part and r["role"] == role]
            report[part][role] = dict(
                n=len(a), passes=sum(n >= level for n in a), min=min(a), max=max(a)
            )
    v = report["dev"]
    eligible = (
        v["rubbing"]["passes"] >= 0.90 * v["rubbing"]["n"]
        and not v["paper"]["passes"]
        and not v["photo"]["passes"]
    )
    restored = Material.load(WEIGHTS, expected=sha(WEIGHTS))
    assert restored.dump() == model.dump()
    write(
        FIT,
        dict(
            plan=plan,
            source=RUBBING,
            tablets=PIN,
            code=implementation(),
            summary=report,
            parameters=len(model.coefficients) + 1,
            threshold=level,
            positive_q05=low,
            worst_negative=high,
            weights=sha(WEIGHTS),
            train=sha(LOG),
            eligible=eligible,
            cost=receipt(group, start),
            solution=sol,
        ),
    )
    print(sha(FIT), eligible, report)


def load(pin):
    record = verify(FIT, pin)
    if (
        record["code"] != implementation()
        or record["train"] != sha(LOG)
        or sha(OUT / "plan.md") != record["plan"]
    ):
        raise ValueError("different training run")
    return Material.load(WEIGHTS, expected=record["weights"]), record


if __name__ == "__main__":
    main(*sys.argv[1:])
