"""Cross the two stored early readings without invoking the model again."""

from itertools import product
from statistics import fmean
import sys
from zipfile import ZipFile
import numpy as np
from equisymbol.visual_dialogue import answer_region as r
from research.visual_dialogue import common as c
from . import result, seal, study as s, source, recount, emit, fetch

PLAN = "7de8533f9734c27fea756d5cc782af5ff06104f246873d027932c8734892f919"
ARM = ("intact", "exchanged")
PAIRS = tuple(product(range(2), repeat=2))


def differences(sc):
    a, b, u, v = [sc[i] for i in PAIRS]
    late = ((a - b) + (u - v)) / 2
    early = ((a - u) + (b - v)) / 2
    if abs(late + early - a + v) > 1e-12:
        raise ArithmeticError("Incorrect decomposition")
    return dict(
        total=a - v,
        late_given_original=a - b,
        late_given_exchanged=u - v,
        late=late,
        early=early,
    )


def record(data, blob, row):
    size = 4 * r.HEADS * int(np.prod(row["grid"]))
    observations = []
    for phase in ARM:
        item = data["views"][phase]
        blob.seek(item["offset"])
        raw = blob.read(size)
        if len(raw) != size or c.digest(raw) != item["observation"]:
            raise ValueError("Missing observation")
        observations.append(np.frombuffer(raw, "<f2").reshape(2, -1, r.HEADS))
    return observations


def crossed(array, grid, coeff):
    # One matrix of four fields. Each first observation can only multiply a-b.
    h, w = grid
    pos = r.position(grid) @ coeff[:5]
    a, b = coeff[5:].reshape(2, r.HEADS)
    before = [(x[0].astype(float) @ (a - b)).reshape(h, w) for x in array]
    after = [(x[1].astype(float) @ b).reshape(h, w) for x in array]
    logits = np.stack([pos + before[i] + after[j] for i, j in PAIRS])
    m = np.tanh(logits * 0.5)
    for _ in range(96):
        m = np.tanh((logits + 1.5 * r.coupling(m)) * 0.5)
    return dict(zip(PAIRS, m >= 0, strict=True))


def single(data, row, measured, blob, z, weights):
    obs = record(data, blob, row)
    if not data["rgb"] == row["rgb"] == measured["image"]:
        raise ValueError("Photograph changed")
    if not data["ordinal"] == row["ordinal"] == measured["ordinal"]:
        raise ValueError("Order changed")
    raw = [data["views"][m] for m in ARM]
    a, b = (x["camera"] for x in raw)
    if a["images"][0] != b["images"][0]:
        raise ValueError("Changed first plane")
    same = a["n"] == b["n"]
    aligned = a["images"][1]["grid"] == b["images"][1]["grid"]
    identical = obs[0][0].tobytes() == obs[1][0].tobytes()
    drift = not np.array_equal(obs[0][0], obs[1][0])
    hw = tuple(row["grid"])
    guess = crossed(obs, hw, weights)
    for target in range(2):
        old = seal.unpack(raw[target]["regions"]["paired"], hw)
        if not np.array_equal(guess[target, target], old):
            raise ArithmeticError("Mask changed")
    correction = [not np.array_equal(guess[0, j], guess[1, j]) for j in range(2)]
    if identical and any(correction):
        raise ValueError("Crossed identical inputs differ")
    values = [measured["localization"][m]["paired"]["iou"] for m in ARM]
    scores = {(i, j): values[j] for i, j in PAIRS}
    if any(correction):
        png = z.read(row["member"].replace(".jpg", ".png"))
        gt = source.mask(png, row["size"])
        area, positive = recount.tables(gt, hw)
        for pair, bitmap in guess.items():
            select = bitmap.ravel()
            intersection = int(positive[select].sum())
            union = int(area[select].sum() + positive[~select].sum())
            score = intersection / union if union else 1.0
            if pair[0] == pair[1] and scores[pair] != score:
                raise ArithmeticError("Reference mismatch")
            scores[pair] = score
    joint = {k: v * measured["credit"][ARM[k[1]]]["primary"] for k, v in scores.items()}
    item = dict(
        changed_input=drift,
        byte_identical=identical,
        same_length=same,
        same_grid=aligned,
        mask_intact=correction[0],
        mask_exchanged=correction[1],
        image=row["rgb"],
    )
    out = {}
    for name, terms in (("iou", scores), ("joint", joint)):
        item[name] = {str(i) + str(j): terms[i, j] for i, j in PAIRS}
        out.update({name + "_" + k: v for k, v in differences(terms).items()})
    return dict(item, differences=out)


def all_cases(closed, score, rows, weights):
    items = iter(seal.content(closed))
    measures = iter(c.consume(s.W / result.LEDGER, score["ledger"]))
    with ZipFile(fetch.archive("masks")) as z:
        for part in closed["parts"]:
            label = emit.name(part["first"])
            with (s.W / (label + ".bin")).open("rb") as blob:
                for k in range(part["photos"]):
                    row = rows[part["first"] + k]
                    yield single(next(items), row, next(measures), blob, z, weights)
    if next(items, None) is not None or next(measures, None) is not None:
        raise ValueError("Surplus cases")


def summary(items):
    if not items:
        return dict(n=0)
    deltas = result.intervals(items, lambda v: v["differences"])
    err = recount.contrasts([(v["image"], v["differences"]) for v in items], deltas)
    if not err < 1e-10:
        raise ArithmeticError("Recount failed")
    return dict(
        n=len(items),
        photos=len({v["image"] for v in items}),
        totals={
            k: sum(int(v[k]) for v in items)
            for k in (
                "changed_input",
                "byte_identical",
                "same_length",
                "same_grid",
                "mask_intact",
                "mask_exchanged",
            )
        },
        means={
            what: {k: fmean(v[what][k] for v in items) for k in items[0][what]}
            for what in ("iou", "joint")
        },
        differences=deltas,
        max_error=err,
    )


def main(pin):
    start = c.start()
    dest = s.A / "first.json"
    if dest.exists() or int(c.cost(start)["memory.max"]) > 4 << 30:
        raise RuntimeError("Check environment")
    plan = s.A / "first.md"
    c.check(plan, PLAN)
    verification = s.read("recount", pin)
    if not verification["passed"]:
        raise ValueError("Recount missing")
    scores = s.read("result", verification["result"])
    checks = s.read("seal", scores["seal"])
    archive = seal.archive(checks["emit"])
    fit = s.read("fit", archive["fit"])
    w = r.coefficients(c.check(s.WEIGHT, fit["weights"]))["paired"]
    manifest, _, roster = source.sources(archive["source"])
    source.edition(manifest["edition"], ["masks"])
    rows = list(all_cases(archive, scores, roster, w))
    if len(rows) != s.VALID:
        raise ValueError("Lost case")
    totals = summary(rows)
    if totals["totals"]["changed_input"] != checks["verified"]["early_change"]:
        raise ValueError("Discrepancies changed")
    for name, primary in (
        ("iou_total", "iou_exchanged"),
        ("joint_total", "product_exchange"),
    ):
        if any(
            abs(v - scores["paired"][primary][k]) > 1e-10
            for k, v in totals["differences"][name].items()
        ):
            raise ValueError("Headline not reproduced")
    strata = {}
    for k in ("byte_identical", "same_length", "same_grid"):
        for state in (True, False):
            strata[k if state else "not_" + k] = summary(
                [x for x in rows if x[k] == state]
            )
    files = c.pins(
        [
            s.R / (x + ".py")
            for x in ("first", "study", "result", "recount", "seal", "source", "emit")
        ]
        + [s.path(x) for x in ("recount", "result", "source", "seal", "emit", "fit")]
        + [plan, s.WEIGHT, s.M / "answer_region.py"]
    )
    digest = c.save(
        dest,
        dict(
            stage="first",
            bindings=files,
            recount=pin,
            overall=totals,
            strata=strata,
            cost=c.cost(start),
        ),
    )
    print(digest, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
