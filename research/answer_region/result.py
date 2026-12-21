"""After the seal, score answers and pointers independently and together."""

from collections import Counter
from zipfile import ZipFile
import sys
import numpy as np

from research.ink_prediction import assess
from research.visual_dialogue import common as c
from . import source, seal, study as s, emit, fetch

SEED = 1200425
DRAWS = 10_000
LEDGER = "measurements.jsonl.gz"
JOINT = ("position", "before", "after", "independent", "whole", "exchanged")
PRIMARY = tuple("iou_" + arm for arm in JOINT) + ("product_exchange",)


def acquire(pin):
    done = s.read("seal", pin)
    verified = done["verified"]
    if (
        verified["answers"] != s.VALID * 3 + s.SUBSET * 3
        or verified["regions"] != 18 * s.VALID
        or verified["requests"] != s.SUBSET
    ):
        raise ValueError("No authenticated complete seal")
    outputs = seal.archive(done["emit"])
    old, _, val = source.sources(outputs["source"])
    if old["validation"]["rows"] != s.VALID:
        raise ValueError("Wrong split")
    source.edition(old["edition"], ["annotations", "masks"])
    return done, list(seal.content(outputs)), val


def reference(data):
    area = int(data.sum())
    h, w = data.shape

    def centre(mass):
        return (
            float(((np.arange(len(mass)) + 0.5) @ mass) / len(mass) / area)
            if area
            else None
        )

    return dict(
        pixels=area,
        ratio=area / data.size,
        x=centre(data.sum(0)),
        y=centre(data.sum(1)),
        height=h,
        width=w,
    )


def measurement(estimate, truth, credit):
    area = int(estimate.sum())
    intersection = int(np.logical_and(estimate, truth).sum())
    union = area + int(truth.sum()) - intersection
    score = intersection / union if union else 1.0
    return dict(
        area=area / truth.size,
        intersect=intersection,
        union=union,
        iou=score,
        product=score * credit,
        both=(score >= 0.5 and credit >= 1.0 - 1.0e-10),
    )


def evaluate(item, row, refs, binary, scorer):
    if item["rgb"] != row["rgb"] or refs["question"] != row["question"]:
        raise ValueError("Question or photograph changed")
    score = {}
    regions = {}
    keys = {}
    for mode, seen in item["views"].items():
        observed = seen["record"]
        a = assess.value(scorer, refs["answers"], observed)
        score[mode] = a
        if mode in s.FRAMES:
            measures = {}
            for model, details in seen["regions"].items():
                sites = seal.unpack(details, tuple(row["grid"]))
                mask = emit.r.expand(sites, row["size"])
                if c.digest(mask.tobytes()) != details["pixel"]:
                    raise ValueError("Predicted mask changed")
                measures[model] = measurement(mask, binary, a["primary"])
                keys[mode, model] = details["pixel"]
            measures["whole"] = measurement(np.ones_like(binary), binary, a["primary"])
            regions[mode] = measures
    change = {k: keys["intact", k] != keys["exchanged", k] for k in emit.ARMS}
    area = regions["intact"]["paired"]["area"]
    overlap = None
    if row["inspect"]:
        cells = round(area * binary.size)
        erasure = item["views"]["erased"]["overlap"]
        if cells != erasure:
            raise ValueError("Erasure area changed")
        overlap = item["views"]["translated"]["overlap"] / cells if cells else None
    return dict(
        ordinal=item["ordinal"],
        image=item["rgb"],
        inspect=row["inspect"],
        labels=reference(binary),
        credit=score,
        localization=regions,
        change=change,
        overlap=overlap,
    )


def observe(pin):
    seal_info, items, rows = acquire(pin)
    norm = assess.evaluator()
    results = []
    with ZipFile(fetch.archive("annotations")) as file, ZipFile(
        fetch.archive("masks")
    ) as masks:
        catalog = c.orjson.loads(file.read("val_grounding.json"))
        for i, (item, row, (name, labels)) in enumerate(
            zip(items, rows, catalog.items(), strict=True)
        ):
            if (
                row["member"] != "val/" + name
                or item["ordinal"] != i
                or item["ordinal"] != row["ordinal"]
            ):
                raise ValueError("Reference order changed")
            mask = source.mask(masks.read("val/" + name[:-4] + ".png"), row["size"])
            results.append(evaluate(item, row, labels, mask, norm))
            if (i + 1) % 128 == 0:
                print("evaluated", i + 1, flush=True)
    return seal_info, results


def boot(ids, cols, draws=DRAWS):
    keys = list(cols)
    values = np.column_stack([cols[k] for k in keys]).astype(float)
    if len(ids) != len(values) or not len(values) or not np.isfinite(values).all():
        raise ValueError("Missing comparisons")
    rank = {}
    indices = [rank.setdefault(k, len(rank)) for k in ids]
    n = len(rank)
    mass = np.bincount(indices)
    sums = np.zeros((n, len(cols)))
    np.add.at(sums, indices, values)
    rng = np.random.Generator(np.random.PCG64(SEED))
    panel = []
    for j in range(0, draws, 128):
        size = min(draws - j, 128)
        selected = rng.integers(n, size=(size, n))
        repeats = (
            np.bincount(
                (selected + n * np.arange(size)[:, None]).ravel(), minlength=n * size
            )
            .reshape(size, n)
            .astype(float)
        )
        panel.append((repeats @ sums) / (repeats @ mass)[:, None])
    low, high = np.percentile(np.concatenate(panel), [2.5, 97.5], axis=0)
    return {
        k: dict(
            delta=float(values[:, j].mean()),
            low=float(low[j]),
            high=float(high[j]),
            gains=int((values[:, j] > 1e-12).sum()),
            losses=int((values[:, j] < -1e-12).sum()),
        )
        for j, k in enumerate(keys)
    }


def mean(data):
    return float(np.mean(data)) if data else None


def answers(rows, views):
    result = {}
    for v in views:
        data = [q["credit"][v] for q in rows]
        result[v] = dict(
            questions=len(data),
            mean=mean([q["primary"] for q in data]),
            mmf=mean([q["mmf"] for q in data]),
            full=sum(int(q["primary"] >= 1 - 1e-10) for q in data),
            rejected=sum(not q["usable"] for q in data),
            no_credit=sum(q["primary"] == 0 for q in data),
            stop=Counter(q["stop"] for q in data),
        )
    return result


def areas(rows, view):
    ans = {}
    for model in (*emit.ARMS, "whole"):
        values = [x["localization"][view][model] for x in rows]
        ans[model] = dict(
            iou=mean([x["iou"] for x in values]),
            area=mean([x["area"] for x in values]),
            product=mean([x["product"] for x in values]),
            both=sum(x["both"] for x in values),
            blank=sum(x["area"] == 0 for x in values),
            full=sum(x["area"] == 1 for x in values),
            half=sum(x["iou"] >= 0.5 for x in values),
            misses=sum(x["iou"] == 0 for x in values),
        )
    return ans


def contrast(x):
    z = x["localization"]
    original = z["intact"]
    primary = original["paired"]
    donor = z["exchanged"]["paired"]
    typed = z["typed"]["paired"]
    answer = x["credit"]["intact"]["primary"]
    out = {
        "iou_" + a: primary["iou"] - original[a]["iou"] for a in (*JOINT[:-1], "cut")
    }
    return dict(
        **out,
        iou_exchanged=primary["iou"] - donor["iou"],
        product_exchange=primary["product"] - donor["product"],
        answer_exchange=answer - x["credit"]["exchanged"]["primary"],
        early_exchange=original["before"]["iou"] - z["exchanged"]["before"]["iou"],
        iou_typed=primary["iou"] - typed["iou"],
        answer_typed=answer - x["credit"]["typed"]["primary"],
        product_typed=primary["product"] - typed["product"],
    )


def intervention(x):
    y = x["credit"]
    d = y["direct"]["primary"]
    a, b = y["erased"]["primary"], y["translated"]["primary"]
    return dict(direct_erased=d - a, direct_translated=d - b, translated_erased=b - a)


def intervals(rows, fn):
    vals = list(map(fn, rows))
    return boot([q["image"] for q in rows], {k: [v[k] for v in vals] for k in vals[0]})


def aggregate(rows, no_change):
    subset = [x for x in rows if x["inspect"]]
    if (len(rows), len(subset)) != (s.VALID, s.SUBSET):
        raise ValueError("Incomplete ledger")
    paired = intervals(rows, contrast)
    ablate = intervals(subset, intervention)
    eligible = {k: paired[k]["low"] > 0 for k in PRIMARY}
    spatial = all(eligible.values())
    details = dict(
        joint_test=eligible,
        passes=spatial and no_change,
        unchanged=no_change,
        coupling=eligible["iou_independent"],
        predictive_relevance=ablate["translated_erased"]["low"] > 0,
    )
    labels = [r["labels"] for r in rows]
    truth = dict(
        fraction=mean([x["ratio"] for x in labels]),
        empty=sum(x["pixels"] == 0 for x in labels),
        full=sum(x["ratio"] == 1.0 for x in labels),
        x=mean([x["x"] for x in labels if x["pixels"]]),
        y=mean([x["y"] for x in labels if x["pixels"]]),
    )
    overlap = mean([r["overlap"] for r in subset if r["overlap"] is not None])
    return dict(
        questions=len(rows),
        images=len({q["image"] for q in rows}),
        draws=DRAWS,
        seed=SEED,
        truth=truth,
        answers=answers(rows, s.FRAMES),
        areas={v: areas(rows, v) for v in s.FRAMES},
        paired=paired,
        changes={a: sum(x["change"][a] for x in rows) for a in emit.ARMS},
        removal=dict(
            questions=len(subset),
            overlap_fraction_on_nonempty=overlap,
            answers=answers(subset, emit.CALLS),
            paired=ablate,
        ),
        decision=details,
    )


def main(pin):
    start = s.start("result")
    bound = s.bind(
        "result",
        s.path("seal"),
        s.R / "seal.py",
        s.R / "source.py",
        s.R / "emit.py",
        assess.s.R / "assess.py",
        assess.s.R / "edition.py",
    )
    done, rows = observe(pin)
    results = aggregate(rows, done["overhead_test"])
    digest = c.rows(s.W / LEDGER, rows)
    s.release("result", start, bound, seal=pin, ledger=digest, **results)


if __name__ == "__main__":
    main(*sys.argv[1:])
