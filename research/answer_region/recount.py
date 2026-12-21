"""Independent integer vote and pixel arithmetic on the full VizWiz validation ledger."""

from collections import defaultdict, Counter
from io import BytesIO
from zipfile import ZipFile
from PIL import Image
import numpy as np
import sys

from research.ink_prediction import assess, recount as text
from research.visual_dialogue import common as c
from . import fetch, result, study as s


def tables(mask, hw):
    shape = mask.shape

    def rank(index):
        return np.floor(
            (np.arange(shape[index]) + 0.5) * hw[index] / shape[index]
        ).astype(int)

    ids = hw[1] * rank(0)[:, None] + rank(1)[None, :]
    n = hw[0] * hw[1]
    return np.bincount(ids.ravel(), minlength=n), np.bincount(ids[mask], minlength=n)


def recover(area, foreground, bitmap):
    if bitmap is None:
        cells = np.ones(len(area), bool)
    else:
        cells = np.array(
            [
                bool(int(b))
                for b in "".join(f"{x:08b}" for x in bytes.fromhex(bitmap))[: len(area)]
            ]
        )
    true = int(foreground[cells].sum())
    size = int(area[cells].sum())
    union = int(foreground[~cells].sum()) + size
    return true, union, true / union if union > 0 else 1.0, size / int(area.sum())


def compare(hit, total, stats, draws=10_000):
    """Redraw the groups by gathering totals rather than multiplying by counts."""
    errors = []
    rng = np.random.default_rng(1200425)
    hit, total = np.asarray(hit), np.asarray(total)
    n = len(hit)
    values = []
    for j in range(0, draws, 37):
        ids = rng.integers(0, n, (min(37, draws - j), n))
        values.append(hit[ids].sum(1) / total[ids].sum(1, keepdims=True))
    limits = np.quantile(np.concatenate(values), [0.025, 0.975], axis=0)
    for i, x in enumerate(stats):
        errors.extend(
            [
                abs(x["low"] - limits[0, i]),
                abs(x["high"] - limits[1, i]),
                abs(x["delta"] - hit[:, i].sum() / total.sum()),
            ]
        )
    return float(max(errors))


def contrasts(items, expected):
    grouped = {}
    counts = Counter()
    names = sorted(expected)
    for photo, values in items:
        assert sorted(values) == names
        grouped.setdefault(photo, np.zeros(len(names)))
        grouped[photo] += np.array([values[k] for k in names])
        counts[photo] += 1
    for k in names:
        assert expected[k]["gains"] == sum(x[k] > 1e-12 for _, x in items)
        assert expected[k]["losses"] == sum(x[k] < -1e-12 for _, x in items)
    return compare(
        list(grouped.values()),
        [counts[k] for k in grouped],
        [expected[k] for k in names],
    )


def main(pin):
    start = s.start("recount")
    bound = s.bind(
        "recount", s.path("result"), s.R / "result.py", text.s.R / "recount.py"
    )
    old = s.read("result", pin)
    _, items, rows = result.acquire(old["seal"])
    ledger = c.consume(s.W / result.LEDGER, old["ledger"])
    norm = assess.evaluator().answer_processor
    compared = []
    removed = []
    scores = defaultdict(list)
    marks = defaultdict(list)
    areas = defaultdict(list)
    intersections = Counter()
    hits = Counter()
    total = Counter()
    with ZipFile(fetch.archive("masks")) as z, ZipFile(
        fetch.archive("annotations")
    ) as a:
        truth = c.orjson.loads(a.read("val_grounding.json"))
        for row, record, native in zip(rows, ledger, items, strict=True):
            assert row["ordinal"] == record["ordinal"] == native["ordinal"]
            assert row["rgb"] == record["image"] == native["rgb"]
            raw = z.read(row["member"].replace(".jpg", ".png"))
            gt = np.asarray(Image.open(BytesIO(raw))) == 255
            assert (
                gt.shape == tuple(reversed(row["size"]))
                and int(gt.sum()) == record["labels"]["pixels"]
            )
            area, positive = tables(gt, row["grid"])
            target = truth[row["member"].split("/")[1]]
            assert row["question"] == target["question"]
            credit = {}
            ious = {}
            for v, response in native["views"].items():
                reply = response["record"]
                n, votes = text.fraction_counts(norm, target["answers"], reply["text"])
                allow = reply["stop"] in ("stop", "close") and bool(
                    (reply["text"] or "").strip()
                )
                answer = votes / 10 if allow else 0.0
                expected = record["credit"][v]
                assert (
                    n == expected["matched"]
                    and abs(answer - expected["primary"]) < 1e-10
                    and abs(votes / 10 - expected["mmf"]) < 1e-10
                )
                credit[v] = answer
                scores[v].append(answer)
                if row["inspect"]:
                    scores["small/" + v].append(answer)
                total["votes"] += 1
                for k, truths in record["localization"].get(v, {}).items():
                    mask = None if k == "whole" else response["regions"][k]["mask"]
                    tp, union, iou, fraction = recover(area, positive, mask)
                    assert (
                        truths["intersect"] == tp
                        and truths["union"] == union
                        and iou == truths["iou"]
                    )
                    assert (
                        fraction == truths["area"]
                        and abs(answer * iou - truths["product"]) < 1e-10
                    )
                    assert (votes == 10 and allow and 2 * tp >= union) == truths["both"]
                    marks[v, k].append(iou)
                    areas[v, k].append(fraction)
                    total["masks"] += 1
                    intersections[v, k] += iou * answer
                    hits[v, k] += int(allow and votes == 10 and 2 * tp >= union)
                    ious[v, k] = iou
            first = ious["intact", "paired"]
            pair = {
                "iou_" + k: first - b
                for (v, k), b in ious.items()
                if v == "intact" and k != "paired"
            }
            for mode, label in [("typed", "typed"), ("exchanged", "exchange")]:
                value = ious[mode, "paired"]
                pair["iou_" + mode] = first - value
                pair["answer_" + label] = credit["intact"] - credit[mode]
                pair["product_" + label] = (
                    credit["intact"] * first - credit[mode] * value
                )
            pair["early_exchange"] = (
                ious["intact", "before"] - ious["exchanged", "before"]
            )
            compared.append((row["rgb"], pair))
            if row["inspect"]:
                d, e, t = (credit[v] for v in ("direct", "erased", "translated"))
                removed.append(
                    (
                        row["rgb"],
                        dict(
                            direct_erased=d - e,
                            direct_translated=d - t,
                            translated_erased=t - e,
                        ),
                    )
                )
    for group, panel in [("", old["answers"]), ("small/", old["removal"]["answers"])]:
        for k, q in panel.items():
            x = scores[group + k]
            assert (
                len(x) == q["questions"]
                and abs(np.mean(x) - q["mean"]) < 1e-11
                and x.count(1.0) == q["full"]
            )
    for (v, k), data in marks.items():
        expected = old["areas"][v][k]
        assert len(data) == s.VALID and hits[v, k] == expected["both"]
        assert abs(np.mean(data) - expected["iou"]) < 1e-12
        assert abs(np.mean(areas[v, k]) - expected["area"]) < 1e-12
        assert abs(intersections[v, k] / len(data) - expected["product"]) < 1e-11
    error = max(
        contrasts(compared, old["paired"]), contrasts(removed, old["removal"]["paired"])
    )
    if error >= 1e-10:
        raise ArithmeticError("Group confidence intervals do not reproduce")
    assert len(removed) == s.SUBSET and total["masks"] == 21 * s.VALID
    s.release(
        "recount",
        start,
        bound,
        result=pin,
        photos=len(compared),
        interventions=len(removed),
        measurements=total,
        intervals=len(old["paired"]) + len(old["removal"]["paired"]),
        max_error=error,
        passed=True,
        decision=old["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
