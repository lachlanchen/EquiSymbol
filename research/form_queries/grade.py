"""Authenticate all returned pixels, including controls, before using the private key."""

from contextlib import ExitStack
from time import perf_counter
import gzip
import json
import sys
from zipfile import ZipFile

import numpy as np

from equisymbol import form_ink as ink
from radial.stream_folio import Folio, png
from research.glyph_law.inputs import bounds
from research.question_change import paths as check
from research.emit_stream_inline import receipt
from . import emit as e, course as c, data as d, train as t

RESULT = t.log("result")
GRADES = t.DIR / "grades.jsonl.gz"


def authenticate(reply, boxes, images, digest):
    assert reply["request"] == digest
    dest = reply["address"]
    if dest is None:
        assert reply["paths"] == [] and all(
            reply[k] is None for k in ("key", "position", "single", "right", "crop", "stream")
        )
        return 0
    assert all(str(reply[k]) in images for k in ("key", "address", "single", "right"))
    assert boxes[dest] == reply["position"]
    assert images[str(dest)] == dict(crop=reply["crop"], stream=reply["stream"])
    weights = np.asarray(reply["paths"], np.float64)
    assert len(weights) == len(boxes) and np.all(weights >= 0)
    assert 0 <= reply["key_mass"] <= 1.00001 and 0 < reply["mass"] <= 1.00001
    assert np.isclose(weights.sum(), reply["mass"], rtol=2e-5, atol=1e-7)
    return 1


def replay(record, src, image, archive, used):
    replies = record["replies"]
    boxes = record["proposals"]
    images = record["pictures"]
    assert len(boxes) == 192 and src["id"] == record["id"] and src["source"] == record["source"]
    for index, pair in images.items():
        i = int(index)
        assert 0 <= i < len(boxes)
        a, b, x, y = boxes[i]
        assert 0 <= a < x <= image.width and 0 <= b < y <= image.height
        crop = image.crop((a, b, x, y)).convert("RGBA")
        assert png(crop) == e.payload(archive, pair["crop"])
        part = e.payload(archive, pair["stream"])
        (cell,) = Folio.read(part).cells
        assert cell.text is None and (cell.width, cell.height) == crop.size
        assert cell.rgba == crop.tobytes()
        used.update(pair.values())
    needed = [q["pictures"][f] for f in ink.TYPE for q in src["queries"]] + [None]
    complete = sum(authenticate(r, boxes, images, x) for x, r in zip(needed, replies, strict=True))
    return len(images), complete, len(needed) - complete


def close(pin):
    freeze, rows = e.authentic(pin)
    seen = set()
    checks = []
    with ExitStack() as stack, ZipFile(e.PIXELS) as archive, gzip.open(e.LOG, "rt") as log:
        zips = {}
        for r, line in zip(rows, log, strict=True):
            image = c.read_page(r, zips, stack)
            checks.append(replay(json.loads(line), r, image, archive, seen))
        assert seen == set(archive.namelist()) and len(seen) == freeze["images"]
    crops, returned, failed = map(int, np.sum(checks, 0))
    assert returned + failed == freeze["invocations"]
    return rows, dict(crops=crops, distinct=len(seen), returned=returned, failed=failed)


def stats(box, truth):
    if box is None:
        return dict(hit=0, iou=0.0, center=0, coverage=0.0)
    n, m, t = ink.spatial(box, truth)
    a, b, c, d = box
    x, y, z, w = truth
    return dict(
        hit=int(n * 2 >= m + t - n),
        iou=n / (m + t - n),
        center=int(2 * a <= x + z < 2 * c and 2 * b <= y + w < 2 * d),
        coverage=n / t,
    )


def align(r, g, record):
    assert r["id"] == g["id"] == record["id"]
    queries, answers = r["queries"], g["references"]
    n = len(queries)
    props = record["proposals"]
    replies = record["replies"]

    def region(index):
        return props[index] if index is not None else None

    for j, (query, answer) in enumerate(zip(queries, answers, strict=True)):
        key, value = answer["label"], answer["box"]
        supported = [k for k in props if k[0] < k[2] and k[1] < k[3]]
        key_iou = max((ink.iou(k, key) for k in supported), default=0.0)
        answer_iou = max((ink.iou(k, value) for k in supported), default=0.0)
        for f, face in enumerate(ink.TYPE):
            target = replies[f * n + j]
            other = query["partner_" + face]
            keep = answer["exchange_" + face]
            assert keep == (other is not None and ink.iou(value, answers[other]["box"]) < 0.1)
            assert other is None or queries[other]["pictures"][face] != query["pictures"][face]
            arms = dict(
                marginal=target["address"],
                single=target["single"],
                right=target["right"],
                empty=replies[-1]["address"],
            )
            if keep:
                arms["exchange"] = replies[f * n + other]["address"]
            performance = {k: stats(region(i), value) for k, i in arms.items()}
            performance["key"] = stats(region(target["key"]), key)
            assert performance["marginal"]["iou"] <= answer_iou and performance["key"]["iou"] <= key_iou
            yield dict(
                id=r["id"],
                language=r["lang"],
                field=j,
                face=face,
                novel=not answer["seen"],
                different=g["different"],
                complex=not answer["right"],
                exchange=keep,
                key_available=int(key_iou >= 0.5),
                answer_available=int(answer_iou >= 0.5),
                both_available=int(min(key_iou, answer_iou) >= 0.5),
                grades=performance,
            )


def columns(rows, exchange):
    arms = ["marginal", "right", "empty", "single", "key"]
    if exchange:
        arms.append("exchange")
    keys = [arm + "_" + m for arm in arms for m in ("hit", "iou", "center", "coverage")]
    keys += ["key_available", "answer_available", "both_available"]
    baseline = ["right", "empty", "single"]
    if exchange:
        baseline.append("exchange")
    keys += ["over_" + arm for arm in baseline]
    table = {}
    for row in rows:
        z = row["grades"]
        acc = z["marginal"]["hit"]
        values = [z[a][m] for a in arms for m in ("hit", "iou", "center", "coverage")]
        values += [row["key_available"], row["answer_available"], row["both_available"]]
        values += [acc - z[a]["hit"] for a in baseline]
        table.setdefault(row["id"], []).append(values)
    return keys, np.asarray([np.mean(v, 0) for v in table.values()])


def record(keys, point, draws):
    low, high = np.percentile(draws, (2.5, 97.5), axis=0)
    intervals = {
        k: [float(low[j]), float(high[j])]
        for j, k in enumerate(keys)
        if k.startswith("over_") or k == "marginal_hit"
    }
    return dict(scores=dict(zip(keys, point.tolist(), strict=True)), intervals=intervals)


def estimate(rows, exchange, count=10000):
    languages = {}
    common = []
    for i, k in enumerate(d.ALL):
        observations = [u for u in rows if u["language"] == k and (not exchange or u["exchange"])]
        keys, means = columns(observations, exchange)
        n = len(means)
        if not n:
            languages[k] = None
            continue
        rng = np.random.Generator(np.random.PCG64(617332 + i))
        sample = rng.integers(n, size=(count, n))
        weights = np.zeros((count, n), np.int16)
        np.add.at(weights, (np.arange(count)[:, None], sample), 1)
        draws = (weights @ means) / n
        point = means.mean(0)
        raw = {
            m: sum(r["grades"][m]["hit"] for r in observations)
            for m in ("marginal", "single", "right", "empty", "key")
        }
        if exchange:
            raw["exchange"] = sum(r["grades"]["exchange"]["hit"] for r in observations)
        languages[k] = dict(pages=n, queries=len(observations), raw=raw, **record(keys, point, draws))
        if k in d.LANGUAGES:
            common.append((point, draws))
    pooled = None
    if len(common) == len(d.LANGUAGES):
        pooled = record(keys, np.mean([p for p, _ in common], 0), np.mean([a for _, a in common], 0))
    return dict(languages=languages, equal=pooled)


def decision(by_group):
    def good(group, metric):
        exchange = metric == "exchange"
        view = by_group[group]["exchanges" if exchange else "full"]["equal"]
        return view is not None and view["intervals"]["over_" + metric][0] > 0

    everything = by_group["all"]["full"]
    avg = everything["equal"]
    conditions = dict(
        average=avg is not None and avg["scores"]["marginal_hit"] >= 0.5,
        minimum=all(
            everything["languages"][k] is not None
            and everything["languages"][k]["scores"]["marginal_hit"] >= 0.35
            for k in d.LANGUAGES
        ),
        over_empty=good("all", "empty"),
    )
    for group in ("all", "novel", "complex"):
        for control in ("right", "exchange"):
            conditions[f"{group}_over_{control}"] = good(group, control)
    return dict(
        conditions=conditions, passes=all(conditions.values()), over_single=good("all", "single")
    )


def report(rows, replicates=10000):
    result = {}
    for f in ink.TYPE:
        groups = {}
        for group in ("all", "novel", "complex", "different"):
            section = [r for r in rows if r["face"] == f and (group == "all" or r[group])]
            groups[group] = dict(
                full=estimate(section, False, replicates), exchanges=estimate(section, True, replicates)
            )
        result[f] = dict(groups=groups, **decision(groups))
    return dict(
        prints=result,
        useful=all(r["passes"] for r in result.values()),
        aggregation=all(r["over_single"] for r in result.values()),
    )


def main(pin):
    root = bounds(8, False)
    start = perf_counter()
    if RESULT.exists() or GRADES.exists():
        raise FileExistsError("Preserve first grade")
    sources, checks = close(pin)
    references = d.open_rows(c.MATERIAL, d.LABELS)
    rows = []
    with gzip.open(e.LOG, "rt", encoding="utf8") as log, gzip.open(GRADES, "xt", encoding="utf8") as f:
        for source, truth, line in zip(sources, references, log, strict=True):
            for item in align(source, truth, json.loads(line)):
                f.write(json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n")
                rows.append(item)
    assert len(rows) == 9520
    results = report(rows)
    check.save(
        RESULT,
        dict(
            freeze=pin,
            verified=checks,
            grader=d.sha(__file__),
            grades=d.sha(GRADES),
            observations=len(rows),
            **results,
            cost=receipt(root, start),
        ),
    )
    print(d.sha(RESULT))


if __name__ == "__main__":
    main(*sys.argv[1:])
