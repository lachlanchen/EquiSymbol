"""Check the physical joins by native pixels, then bootstrap by resampling article multiplicities."""

from collections import Counter
from struct import pack
from zipfile import ZipFile
import sys
import numpy as np
import cv2

from research.ink_in_context import compose, study as old, produce
from .study import (
    c,
    R,
    K,
    W,
    N,
    EDIT,
    FILES,
    ARMS,
    PAST,
    TYPES,
    SEED,
    images,
    locked,
    start,
    publish,
    receipt,
    closure,
)


def plate(z, name, suffix=".png"):
    raw = z.read(name + suffix)
    assert c.digest(raw) == name
    x = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if x.ndim == 3:
        assert (
            x.shape[2] == 4
            and np.all(x[:, :, 3] == 255)
            and np.all(x[:, :, :3] == x[:, :, :1])
        )
        x = x[:, :, 0]
    return 255 - x


def identity(x):
    return c.digest(pack("<ii", *x.shape) + x.tobytes())


def audit(given, trace, baseline, ref, item, db, store):
    source = given["source"]
    assert (
        item["source"] == source
        and given["lang"] == item["lang"]
        and item["i"] == trace["i"] == baseline["i"]
    )
    assert item["group"] == (given["key"] if source == "two" else given["article"])
    target = {}
    keep = {p: True for p in PAST}
    n = 0
    complete = True
    ceiling = True
    for mode in EDIT:
        block = trace["images"][mode]
        img = plate(
            db[source], given["images"][mode], "" if source == "two" else ".png"
        )
        truth = ref[mode]
        expected = {tuple(x["rect"]): j for j, x in enumerate(truth)}
        assert len(expected) == len(truth)
        for (x, y, r, b), j in expected.items():
            assert identity(img[y:b, x:r]) == truth[j]["key"]
        boxes = block["boxes"]
        assert boxes == baseline["methods"][mode]["boxes"]
        mapping = [expected.get(tuple(x), -1) for x in boxes]
        complete = complete and set(expected).issubset(map(tuple, boxes))
        ceiling = ceiling and (0 in mapping and 1 in mapping)
        for k in PAST:
            claims = baseline["methods"][mode]["views"]["frame"]
            for j, turn in enumerate(claims):
                p = turn["arms"][k]["pick"]
                keep[k] = keep[k] and p is not None and mapping[p] == j
        for channel in TYPES:
            for arm in (*ARMS, "opposite"):
                for j in range(2):
                    u = block["queries"][
                        channel + str(j if arm != "opposite" else 1 - j)
                    ]
                    response = (
                        u["return_by_arm"]["cycle" if arm == "opposite" else arm]
                        if u
                        else None
                    )
                    addr = response["winner"] if response else None
                    if addr is not None:
                        rect = tuple(boxes[addr])
                        x, y, r, b = rect
                        obs = plate(store, response["png"])
                        assert np.array_equal(img[y:b, x:r], obs)
                        if rect in expected:
                            assert truth[expected[rect]]["key"] == identity(obs)
                        assert response["stop"] == "complete"
                    target.setdefault((channel, arm), []).append(
                        (addr, mapping[addr] if addr is not None else None)
                    )
                    n += 1
    assert (
        item["full"] == complete
        and item["ceiling"] == ceiling
        and keep == item["prior"]
    )
    for (channel, arm), values in target.items():
        r = item[channel]["results"][arm]
        assert r["roles"] == [v for a, v in values] and r["indices"] == [
            a for a, v in values
        ]
        correct = sum(v == i % 2 for i, (a, v) in enumerate(values))
        assert r["cells"] == correct and r["whole"] == (correct == 4)
        assert r["missing"] == sum(v is None for a, v in values)
        assert r["other"] == sum(v == -1 for a, v in values)
        assert r["distractor"] == sum(v is not None and v > 1 for a, v in values)
        assert r["swapped"] == sum(v == 1 - i % 2 for i, (a, v) in enumerate(values))
    return n


def check_panel(rows, summary):
    clusters = list(dict.fromkeys(r["group"] for r in rows))
    idx = np.array([clusters.index(r["group"]) for r in rows])
    rng = np.random.Generator(np.random.PCG64(SEED))
    k = len(clusters)
    draws = rng.integers(k, size=(10000, k))
    # Convert each resample to an integer weight vector. No fixed cluster sizes.
    weight = np.zeros((10000, k), np.int16)
    np.add.at(weight, (np.arange(10000)[:, None], draws), 1)
    each = weight[:, idx]
    per = each.sum(axis=1)
    n = 0
    for channel in TYPES:
        report = summary[channel]
        assert report["prints"] == len(rows) and report["clusters"] == k
        scores = {
            a: np.array(
                [int(r[channel]["results"][a]["whole"]) for r in rows], np.int16
            )
            for a in (*ARMS, "opposite")
        }
        for a in PAST:
            scores[a] = np.array([int(r["prior"][a]) for r in rows], np.int16)
        assert {a: int(v.sum()) for a, v in scores.items()} == report["complete"]
        for opponent in (*PAST, "opposite", "single", "all"):
            delta = scores["cycle"] - scores[opponent]
            boots = np.sort((each @ delta) / per)

            def quantile(i):
                return boots[i // 1000] + (boots[1 + i // 1000] - boots[i // 1000]) * (
                    (i % 1000) / 1000
                )

            trial = report["cycle_minus"][opponent]
            assert (trial["gain"], trial["loss"]) == (
                list(delta).count(1),
                list(delta).count(-1),
            )
            assert abs(delta.mean() - trial["mean"]) < 1e-12
            assert abs(quantile(9999 * 25) - trial["low"]) < 1e-12
            assert abs(quantile(9999 * 975) - trial["high"]) < 1e-12
            n += 1
    return n


def main(pin):
    t, b = start("recount", K / "grade.py", R / "result.py")
    result = receipt("result", pin)
    release = closure(result["seal"])
    lock = locked()
    s = old.receive("sources", lock["sources"])
    hist = old.receive("freeze", lock["freeze"])
    old_data = c.consume(
        produce.OUT / produce.FILES[0], hist["files"][produce.FILES[0]]
    )
    questions = c.consume(old.E / "cases.jsonl.gz", s["cases"])
    truths = c.consume(compose.DEST / "reference.jsonl.gz", s["private"]["reference"])
    outputs = c.consume(W / FILES[0], release["files"][FILES[0]])
    grades = list(c.consume(W / "grades.jsonl.gz", result["grades"]))
    assert len(grades) == N
    totals = Counter()
    with images() as db, ZipFile(W / FILES[1]) as z:
        for given, trace, base, ref, grade in zip(
            questions, outputs, old_data, truths, grades, strict=True
        ):
            totals["returns"] += audit(given, trace, base, ref, grade, db, z)
    for group, summary in result["groups"].items():
        source, language = group.split("_")
        part = [
            r
            for r in grades
            if r["source"] == source and language in (r["lang"], "all")
        ]
        totals["intervals"] += check_panel(part, summary)
    assert totals["returns"] == N * 32 and totals["intervals"] == 80
    publish("recount", t, b, result=pin, grades=result["grades"], totals=dict(totals))


if __name__ == "__main__":
    main(*sys.argv[1:])
