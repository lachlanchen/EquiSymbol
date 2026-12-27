"""Separate address sweep, independent decision objectives and response metrics."""

from collections import defaultdict
import hashlib
import struct
import sys
import unicodedata
import numpy as np
import rapidfuzz
from rapidfuzz.distance import LCSseq
from . import pathways as p, study as z, evidence as e, grade, atlas, raw
from .study import c


def boxes(ref, vocabulary, size):
    xx = []
    marked = missing = 0
    for unit, (left, right, top, bottom), label in zip(
        ref["document"], ref["document_bbox"], ref["labels"], strict=True
    ):
        letters = [q for q in unit.lstrip("▁") if not q.isspace()]
        if not letters:
            continue
        relative = [
            1 if unicodedata.east_asian_width(ch) in "WF" else 0.5 for ch in letters
        ]
        scale = (right - left) / sum(relative)
        coordinate = left
        for char, rel in zip(letters, relative):
            d = scale * rel
            col = vocabulary.get(
                char, vocabulary.get(unicodedata.normalize("NFKC", char).lower(), -1)
            )
            row = np.float32(
                [
                    coordinate + d / 2,
                    (top + bottom) / 2,
                    d,
                    bottom - top,
                    col,
                    label != "O",
                ]
            )
            coordinate += d
            marked += int(label != "O")
            missing += int(col == -1)
            if (
                0 <= row[0] < size[0]
                and 0 <= row[1] < size[1]
                and 2 <= row[2] <= 140
                and 4 <= row[3] <= 140
            ):
                xx.append(row)
    return np.asarray(xx, np.float64).reshape(-1, 6), marked, missing


def pairing(coords, targets):
    """Build candidates by a stable horizontal sweep without a spatial tree."""
    link = np.full(len(coords), -1, dtype=np.int64)
    if not len(targets) or not len(coords):
        return link
    x = coords[:, 0]
    left = np.argsort(x)
    xs = x[left]
    dist = np.maximum(2, targets[:, 2:4] / 2)
    start = np.searchsorted(xs, targets[:, 0] - dist[:, 0])
    stop = np.searchsorted(xs, targets[:, 0] + dist[:, 0], side="right")
    amount = stop - start
    i = np.repeat(np.arange(len(targets)), amount)
    j = left[np.arange(len(i)) + np.repeat(start - np.cumsum(amount) + amount, amount)]
    dx = (coords[j, 0] - targets[i, 0]) / dist[i, 0]
    dy = (coords[j, 1] - targets[i, 1]) / dist[i, 1]
    cand = np.flatnonzero(np.maximum(np.abs(dx), np.abs(dy)) <= 1)
    costs = dx[cand] ** 2 + dy[cand] ** 2
    occupied = set()
    for _, a, b in sorted(zip(costs.tolist(), j[cand].tolist(), i[cand].tolist())):
        if link[a] == -1 and b not in occupied:
            link[a] = b
            occupied.add(b)
    return link


def sensor(source, picture, ref, vocabulary):
    true, n, unknown = boxes(ref, vocabulary, picture.size)
    match = pairing(source["coords"].astype(float), true)
    keep = match >= 0
    hits = np.flatnonzero(keep)
    cols = true[match[keep], 4]
    gold = set(hits[true[match[keep], 5].astype(bool)].tolist())
    counts = dict(
        reference=len(true),
        predicted=len(match),
        matched=len(hits),
        known=int(sum(true[:, 4] >= 0)),
        known_matched=int(sum(cols >= 0)),
        correct=int(sum(source["mark"][keep, 0] == cols)),
        isolated=int(sum(source["readback"][keep] == cols)),
        foreground=n,
        available=len(gold),
        unknown=unknown,
        no_reference=int(not text("".join(ref["answer"]))),
    )
    return counts, gold


def text(s):
    return "".join(v for v in unicodedata.normalize("NFKC", s).lower() if v.isalnum())


def numbers(observed, target, addresses, positive, correct):
    x, y = text(observed), text(target)
    nx, ny = len(x), len(y)
    denominator = max(nx + ny, 1)
    order = LCSseq.similarity(x, y)
    counts = defaultdict(int)
    for w in x:
        counts[w] += 1
    for w in y:
        counts[w] -= 1
    shared = nx + ny - sum(map(abs, counts.values()))
    runs = len(addresses) - sum(
        y0 == x0 + 1 for x0, y0 in zip(addresses, addresses[1:])
    )
    return dict(
        sites=len(addresses),
        address=2 * correct / max(1, len(addresses) + positive),
        correct=correct,
        parts=c.digest(observed),
        normalized=int(nx > 0 and y == x),
        literal=int(len(observed) > 0 and observed == target),
        lcs=2 * order / denominator,
        ordered=order,
        characters=nx,
        bag=shared / denominator,
        literal_length=len(observed),
        runs=runs,
    )


def verify_ink(data, picture):
    expected = []
    for x, y, w, h in data["coords"]:
        x0 = max(0, min(picture.width - 1, int(np.floor(float(x) - float(w) / 2))))
        y0 = max(0, min(picture.height - 1, int(np.floor(float(y) - float(h) / 2))))
        x1 = min(picture.width, max(x0 + 1, int(np.ceil(float(x) + float(w) / 2))))
        y1 = min(picture.height, max(y0 + 1, int(np.ceil(float(y) + float(h) / 2))))
        expected.append((x0, y0, x1, y1))
    # The producer rounds edges after binary32 addition. A final ulp can
    # put the real-valued margin on either side of an integer edge.
    changes = 0
    for k, box in enumerate(data["frames"].tolist()):
        if list(expected[k]) != box:
            p0 = data["coords"][k]
            corners = np.r_[
                np.floor(p0[:2] - np.float32(0.5) * p0[2:]),
                np.ceil(p0[:2] + np.float32(0.5) * p0[2:]),
            ]
            assert all(abs(a - b) <= 1 for a, b in zip(box, expected[k]))
            assert [
                max(i, min(x, y))
                for i, x, y in zip(
                    [0, 0, 1, 1],
                    corners.tolist(),
                    [
                        picture.width - 1,
                        picture.height - 1,
                        picture.width,
                        picture.height,
                    ],
                )
            ] == box
            changes += 1
    rgb = np.asarray(picture)
    cells = []
    for a, b, u, v in data["frames"].tolist():
        raw0 = rgb[b:v, a:u].tobytes()
        cells.append(struct.pack("<II", u - a, v - b) + raw0)
    assert b"".join(x[8:] for x in cells) == data["rgb"].tobytes()
    return cells, changes


def sizes(n):
    current = 1
    while True:
        yield current
        if current == n:
            break
        current = min(n, current + max(1, current // 32))


def independent(post, rule, ids):
    """Confirm optimality from the raw probabilities. Return score discrepancy
    relative to this independent floating point calculation, including ties.
    """
    if not len(post):
        assert ids == []
        return 0.0
    if rule == "prior":
        # All feasible pairs of edges, including at window boundaries.
        cut = np.r_[0, np.flatnonzero(np.diff(post[:, 0])) + 1, len(post)]
        best = None
        for a, b in zip(cut, cut[1:]):
            w = post[a:b].astype(float)
            j = np.arange(len(w))
            index = j[:, None] + np.arange(min(len(w), 128))
            scores = w[:, 1:2] + np.where(
                index < len(w), w[index.clip(max=len(w) - 1), 2], -np.inf
            )
            i, k = divmod(int(scores.argmax()), scores.shape[1])
            item = (float(scores[i, k]), -int(w[0, 0] + i), -int(w[0, 0] + i + k + 1))
            best = item if best is None else max(best, item)
        assert list(range(-best[1], -best[2])) == ids
        return 0.0
    probability = post[:, 0].astype(float)
    n = len(probability)
    if rule == "threshold":
        assert [i for i, v in enumerate(probability) if v > 0.5] == ids
        return 0.0
    if rule == "mean":
        rank = sorted(range(n), key=lambda j: -probability[j])
        values = probability[rank].cumsum() / (probability.sum() + np.arange(1, n + 1))
        assert sorted(rank[: int(values.argmax()) + 1]) == ids
        return 0.0
    assert rule in ("grid", "continuous") and len(ids) > 0
    lengths = np.fromiter(sizes(n), dtype=np.int64)
    assert len(ids) in lengths
    if rule == "continuous":
        assert ids == list(range(ids[0], ids[0] + len(ids)))
    pivot = 8192
    residual = np.ones(len(lengths))
    vectors = []
    while pivot:
        vectors.append(residual * ((2 * np.sqrt(pivot)) / (pivot + lengths)))
        residual = residual * (lengths - pivot) / (lengths + pivot)
        pivot //= 2
    scores = (np.asarray(vectors).T @ post[:, 1:].astype(float).T) * probability
    supplied = scores[lengths == len(ids)][0, ids].sum()
    if rule == "grid":
        # Ascending sort and reverse cumulative sums.
        ranked = np.sort(scores, axis=1)[:, ::-1]
        best = np.max(np.cumsum(ranked, axis=1)[np.arange(len(lengths)), lengths - 1])
    else:
        sums = np.zeros((len(lengths), n + 1))
        np.cumsum(scores, axis=1, out=sums[:, 1:])
        best = max(np.max(sums[i, k:] - sums[i, :-k]) for i, k in enumerate(lengths))
    assert abs(best - supplied) < 1e-8
    return float(abs(best - supplied))


def verify_grades(result, release, source, units):
    records = list(z.lines(release, e.RECORD))
    grades = list(z.lines(result, grade.CHECKS))
    targets = grade.truth(source, units)
    vocabulary, names = atlas.names()
    dupe = []
    errors = []
    all_counts = defaultdict(int)
    with e.archive(release, e.BANK) as bank, e.archive(
        release, e.SCORES
    ) as scores, e.archive(source, "sample.zip") as pictures:

        def fetch(index):
            d, h = e.load(bank, index)
            assert records[index]["bank"] == h
            picture = raw.decode(pictures.read(units[index]["sha"]))
            cells, adjust = verify_ink(d, picture)
            return d, picture, cells, adjust

        current = fetch(0)
        for i, (unit, item, test) in enumerate(
            zip(units, records, grades, strict=True)
        ):
            next_page = fetch((i + 1) % len(units))
            doc = targets[i]
            goal = "".join(doc["answer"])
            assert test["source"] == unit["sha"] and test["expected"] == c.digest(goal)
            counts, hit = sensor(current[0], current[1], doc, vocabulary)
            assert counts == test["sensor"]
            for k, val in counts.items():
                all_counts[k] += val
            matrices, h = e.load(scores, i)
            assert h == item["scores"]
            for k, arm in item["emitted"].items():
                role = (
                    ("transfer", "normal", "prior")
                    if k == "transfer"
                    else tuple(k.split("/"))
                )
                ids = arm["sites"]
                who = next_page if role[1] == "other_p" else current
                correct = 0 if who is next_page else len(hit.intersection(ids))
                text1 = "".join(names[who[0]["readback"][j]] for j in ids)
                b = struct.pack("<I", len(ids)) + b"".join(who[2][j] for j in ids)
                assert hashlib.sha256(b).hexdigest() == arm["ink"]
                assert test["grades"][k] == numbers(
                    text1, goal, ids, counts["foreground"], correct
                )
                errors.append(independent(matrices["_".join(role[:2])], role[2], ids))
            dupe.append(current[3])
            current = next_page
            if (i + 1) % 32 == 0:
                print("verified", i + 1, len(errors), flush=True)
    for key, n in all_counts.items():
        assert result["sensor"][key] == n
    assert len(errors) == 13 * result["questions"]
    return grades, dict(
        rounding=sum(dupe),
        max_delta=max(errors),
        decisions=len(errors),
        opened=len(grades),
    )


def paired(result, rows):
    n = len(rows)
    rng = np.random.Generator(np.random.PCG64(result["seed"]))
    weights = np.asarray(
        [np.bincount(rng.integers(n, size=n), minlength=n) / n for _ in range(10000)]
    )
    residual = 0.0
    checked = 0
    for metric in ("lcs", "address", "literal", "normalized", "bag"):

        def seq(k):
            return np.asarray([r["grades"][k][metric] for r in rows])

        primary = seq("predict/normal/grid")
        for k, item in result["compared_to_predict"].items():
            y = seq(k)
            assert abs(y.mean() - result["averages"][k][metric]) < 1e-13
            diff = primary - y
            target = item[metric]
            lo, hi = np.quantile(weights @ diff, [0.025, 0.975])
            residual = max(
                residual,
                abs(lo - target["low"]),
                abs(hi - target["high"]),
                abs(diff.mean() - target["delta"]),
            )
            assert target["wins"] == int((diff > 0).sum()) and target["losses"] == int(
                (diff < 0).sum()
            )
            checked += 1
    assert residual < 1e-11 and checked == 65
    return dict(intervals=checked, max_error=float(residual))


def main(pin):
    t, bound = p.start(
        "recount",
        z.R / "recount.py",
        z.R / "grade.py",
        z.path("result"),
        z.path("seal"),
        z.path("write"),
        *e.files(),
    )
    result = z.read("result", pin)
    release, source, units = grade.open_both(result["seal"])
    rows, counts = verify_grades(result, release, source, units)
    z.publish(
        "recount",
        t,
        bound,
        result=pin,
        library=rapidfuzz.__version__,
        **counts,
        **paired(result, rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
