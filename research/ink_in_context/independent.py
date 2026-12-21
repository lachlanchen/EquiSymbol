"""A second implementation uses original pixels, alternate decoding and integer votes.

Does not import the scorer or the model. Condition on the frozen positions,
vectors, query order, and independently committed splits. Recount each
paragraph before resampling articles. Verify the candidate eligibility limit
without clipping the reference to the proposed cut.
"""

from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
import math
from struct import pack
import sys
from zipfile import ZipFile
import cv2
import numpy as np

from .study import c, R, E, CACHE, admission, publish, receive, original

A = ("predict", "place", "ordinary", "transfer", "appearance")
S = ("predict", "place", "scale", "equi", "rotate")
NAMES = tuple(f"{a}-{s}" for a in S for s in range(1200408, 1200413))


def raster(store, key, suffix=".png"):
    data = store.read(key + suffix)
    if sha256(data).hexdigest() != key:
        raise ValueError("Source changed")
    a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if a.ndim == 2:
        return 255 - a
    if (
        a.shape[-1] != 4
        or not np.all(a[:, :, 3] == 255)
        or not np.all(a[:, :, :3] == a[:, :, :1])
    ):
        raise ValueError("Unexpected transparency or colour")
    return 255 - a[:, :, 0]


def code(image):
    n, w = image.shape
    if (
        n <= 0
        or w <= 0
        or not (
            image[0].any()
            and image[-1].any()
            and image[:, 0].any()
            and image[:, -1].any()
        )
    ):
        raise ValueError("Failed tightness")
    return sha256(pack("<ii", n, w) + image.tobytes()).hexdigest()


def crop(a, box):
    x, y, r, b = box
    ret = a[y:b, x:r]
    if ret.size == 0 or ret.shape != (b - y, r - x):
        raise ValueError("Bad rectangle")
    return ret


def addresses(ground, boxes, candidates, page, output):
    mask = np.full(page.shape, -1, dtype=np.int16)
    lengths = []
    for idx, t in enumerate(ground):
        bits = crop(page, t["rect"])
        if code(bits) != t["key"]:
            raise ValueError("Reference crop")
        select = crop(mask, t["rect"])
        if not (select == -1).all():
            raise ValueError("Overlapping reference")
        select[bits != 0] = idx
        lengths.append(int(np.count_nonzero(bits)))
    roles = []
    for b, h in zip(boxes, candidates, strict=True):
        x = crop(page, b)
        photo = raster(output, h["png"])
        if not np.array_equal(x, photo):
            raise ValueError("Different return bytes")
        _ = code(photo)
        counts = Counter(crop(mask, b)[x != 0].tolist())
        keys = [
            key
            for key, v in counts.items()
            if key >= 0 and v == lengths[key] and len(counts) == 1
        ]
        roles.append(keys[0] if keys else -1)
    return roles


def index(a, options):
    if len(a["logs"]) != len(options):
        raise ValueError("Candidate length")
    if not options:
        if a["pick"] is not None or a["stop"] != "abstain" or a["png"] is not None:
            raise ValueError("Abstention")
        return None
    v = int(np.argmax(np.asarray(a["logs"])))
    if (
        v != a["pick"]
        or a["stop"] != "complete"
        or any(a[k] != options[v][k] for k in ("png", "eqg"))
    ):
        raise ValueError("Pick or picture")
    return v


def examine(answer, replica, labels, given, scored, extra, paper, returns, scope):
    records = defaultdict(list)
    available = 0
    complete = 0
    n = 2 if given["source"] == "two" else 4
    observations = []
    for edition in ("first", "second"):
        image = raster(paper, given["images"][edition], "" if n == 2 else ".png")
        state = answer["methods"][edition]
        boxes = state["boxes"]
        options = state["candidates"]
        hits = addresses(labels[edition], boxes, options, image, returns)
        observations.append(hits)
        available += sum(x in hits for x in (0, 1))
        complete += sum(x != -1 for x in hits)
        if hits != scored["hits"][edition]:
            raise ValueError("Role tally")
        for j in range(2):
            per_request = {}
            for views in state["views"].values():
                assert views[j]["ask"] == given["ask"][j]
                per_request.update(views[j]["arms"])
            trial = replica["views"][edition][j]
            assert trial["ask"] == given["ask"][j]
            per_request.update(trial["arms"])
            assert set(per_request) == set(A + NAMES)
            for a, r in per_request.items():
                i = index(r, options)
                records[a].append((i, hits[i] if i is not None else None, r["opaque"]))
    assert (
        available == scored["desired"]
        and complete == scored["exact"]
        and (available == 4) == scored["available"]
    )
    example = {}
    for key, series in records.items():
        chosen, roles, unknown = zip(*series, strict=True)
        right = sum(x == y for x, y in zip(roles, (0, 1, 0, 1), strict=True))
        wrong = sum(x == y for x, y in zip(roles, (1, 0, 1, 0), strict=True))
        if key in A:
            tally = dict(
                all=right == 4,
                individual=right,
                reverse=wrong == 4,
                replaced=wrong,
                opaque=sum(unknown),
                same=sum(
                    chosen[i] is not None and chosen[i] == chosen[i + 1] for i in (0, 2)
                ),
                missing=roles.count(None),
                other=roles.count(-1),
                distractor=sum(x in (2, 3) for x in roles),
            )
            assert all(scored["arms"][key][k] == v for k, v in tally.items())
            example[key + "-reverse"] = int(wrong == 4)
        else:
            arm, seed = key.split("-")
            assert right == extra["correct"][arm][int(seed) - 1200408]
        example[key] = int(right == 4)
    scope["cuts"] += sum(map(len, observations))
    scope["alarms"] += int(bool(answer["methods"]["plain"]["boxes"]))
    scope["plain"] += len(answer["methods"]["plain"]["boxes"])
    scope["complete"] += complete
    scope["available"] += int(available == 4)
    scope["issues"] += sum(map(len, records.values()))
    return example


def check_stats(first, repeat, groups):
    instances = list(groups.values())
    n = len(instances)
    repeats = len(instances[0])
    assert all(len(a) == repeats for a in instances)
    assert n == first["units"] == repeat["articles"]
    draws = np.random.default_rng(1200408).integers(0, n, size=(10000, n))
    trials = Counter()
    biggest = 0
    for copy, summary in enumerate([first, repeat]):
        count = 5 if copy else 1
        total = n * repeats * count

        def sums(name):
            keys = (
                [name]
                if not copy
                else [name + "-" + str(seed) for seed in range(1200408, 1200413)]
            )
            return np.array(
                [[[r[key] for key in keys] for r in item] for item in instances]
            )

        for name, m in summary["arms"].items():
            tally = sums(name)
            if copy:
                assert tally.sum((0, 1)).tolist() == m["correct"]
            else:
                assert tally.sum() == m["all"]
        for title, value in summary["comparisons"].items():
            lhs, rhs = title.split("-vs-")
            d = sums(lhs) - sums(rhs)
            if not copy:
                assert np.sum(d > 0) == value["gain"] and np.sum(d < 0) == value["loss"]
            delta = d.sum((1, 2))[draws].sum(1)
            interval = []
            for alpha in (0.025, 0.975):
                off = 9999 * alpha
                k = math.floor(off)
                z = np.partition(delta, (k, k + 1))
                interval.append((z[k] + (off - k) * (z[k + 1] - z[k])) / total)
            biggest = max(
                biggest,
                abs(d.sum() / total - value["mean"]),
                max(abs(interval[j] - value["bounds"][j]) for j in range(2)),
            )
            trials["intervals"] += 1
    if biggest > 5e-14:
        raise ArithmeticError("Bootstrap disagreement")
    return trials["intervals"], float(biggest)


def main(external):
    t = admission("recount")
    cv2.setNumThreads(1)
    details = receive("distances", external)
    primary = receive("result", details["primary"])
    more = receive("replicas", details["replicas"])
    seal = receive("freeze", primary["freeze"])
    meta = receive("sources", seal["source"])
    out = CACHE / "returns"
    first = CACHE / "course"
    records = zip(
        c.consume(E / "cases.jsonl.gz", meta["cases"]),
        c.consume(first / "reference.jsonl.gz", meta["private"]["reference"]),
        c.consume(out / "choices.jsonl.gz", seal["files"]["choices.jsonl.gz"]),
        c.consume(CACHE / "geometry-replies.jsonl.gz", more["rows"]),
        c.consume(E / "grades.jsonl.gz", primary["grades"]),
        c.consume(E / "distance-grades.jsonl.gz", details["grades"]),
        strict=True,
    )
    boards = defaultdict(lambda: defaultdict(list))
    stats = defaultdict(Counter)
    with ExitStack() as stack:

        def fetch(file, digest):
            return stack.enter_context(ZipFile(c.check(file, digest)))

        answer = fetch(out / "pixels.zip", seal["files"]["pixels.zip"])
        paper = {
            "two": fetch(
                c.HOME / "inline-reading/pixels.zip",
                original("inline-reading/sources")["pixels"],
            ),
            "four": fetch(first / "four.zip", meta["archives"]["four.zip"]),
        }
        for i, (r, g, x, y, u, v) in enumerate(records):
            assert all(z["i"] == i and z["key"] == r["key"] for z in (x, y, u, v))
            label = r["source"] + "-" + r["lang"]
            group = r["article"] if r["source"] == "four" else r["key"]
            sample = examine(x, y, g, r, u, v, paper[r["source"]], answer, stats[label])
            boards[label][group].append(sample)
    max_error = 0.0
    total = 0
    for label, items in boards.items():
        p = primary["groups"][label]
        s = stats[label]
        assert (
            s["cuts"] == p["all_cuts"]
            and s["plain"] == p["plain_count"]
            and s["alarms"] == p["false_alarms"]
        )
        assert s["complete"] == p["exact"] and s["available"] == p["available"]
        number, err = check_stats(p, details["groups"][label], items)
        max_error = max(max_error, err)
        total += number
    count = sum(v["issues"] for v in stats.values())
    if count != 71280 or total != 150:
        raise ArithmeticError("Incomplete paired comparison")
    publish(
        "recount",
        dict(
            main=details["primary"],
            distance=external,
            calls=count,
            intervals=total,
            drift=max_error,
            stats={k: dict(v) for k, v in stats.items()},
        ),
        t,
        E / "result.json",
        E / "distances.json",
        E / "replicas.json",
        E / "freeze.json",
        R / "independent.py",
        E / "grades.jsonl.gz",
        E / "distance-grades.jsonl.gz",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
