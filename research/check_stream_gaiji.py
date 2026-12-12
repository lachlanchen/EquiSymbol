"""Re-read the local pixels and exported interactive streams without the original scorer."""

from __future__ import annotations
from collections import Counter
import gzip
import struct
import sys
import hashlib
import json
import time
import math
from statistics import median
import numpy as np
from PIL import Image
from research.stream_gaiji import PUBLIC, LOCAL, TRUTH, PAGES, sha, read, write, cpu, receipt, language
from radial.stream_exchange import loads, dumps


def rows(path, pin):
    p = LOCAL / path
    assert sha(p) == pin
    return [json.loads(line) for line in gzip.open(p)]


def shrink(img, b):
    x, y, r, s = b
    j, i = np.nonzero(img[y:s, x:r])
    if len(i):
        return [int(k) for k in (x + i.min(), y + j.min(), x + i.max() + 1, y + j.max() + 1)]


def overlap(img, a, b):
    x, y, r, s = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if x >= r or y >= s:
        return False, False

    def area(u, v, m, n):
        return (m - u) * (n - v)

    def ink(u, v, m, n):
        return int(np.count_nonzero(img[v:n, u:m]))

    meet = area(x, y, r, s)
    both = ink(x, y, r, s)
    return bool(meet / (area(*a) + area(*b) - meet) >= 0.5), bool(
        both >= math.ceil(19 * ink(*a) / 20) and 10 * both >= 9 * ink(*b)
    )


def count(pairs):
    assignment = {}

    def assign(i, used):
        for col, on in enumerate(pairs[i]):
            if not on or col in used:
                continue
            used.add(col)
            if col not in assignment or assign(assignment[col], used):
                assignment[col] = i
                return True
        return False

    return sum(assign(i, set()) for i in range(len(pairs)))


def compare(gray, truth, found):
    links = [[overlap(gray, a, b) for b in found] for a in truth]
    m = [[v[0] for v in line] for line in links]
    n = count(m)
    return dict(
        tp=n,
        pred=len(found),
        clean=count([[v[1] for v in line] for line in links]),
        exact_order=len(truth) == len(found) and all(x[i] for i, x in enumerate(m)),
        fp=len(found) - n,
        fn=len(truth) - n,
    )


def main(pin):
    t = time.perf_counter()
    cg = cpu()
    out = PUBLIC / "replay.json"
    assert sha(PUBLIC / "result.json") == pin and not out.exists()
    r = read(PUBLIC / "result.json")
    assert r["freeze"] == sha(PUBLIC / "freeze.json")
    f = read(PUBLIC / "freeze.json")
    assert f["source"] == sha(PUBLIC / "sources.json")
    assert sha(TRUTH) == read(PUBLIC / "sources.json")["private_truth"]
    gold = read(TRUTH)
    preds = rows("emissions.jsonl.gz", f["archive"])
    report = rows("scores.jsonl.gz", r["grades"])
    counts = {k: Counter() for k in r["arms"]}
    order = Counter()
    exact = Counter()
    n = 0
    examples = {}
    _, joint = language()
    latency = []
    for p, y, g in zip(preds, gold, report, strict=True):
        i = p["id"]
        assert i == y["id"] == g["id"] and p["source"] == y["source"]
        path = PAGES / (p["source"] + ".png")
        assert sha(path) == p["source"]
        image = Image.open(path).convert("RGBA")
        gray = np.asarray(image.convert("L")) < 180
        truth = [shrink(gray, x) for x in y["rects"]]
        assert truth == y["gold"]
        boxes = {}
        for a, obj in {**p["arms"], "all": p["all"]}.items():
            boxes[a] = []
            for s in obj["marks"]:
                b = s["box"]
                roi = image.crop(b)
                buf = struct.pack("<2I", *roi.size) + roi.tobytes()
                assert hashlib.sha256(buf).hexdigest() == s["rgba"]
                n += 1
                boxes[a].append(b)
        boxes["all_tight"] = [q for b in boxes["all"] if (q := shrink(gray, b))]
        for a, b in boxes.items():
            c = compare(gray, truth, b)
            assert c == g["arms"][a]
            counts[a].update(c)
            if truth and c["exact_order"]:
                order[a] += 1
            exact[a] += sum(x in b for x in truth)
        m = g["arms"]["switch"]
        for k in ("tp", "fp", "fn"):
            if m[k]:
                examples.setdefault(k, i)
        latency.append(p["seconds"]["detector"] + p["seconds"]["gate"])
    for a, row in counts.items():
        expected = r["arms"][a]
        assert order[a] == expected["ordered_positive"] and row["exact_order"] == expected["ordered_all"]
        assert all(expected[k] == v for k, v in row.items() if k != "exact_order")
    ui = []
    for i in sorted(set(examples.values())):
        p = preds[i]
        root = LOCAL.parent / "studio"
        file = root / f"gaiji-{i}.eqg"
        other = root / f"gaiji-raw-{i}.eqg"
        assert sha(file) == p["carrier"]
        body = joint.read(loads(file.read_bytes(), joint)).cells
        start = joint.read(loads(other.read_bytes(), joint)).cells
        assert dumps(joint.encode(body.strip_labels())) == file.read_bytes()
        assert dumps(joint.encode(start.strip_labels())) == other.read_bytes()
        bits = sorted(body.cells[j].digest for j in p["positions"])
        assert bits == sorted(v["rgba"] for v in p["arms"]["switch"]["marks"])
        ui.append(
            dict(
                id=i,
                source=p["source"],
                export=sha(file),
                original=sha(other),
                cells=len(body),
                original_cells=len(start),
                pictures=len(bits),
            )
        )
    write(
        out,
        dict(
            result=pin,
            code=sha(__file__),
            pages=len(preds),
            crops=n,
            counts=counts,
            exact_tight_boxes=exact,
            examples=examples,
            ui=ui,
            desktop={x: sha(x) for x in ("radial/stream_desk.py", "radial/desk/desk.js")},
            gate_plus_detector_median_s=median(latency),
            cost=receipt(cg, t),
        ),
    )
    print("verified", sha(out), n, exact, median(latency))


if __name__ == "__main__":
    main(sys.argv[1])
