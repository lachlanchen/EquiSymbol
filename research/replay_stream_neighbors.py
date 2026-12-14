"""Independent overlap, purity, maximum cardinality, stream and work-level checks."""

from collections import Counter, defaultdict
from hashlib import sha256
from time import perf_counter
import sys
from zipfile import ZipFile
import math
import numpy as np
from research import grade_stream_neighbors as grade
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write

HERE = "research/replay_stream_neighbors.py"
run = grade.run
OUT = run.fit.PUBLIC / "replay.json"


def tighten(page, p):
    x, y, r, b = p
    region = page.crop((x, y, r, b))
    box = region.point([255] * 180 + [0] * 76).getbbox()
    if not box:
        return None
    return box[0] + x, box[1] + y, box[2] + x, box[3] + y


def ink(page, b):
    return sum(page.crop(b).histogram()[:180])


def compare(page, a, b):
    if b is None:
        return False, False
    x, y = max(a[0], b[0]), max(a[1], b[1])
    r, s = min(a[2], b[2]), min(a[3], b[3])
    if x >= r or y >= s:
        return False, False

    def area(t):
        return (t[2] - t[0]) * (t[3] - t[1])

    rect = (x, y, r, s)
    cross = ink(page, rect)
    return 3 * area(rect) >= area(a) + area(b), cross * 20 >= 19 * ink(
        page, a
    ) and cross * 10 >= 9 * ink(page, b)


def links(edges, indices):
    owner = {}

    def place(k, seen):
        for j in edges[k]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or place(owner[j], seen):
                owner[j] = k
                return True
        return False

    return sum(place(k, set()) for k in indices)


def proof(page, truth, marks, scores, english):
    dense = []
    pure = []
    for t in truth:
        a = []
        c = []
        for j, m in enumerate(marks):
            ok, h = compare(page, t, m)
            if ok:
                a.append(j)
            if h and (english or ok):
                c.append(j)
        dense.append(a)
        pure.append(c)
    ambiguous = 0
    for key, claim, e in (("hit", "exact", dense), ("clean", "inorder", pure)):
        pred = scores[key]
        assert pred == sorted(set(pred))
        assert links(e, range(len(truth))) == len(pred) == links(e, pred)
        assert (len(truth) == len(marks) and all(j in options for j, options in enumerate(e))) == scores[
            claim
        ]
        ambiguous += int(len(pred) < sum(bool(q) for q in e))
    return ambiguous


def gates(outputs):
    # Use a single table of per-work numerators and denominators for all arms.
    files = sorted(outputs)
    totals = np.array([outputs[k] for k in files], dtype=np.int64)
    rng = np.random.Generator(np.random.PCG64(20261221))
    orders = rng.integers(0, len(files), size=(10_000, len(files)))
    counts = np.zeros(orders.shape, dtype=np.int32)
    for m, x in zip(counts, orders, strict=True):
        m[:] = np.bincount(x, minlength=len(files))
    m = counts @ totals
    valid = m[m[:, 0] != 0]
    ci = {}
    for j, arm in enumerate(run.CONDITIONS[:-1], 1):
        interval = (valid[:, -1] / valid[:, 0]) - (valid[:, j] / valid[:, 0])
        ci[arm] = np.percentile(interval, [2.5, 97.5]).tolist()
    return ci, len(valid)


def replay(pin):
    start = perf_counter()
    cg = grade.cpu()
    assert __debug__ and sha(grade.OUT) == pin and not OUT.exists()
    result = read(grade.OUT)
    f = run.validate(result["freeze"])
    assert all(sha(p) == v for p, v in result["code"].items())
    _, joint = run.language()
    fixed = f["bindings"]["threshold"]
    ledger = load_rows(grade.LEDGER, result["rows"])
    original = load_rows(run.FOLDER / run.RECORDS, f["files"][run.RECORDS])
    per_file = defaultdict(lambda: np.zeros(4, np.int64))
    observed = {k: defaultdict(Counter) for k in run.CONDITIONS}
    known = set()
    checks = Counter()
    with ZipFile(run.FOLDER / run.BLOBS) as z:
        for (kind, q), (part, i, h, im), score, r in zip(
            grade.sources(), run.pictures(), ledger, original, strict=True
        ):
            assert q["key"] == h == score["key"] == r["key"] and score["id"] == r["id"] == q["id"] == i
            assert score["group"] == q["group"] and score["kind"] == kind and im.mode == "L"
            truth = [tighten(im, p) for p in q["boxes"]]
            assert truth == [tuple(v) for v in q["ink"]]
            checks["pages"] += 1
            fresh = kind == "fresh"
            pattern = []
            first = []
            for k, (x, y, u, v) in enumerate(truth):
                nearby = any(
                    (abs((y + v) / 2 - (b + d) / 2) < 15 and a <= u + 12 and x <= c + 12)
                    for j, (a, b, c, d) in enumerate(truth)
                    if j != k
                )
                pattern.append(nearby)
                if fresh and nearby:
                    address = q["art"][k]["bitmap"]
                    if address not in known:
                        known.add(address)
                        first.append(k)
            assert pattern == score["close"]
            if fresh:
                per_file[q["group"]][0] += sum(pattern)
            for j, k in enumerate(run.CONDITIONS, 1):
                out = r["arms"][k]
                s = score["arms"][k]
                marks = out["marks"]
                proposals = sorted((tuple(p[:4]), p[-1]) for p in out["proposed"] if p[-1] >= fixed)
                assert proposals == sorted((tuple(m["box"]), m["probability"]) for m in marks)
                assert s["proposed"] == len(marks)
                if marks:
                    cells = run.extract(
                        im, [run.regions.Mark(tuple(m["box"]), m["probability"]) for m in marks]
                    )
                    assert len(cells) == len(marks)
                    # Verify the exact received code by independently encoding the source crops.
                    wire = run.dumps(joint.encode(cells))
                    assert wire == z.read(out["tape"]) and sha256(wire).hexdigest() == out["tape"]
                    for c, g in zip(cells.cells, marks, strict=True):
                        assert (
                            c.rgba == im.crop(g["box"]).convert("RGBA").tobytes()
                            and c.digest == g["rgba"]
                        )
                    checks["streams"] += 1
                checks["marks"] += len(marks)
                target = [m["box"] if part == "english" else tighten(im, m["box"]) for m in marks]
                checks["ambiguous"] += proof(im, truth, target, s, part == "english")
                checks["assignments"] += 2
                close = sum(pattern[u] for u in s["clean"])
                if fresh:
                    per_file[q["group"]][j] += close
                observed[k][kind].update(
                    dict(
                        positive=bool(truth),
                        negative=not truth,
                        target=len(truth),
                        alarm=int(not truth and bool(marks)),
                        proposed=len(marks),
                        hit=len(s["hit"]),
                        clean=len(s["clean"]),
                        close=sum(pattern),
                        apart=len(pattern) - sum(pattern),
                        close_clean=close,
                        apart_clean=len(s["clean"]) - close,
                        exact=int(bool(truth) and s["exact"]),
                        inorder=int(bool(truth) and s["inorder"]),
                    )
                )
                if fresh:
                    observed[k][kind].update(
                        unique=len(first), unique_clean=len(set(s["clean"]) & set(first))
                    )
    assert checks["pages"] == sum(f["counts"].values())
    ci, n = gates(per_file)
    a = result["groups"]["fresh"]
    for k, interval in ci.items():
        assert a["adjacent_minus"][k]["close"]["draws"] == n
        assert np.allclose(a["adjacent_minus"][k]["close"]["bounds"], interval, rtol=0, atol=1.0e-14)
    for k, groups in observed.items():
        for name, c in groups.items():
            report = result["groups"][name]["arms"][k]
            # The scorer allocates distance bins while iterating true sites.
            # Empty pages have no such bins. Only the zero-target group can omit them.
            absent = c.keys() - report["counts"].keys()
            if absent:
                assert name == "ordinary" and c["target"] == report["counts"]["target"] == 0
                assert absent == {"close", "apart", "close_clean", "apart_clean"}
                assert all(c[p] == 0 for p in absent)
            assert all(report["counts"][p] == v for p, v in c.items() if p not in absent)
            if c["target"] + c["proposed"]:
                assert math.isclose(2 * c["hit"] / (c["target"] + c["proposed"]), report["f1"])
    for k, v in per_file.items():
        if v[0]:
            remaining = sum(per_file.values()) - v
            for j, arm in enumerate(run.CONDITIONS, 1):
                assert math.isclose(
                    remaining[j] / remaining[0], a["files_excluded"][arm][k]["close_recall"]
                )
    A, P = observed["adjacent"], observed["parent"]

    def f1(g, mode="hit"):
        return 2 * g[mode] / (g["target"] + g["proposed"])

    x, p = A["fresh"], P["fresh"]
    decision = dict(
        population=read(run.panel.OUT)["qualified"],
        alarms=x["alarm"] * 20 <= x["negative"],
        apart=x["apart_clean"] >= p["apart_clean"] - 0.02 * p["apart"],
        overall=f1(x) >= f1(p) - 0.01,
        clean_overall=f1(x, "clean") >= f1(p, "clean") - 0.01,
        better_than_parent=ci["parent"][0] > 0,
        better_than_spaced=ci["spaced"][0] > 0,
        books=f1(A["serif"]) >= f1(P["serif"]) - 0.02,
    )
    assert decision == result["checks"] and all(decision.values()) == result["release"]
    write(
        OUT,
        dict(
            script=sha(HERE),
            result=pin,
            checked=checks,
            measurements=observed,
            intervals=ci,
            draws=n,
            decision=decision,
            cost=grade.receipt(cg, start),
        ),
    )
    print(sha(OUT), checks, decision, flush=True)


if __name__ == "__main__":
    replay(*sys.argv[1:])
