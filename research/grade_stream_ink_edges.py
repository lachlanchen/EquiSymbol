"""Fit scan-sensitive cropping on cross-validation calibration pages. No change of word."""

import sys
import time
from contextlib import ExitStack

import fitz
import numpy as np

from radial.stream_ink_edges import RULES, PADS, sweep
from research.stream_entry_inventory import BOOKS, source, original, fingerprint
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt
from research import train_stream_extent as fit
from research import emit_stream_extent as emit
from research import grade_stream_extent as measure
from research import grade_stream_entries as old

OUT = fit.OUT / "margins"
PRIVATE = fit.LOCAL / "margins"
CAL = OUT / "choice.json"
RESULT = OUT / "result.json"
DETECTORS = ("locator", "conditional")
NAMES = ("raw", "padding", "adaptive")
SOURCE = ("radial/stream_ink_edges.py", "research/grade_stream_ink_edges.py")
SEED = 952012
GRID = PADS + RULES


def bind():
    return {f: sha(f) for f in SOURCE} | {"protocol": sha(OUT / "protocol.md")}


def cuts(dark, box):
    x, y, u, v = box
    h, w = dark.shape
    return int(
        (x > 0 and np.sum(dark[y:v, x - 1] & dark[y:v, x]))
        + (y > 0 and np.sum(dark[y - 1, x:u] & dark[y, x:u]))
        + (u < w and np.sum(dark[y:v, u - 1] & dark[y:v, u]))
        + (v < h and np.sum(dark[v - 1, x:u] & dark[v, x:u]))
    )


def empty():
    return dict(strict=0, intact=0, cuts=0, area=0, recall=0.0, precision=0.0, box=None)


def quality(box, possible, answers, row, dark, counts):
    target = answers[row]
    overlap = old.iou(box, target)
    strict = possible and overlap >= 0.50 and all(old.iou(box, r) <= overlap for r in answers)
    both = old.amount(counts, old.intersect(box, target))
    seen = old.amount(counts, box)
    required = old.amount(counts, target)
    intact = strict and seen * required > 0 and both * 100 >= required * 98 and both * 10 >= seen * 9
    return dict(
        strict=int(strict),
        intact=int(intact),
        cuts=cuts(dark, box),
        area=old.area(box),
        recall=both / max(1, required),
        precision=both / max(1, seen),
        box=list(box),
    )


def queries(k, part, reg, cutoffs):
    path = fit.path(k)
    record = reg["each"][k]["parts"][part]
    assert sha(path / part / "key.json") == record["files"]["key.json"]
    assert sha(path / (part + ".json")) == record["records"]
    keys = read(path / part / "key.json")
    headers, _ = emit.inputs(part, k, reg)
    preds = read(emit.outputs(part) / f"{k}.json")
    truth = read(path / (part + ".json"))
    with ExitStack() as pool:
        docs = {b: pool.enter_context(fitz.open(source(b))) for b in BOOKS}
        for pn, (g, p, out) in enumerate(zip(truth, headers, preds, strict=True)):
            assert g["pixels"] == p["pixels"] == out["pixels"] and p["ids"] == out["ids"]
            im = original(docs[g["book"]][g["page"] - 1])
            assert fingerprint(im) == out["pixels"] and list(im.size) == out["size"]
            dark = np.asarray(im) < 160
            counts = old.integral(dark)
            refs = [
                tuple(int(v * s) for v, s in zip(row["right"], im.size * 2, strict=True))
                for row in g["rows"]
            ]
            covered = set()
            for index, uid in enumerate(out["ids"]):
                key = keys.pop(uid)
                assert key["page"] == pn
                if key["method"] != "type" or key["case"] != "present":
                    continue
                j = key["row"]
                assert j not in covered
                covered.add(j)
                for name in DETECTORS:
                    arm = out["arms"][name]
                    winner = arm["best"][index]
                    scores = arm["scores"][index]
                    if winner is None:
                        assert not scores
                        chosen = None
                    else:
                        assert max(scores) == scores[winner]
                        chosen = winner if scores[winner] >= cutoffs[k][name] else None
                    if part == "test":
                        assert arm["choices"][index] == chosen
                    region = out["regions"][arm["options"][chosen]] if chosen is not None else None
                    origin = dict(
                        id=uid,
                        fold=k,
                        page=pn,
                        book=p["book"],
                        row=j,
                        pixels=p["pixels"],
                        detector=name,
                        choice=chosen,
                    )
                    yield origin, region, g["rows"][j]["left"], refs, dark, counts
            assert covered == set(range(len(refs)))
    assert not keys


def observe(item, grid):
    origin, region, left, refs, dark, counts = item
    if region is None:
        return [empty() for _ in grid]
    possible = old.aligned(region["proposal"], left)
    measurements = {}
    reply = []
    for box in sweep(dark, region["box"], grid):
        if box not in measurements:
            measurements[box] = quality(box, possible, refs, origin["row"], dark, counts)
        reply.append(measurements[box])
    assert reply[0]["box"] == region["box"]
    return reply


def choose(scores):
    """Indices are in lexicographic order. First on complete equality."""

    def best(ids):
        return max(ids, key=lambda j: (scores[j, 0], scores[j, 1], -scores[j, 2]))

    mask = [0, best(range(len(PADS))), best(range(len(PADS), len(GRID)))]
    return dict(rules=[GRID[i] for i in mask], selected=mask, totals=scores.tolist())


def calibrate(k, reg, cutoffs):
    acc = {n: np.zeros((len(GRID), 3), dtype=np.int64) for n in DETECTORS}
    tally = 0
    for item in queries(k, "dev", reg, cutoffs):
        tally += 1
        if item[1] is not None:
            vals = observe(item, GRID)
            acc[item[0]["detector"]] += np.array([[r["intact"], r["strict"], r["cuts"]] for r in vals])
    assert tally > 0 and tally % 2 == 0
    print(k, "calibration", tally // 2, flush=True)
    return {n: choose(a) for n, a in acc.items()}


def collect(k, reg, cutoffs, rules):
    rows = []
    for item in queries(k, "test", reg, cutoffs):
        origin = item[0]
        grid = rules[k][origin["detector"]]["rules"]
        rows.append(dict(**origin, arms=dict(zip(NAMES, observe(item, grid), strict=True))))
    print(k, "assessment", len(rows) // 2, flush=True)
    return rows


def summarize(rows):
    summary = {}
    for name in NAMES:
        data = [r["arms"][name] for r in rows]
        answers = [v for v in data if v["box"] is not None]
        values = {k: sum(r[k] for r in data) for k in ("area", "intact", "strict", "cuts")}
        values["crossed"] = sum(v["cuts"] > 0 for v in answers)
        for k in ("recall", "precision", "area"):
            values["mean_" + k] = sum(r[k] for r in answers) / len(answers) if answers else None
        summary[name] = dict(n=len(rows), accepted=len(answers), **values)
    assert len(set(v["accepted"] for v in summary.values())) == 1
    return summary


def intervals(rows):
    stats = {}
    for r in rows:
        slot = (r["book"], r["fold"])
        addr = r["page"]
        m = r["arms"]
        v = stats.setdefault(slot, {}).setdefault(addr, np.zeros(5, np.int64))
        v += np.array(
            [1] + [m["adaptive"][k] - m[n][k] for k in ("intact", "strict") for n in NAMES[:2]]
        )
    draws = {}
    points = {}
    rng = np.random.Generator(np.random.PCG64(SEED))
    for b in BOOKS:
        draws[b] = np.zeros((10000, 5), np.int64)
        points[b] = np.zeros(5, np.int64)
        for fold in fit.SPLITS:
            pages = stats[b, fold]
            scores = np.array([pages[i] for i in sorted(pages)])
            n = len(pages)
            draws[b] += scores[rng.integers(n, size=(10000, n))].sum(axis=1)
            points[b] += scores.sum(axis=0)
    points["both"] = sum(points.values())
    draws["both"] = sum(draws.values())
    result = {}
    for b, x in draws.items():
        detail = {}
        ref = points[b]
        for j, (endpoint, control) in enumerate(
            [(k, n) for k in ("intact", "strict") for n in NAMES[:2]], start=1
        ):
            limits = np.percentile(x[:, j] / x[:, 0], [2.5, 97.5])
            detail[endpoint + "_vs_" + control] = dict(
                net=int(ref[j]), gain=float(ref[j] / ref[0]), limits=limits.tolist()
            )
        result[b] = detail
    return result


def verdict(summary, differences):
    overall = summary["both"]
    original = overall["raw"]
    model = overall["adaptive"]
    return {
        **{n: differences["both"]["intact_vs_" + n]["limits"][0] > 0 for n in NAMES[:2]},
        **{b: differences[b]["strict_vs_raw"]["limits"][0] > -0.01 for b in BOOKS},
        "cuts": model["cuts"] < original["cuts"],
        "budget": model["area"] * 4 <= original["area"] * 5,
    }


def examine(rows):
    valid = {}
    for d in DETECTORS:
        part = [r for r in rows if r["detector"] == d]
        ids = {r["id"] for r in part}
        assert len(ids) == len(part)
        assert len(part) == 1890 and len({r["pixels"] for r in part}) == 379
        report = {b: summarize([r for r in part if r["book"] == b]) for b in BOOKS}
        report["both"] = summarize(part)
        dist = intervals(part)
        checks = verdict(report, dist)
        valid[d] = dict(summary=report, differences=dist, checks=checks, eligible=all(checks.values()))
    return valid


def grade(part, original_calibration, pin):
    start = time.perf_counter()
    cg = cpu()
    if not __debug__ or part not in ("dev", "test"):
        raise ValueError("A calibration or assessment split is required")
    target = CAL if part == "dev" else RESULT
    if target.exists():
        raise FileExistsError(target)
    _, _, cutoffs = emit.load_calibration(original_calibration)
    info = dict(
        binding=bind(),
        original=original_calibration,
        registration=sha(fit.REG),
        folds=len(fit.SPLITS),
        phase=part,
    )
    if part == "dev":
        assert sha(OUT / "protocol.md") == pin
        dev = read(emit.CAL)["dev"]
        _, reg, _ = measure.authenticate(part, dev)
        rules = [calibrate(k, reg, cutoffs) for k in fit.SPLITS]
        info.update(calibrated=rules, dev=dev)
    else:
        assert sha(CAL) == pin
        calibrated = read(CAL)
        assert calibrated["binding"] == bind() and calibrated["original"] == original_calibration
        assert calibrated["dev"] == sha(emit.frozen("dev"))
        test = sha(emit.frozen("test"))
        _, reg, selected = measure.authenticate(part, test)
        assert selected == cutoffs
        path = PRIVATE / "measurements.json"
        if path.exists():
            raise FileExistsError(path)
        rows = []
        for k in fit.SPLITS:
            rows.extend(collect(k, reg, cutoffs, calibrated["calibrated"]))
        report = examine(rows)
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path, rows)
        info.update(test=test, settings=pin, detectors=report, outputs=sha(path), seed=SEED)
        for d in report:
            print(d, report[d]["checks"], flush=True)
    info["cost"] = receipt(cg, start)
    write(target, info)
    print(sha(target), info["cost"], flush=True)


if __name__ == "__main__":
    grade(*sys.argv[1:])
