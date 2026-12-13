"""Independent rectangle search, bitmap scoring and page resampling from the five folds."""

import itertools
import sys
import time
from contextlib import ExitStack
from collections import Counter, defaultdict

import fitz
import numpy as np

from research.stream_entry_inventory import BOOKS, source, original, fingerprint
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from research.audit_stream_extent import best, FINAL, RESULT, RELEASE
from research import emit_stream_extent as emit
from research import train_stream_extent as fit

PUBLIC = fit.OUT / "margins"
SAVED = fit.LOCAL / "margins" / "measurements.json"
REPORT = PUBLIC / "result.json"
CHOICE = PUBLIC / "choice.json"
VERIFY = PUBLIC / "recount.json"
DETECTORS = ("locator", "conditional")
METHODS = ("raw", "padding", "adaptive")
R = (0, 2, 4, 6, 8, 12)
CANDIDATES = tuple(itertools.product(R, R, [0], [0])) + tuple(
    itertools.product(R, R, [8, 16], [1, 4, 16, 64])
)


def solve(dark, box, settings):
    """Compute edge charges from 0, 1 or 2 occupied neighbours as {0,1,3}."""
    h, w = dark.shape

    def px(k):
        return 0 if not k else max(1, int(0.5 + k * h / 1024))

    def side(i):
        scan = dark.T if i % 2 == 0 else dark
        c = (box[i % 2] + box[2 + i % 2]) // 2
        m = 1 - i % 2
        ink = scan[:, box[m] : box[m + 2]]
        limit = px(12) + px(16) + 1
        lo = max(0 if i < 2 else c + 1, box[i] - limit)
        hi = min(len(ink) if i >= 2 else c, box[i] + limit)
        # Evaluate the entire candidate neighborhood in a single pass.
        window = np.zeros((hi - lo + 2, ink.shape[1]), np.uint8)
        a, b = max(0, lo - 1), min(len(ink), hi + 1)
        window[a + 1 - lo : b + 1 - lo] = ink[a:b]
        v = window[:-1] + window[1:]
        charge = v.sum(axis=1, dtype=np.int64) + (v == 2).sum(axis=1)
        k = np.arange(lo, hi + 1)
        table = {}
        for key in {(r[i % 2], r[2], r[3]) for r in settings}:
            gap, s, t = key
            target = max(lo, min(hi, box[i] + px(gap) * (-1 if i < 2 else 1)))
            rad = px(s)
            dist = abs(k - target)
            # Encode (loss, displacement, coordinate) with a strict radix.
            score = (dist**2 * ink.shape[1] + t * rad * rad * charge) * (rad + 1) + dist
            score[dist > rad] = np.iinfo(np.int64).max
            table[key] = int(k[score.argmin()])
        return [table[r[i % 2], r[2], r[3]] for r in settings]

    return list(zip(*map(side, range(4)), strict=True))


def inspect(ink, listed, j, proposal, box):
    x, y, r, b = box
    h, w = ink.shape
    k = np.array([p["right"] for p in listed])
    a1, b1, a2, b2 = (k * [w, h, w, h]).astype(np.int64).T
    left, top = np.maximum(a1, x), np.maximum(b1, y)
    right, bottom = np.minimum(a2, r), np.minimum(b2, b)
    size = (r - x) * (b - y)
    common = np.maximum(right - left, 0) * np.maximum(bottom - top, 0)
    ratio = common / (size + (a2 - a1) * (b2 - b1) - common)
    u, v = np.array(proposal["word"]).reshape(2, 2).mean(0)
    xl, yt, xr, yb = listed[j]["left"]
    hit = xl - 0.03 <= u <= xr + 0.03 and yt - 0.005 <= v <= yb + 0.005
    strict = bool(hit and ratio[j] >= 0.50 and ratio.max() == ratio[j])
    printed = np.count_nonzero(ink[y:b, x:r])
    src = np.count_nonzero(ink[b1[j] : b2[j], a1[j] : a2[j]])
    present = np.count_nonzero(ink[top[j] : bottom[j], left[j] : right[j]])
    recall = present / max(1, src)
    precision = present / max(1, printed)
    broken = 0
    for dim, lo, hi, start, end in [(ink, x, r, y, b), (ink.T, y, b, x, r)]:
        for col in (lo, hi):
            if 0 < col < dim.shape[1]:
                broken += np.count_nonzero(dim[start:end, col - 1 : col + 1].all(axis=1))
    return dict(
        strict=int(strict),
        intact=int(strict and recall >= 0.98 and precision >= 0.9),
        cuts=broken,
        area=size,
        precision=precision,
        recall=recall,
        box=list(box),
    )


def blank():
    return dict(strict=0, intact=0, cuts=0, area=0, precision=0.0, recall=0.0, box=None)


def recover(part, calibration, assessment, reg, cases, books):
    fold_reports = calibration["calibrated"]
    freeze = read(emit.frozen(part))
    folder = emit.outputs(part)
    assert freeze["registration"] == sha(fit.REG)
    assert all(sha(folder / p) == s for p, s in freeze["files"].items())
    if part == "test":
        assert freeze["calibration"] == sha(emit.CAL) and sha(emit.frozen(part)) == assessment["test"]
    else:
        assert sha(emit.frozen(part)) == calibration["dev"]
    summary = Counter()
    for fold in fit.SPLITS:
        w = fit.path(fold)
        data = reg["each"][fold]["parts"][part]
        assert sha(w / part / "key.json") == data["files"]["key.json"]
        assert sha(w / (part + ".json")) == data["records"]
        key = read(w / part / "key.json")
        pages = read(w / (part + ".json"))
        proposals = read(folder / f"{fold}.json")
        accum = {n: np.zeros((324, 3), np.int64) for n in DETECTORS}
        settings = fold_reports[fold]
        thresholds = read(emit.CAL)["cutoffs"][fold]
        for pg, (raw, result) in enumerate(zip(pages, proposals, strict=True)):
            im = original(books[raw["book"]][raw["page"] - 1])
            assert raw["pixels"] == result["pixels"] == fingerprint(im)
            ink = np.asarray(im) < 160
            hits = 0
            for ix, gid in enumerate(result["ids"]):
                req = key.pop(gid)
                assert req["page"] == pg
                if not (req["method"] == "type" and req["case"] == "present"):
                    continue
                idx = req["row"]
                hits += 1
                for name in DETECTORS:
                    models = result["arms"]
                    val, rank = best(models, result["regions"], name, ix)
                    keep = rank if val >= thresholds[name] else None
                    summary["questions"] += 1
                    grid = CANDIDATES if part == "dev" else settings[name]["rules"]
                    if keep is None:
                        scores = [blank()] * len(grid)
                    else:
                        summary["accepted"] += 1
                        opt = result["regions"][models[name]["options"][keep]]
                        rects = solve(ink, opt["box"], grid)
                        exact = {
                            r: inspect(ink, raw["rows"], idx, opt["proposal"], r) for r in set(rects)
                        }
                        summary["distinct"] += len(exact)
                        scores = [exact[r] for r in rects]
                    if part == "dev":
                        accum[name] += np.array([(r["intact"], r["strict"], r["cuts"]) for r in scores])
                    else:
                        assert keep == models[name]["choices"][ix]
                        expect = dict(
                            id=gid,
                            page=pg,
                            row=idx,
                            fold=fold,
                            detector=name,
                            choice=keep,
                            book=raw["book"],
                            pixels=result["pixels"],
                            arms=dict(zip(METHODS, scores, strict=True)),
                        )
                        assert cases.pop((name, gid)) == expect
            assert hits == len(raw["rows"])
        assert not key
        if part == "dev":
            for name, scores in accum.items():
                assert scores.tolist() == settings[name]["totals"]
                order = sorted(
                    range(len(scores)),
                    key=lambda j: (-scores[j, 0], -scores[j, 1], scores[j, 2], CANDIDATES[j]),
                )
                selection = [0, next(i for i in order if i < 36), next(i for i in order if i >= 36)]
                assert selection == settings[name]["selected"]
                assert [list(CANDIDATES[i]) for i in selection] == settings[name]["rules"]
        print(part, fold, summary["questions"], flush=True)
    return dict(summary)


def verify_scores(rows, results):
    for name in DETECTORS:
        rng = np.random.default_rng(952012)
        values = results[name]
        passed = {}
        whole = np.zeros((10001, 7), np.int64)
        for book in (*BOOKS, "both"):
            data = [r for r in rows if r["detector"] == name and (book == "both" or r["book"] == book)]
            summary = values["summary"][book]
            for method in METHODS:
                a = [r["arms"][method] for r in data if r["arms"][method]["box"] is not None]
                stats = {k: sum(r[k] for r in a) for k in ("strict", "intact", "cuts", "area")}
                stats["crossed"] = sum(1 for r in a if r["cuts"] != 0)
                for k in ("recall", "precision", "area"):
                    stats["mean_" + k] = sum(r[k] for r in a) / len(a) if a else None
                assert dict(**stats, accepted=len(a), n=len(data)) == summary[method]
            if book == "both":
                boot = whole
            else:
                boot = np.zeros_like(whole)
                for k in fit.SPLITS:
                    events = defaultdict(lambda: np.zeros(7, np.int64))
                    for r in data:
                        if r["fold"] == k:
                            events[r["page"]] += np.array(
                                [1]
                                + [
                                    r["arms"][mode][metric]
                                    for metric in ("intact", "strict")
                                    for mode in METHODS
                                ]
                            )
                    n = len(events)
                    indices = rng.integers(0, n, 10000 * n)
                    occurrences = np.bincount(
                        indices + n * np.repeat(np.arange(10000), n), minlength=10000 * n
                    )
                    transfer = np.vstack([np.ones(n, np.int64), occurrences.reshape(10000, n)])
                    boot += transfer @ np.array([events[a] for a in sorted(events)])
                whole += boot
            assert boot[0, 0] == len(data)
            for col, key in [(3, "intact"), (6, "strict")]:
                for i, ref in enumerate(METHODS[:2]):
                    gain = boot[:, col] - boot[:, col - 2 + i]
                    rates = gain / boot[:, 0]
                    interval = np.quantile(rates[1:], [0.025, 0.975])
                    claim = values["differences"][book][key + "_vs_" + ref]
                    assert claim == dict(net=gain[0], gain=rates[0], limits=interval.tolist())
                    if book == "both" and col == 3:
                        passed[ref] = bool(interval[0] > 0)
                    if book != "both" and col == 6 and i == 0:
                        passed[book] = bool(interval[0] > -0.01)
        overview = values["summary"]["both"]
        passed["cuts"] = overview["adaptive"]["cuts"] < overview["raw"]["cuts"]
        passed["budget"] = overview["adaptive"]["area"] <= 1.25 * overview["raw"]["area"]
        assert passed == values["checks"] and all(passed.values()) == values["eligible"]


def run(pin, control):
    start = time.perf_counter()
    cg = cpu()
    assert __debug__ and sha(REPORT) == pin and not VERIFY.exists()
    assert sha(RELEASE) == control
    assert read(RELEASE)["result"] == sha(RESULT) and read(RELEASE)["recount"] == sha(FINAL)
    assessment = read(REPORT)
    calibration = read(CHOICE)
    assert assessment["settings"] == sha(CHOICE)
    assert assessment["binding"] == calibration["binding"] and all(
        sha(PUBLIC / "protocol.md" if k == "protocol" else k) == v
        for k, v in assessment["binding"].items()
    )
    assert assessment["original"] == calibration["original"] == sha(emit.CAL)
    assert assessment["registration"] == calibration["registration"] == sha(fit.REG)
    assert assessment["outputs"] == sha(SAVED)
    rows = read(SAVED)
    assert len(rows) == 3780
    cases = {(r["detector"], r["id"]): r for r in rows}
    assert len(cases) == len(rows)
    stats = {}
    with ExitStack() as stack:
        books = {b: stack.enter_context(fitz.open(source(b))) for b in BOOKS}
        for split in ("dev", "test"):
            stats[split] = recover(split, calibration, assessment, read(fit.REG), cases, books)
    assert not cases
    verify_scores(rows, assessment["detectors"])
    write(
        VERIFY,
        dict(
            result=pin,
            previous=control,
            code=sha(__file__),
            stats=stats,
            contrasts=24,
            cost=receipt(cg, start),
        ),
    )
    print(sha(VERIFY), stats)


if __name__ == "__main__":
    run(*sys.argv[1:])
