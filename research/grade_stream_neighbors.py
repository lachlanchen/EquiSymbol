"""Score the fixed cutoff and diagnose loss of a close picture before and after pooling."""

from collections import Counter, defaultdict
from hashlib import sha256
from time import perf_counter
import sys
from zipfile import ZipFile

import numpy as np
from radial.stream_exchange import loads
from radial.stream_inline import in_order, Mark
from research import emit_stream_neighbors as run
from research.emit_stream_inline import cpu, receipt
from research.grade_stream_inline import matches, clean_ink
from research.grade_stream_open_print import membership
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write, read
from research.check_stream_open_neighbors import adjacent
from research.stream_inline_material import tight

HERE = "research/grade_stream_neighbors.py"
OUT = run.fit.PUBLIC / "result.json"
LEDGER = run.fit.HERE / "scores.jsonl.gz"
SEED = 20261221
DRAWS = 10000


def sources():
    for k, i in enumerate(load_rows(run.panel.REF, read(run.panel.OUT)["reference"])):
        assert i["id"] == k and i["close"] == [adjacent(i["ink"], j) for j in range(len(i["ink"]))]
        yield "fresh", i
    for r in load_rows(run.previous.REFERENCE, read(run.previous.ROSTER)["reference"]):
        if "art" not in r:
            yield "ordinary", dict(key=r["key"], id=r["id"], group=r["group"], ink=[], boxes=[], art=[])
        else:
            yield "previous", r
    for r in read(run.english.TARGET):
        yield (
            r["view"],
            dict(
                key=r["source"],
                id=r["id"],
                group=r["group"],
                ink=r["gold"],
                boxes=r["rects"],
                art=[{"bitmap": k["raster"]} for k in r["drawings"] if k["included"]][: len(r["gold"])],
            ),
        )


def verify_crops(joint, payloads, im, emitted, cut):
    candidates = [Mark(tuple(m[:4]), m[4]) for m in emitted["proposed"] if m[4] >= cut]
    marks = [m for v in in_order(candidates) for m in v]
    assert len(marks) == emitted["mark_count"] == len(emitted["marks"])
    if not marks:
        assert not emitted["images"] and emitted["tape"] is None
        return []
    h = emitted["tape"]
    blob = payloads.read(h)
    assert sha256(blob).hexdigest() == h
    recovered = joint.read(loads(blob, joint))
    assert not any(a or b for a, b in recovered.errors) and emitted["images"] == len(recovered.objects)
    for m, item, art in zip(marks, emitted["marks"], recovered.cells.cells, strict=True):
        assert list(m.box) == item["box"] and m.probability == item["probability"]
        assert art.digest == item["rgba"] and im.crop(m.box).convert("RGBA").tobytes() == art.rgba
    return [it["box"] for it in emitted["marks"]]


def classify(truth, detected, raw, pool, candidates, confidence, cut, c):
    """Diagnostic hit at any site, before one-to-one assignment. Multiple seam votes allowed."""
    inside = (
        (raw[:, 0] >= truth[0])
        & (raw[:, 0] < truth[2])
        & (raw[:, 1] >= truth[1])
        & (raw[:, 1] < truth[3])
    )
    strongest = float(raw[inside, 6].max(initial=0))

    def overlaps(groups):
        boxes = np.asarray(groups, dtype=np.float64).reshape(-1, 4)
        side = np.minimum(boxes[:, 2:], truth[2:]) - np.maximum(boxes[:, :2], truth[:2])
        inter = side.clip(min=0).prod(1)
        union = (
            (boxes[:, 2:] - boxes[:, :2]).prod(1) + (truth[2] - truth[0]) * (truth[3] - truth[1]) - inter
        )
        return np.any(2 * inter >= union)

    if detected:
        stage = "returned"
    elif c:
        stage = "impure_or_incomplete"
    elif overlaps(candidates[confidence >= cut]):
        stage = "raw_overlap_only"
    elif overlaps(candidates):
        stage = "below_cut"
    elif overlaps(pool):
        stage = "removed"
    elif overlaps(raw[:, 2:6]):
        stage = "unpooled"
    elif inside.any():
        stage = "nonlocalizing"
    else:
        stage = "no_site"
    return dict(stage=stage, peak=strongest, sites=int(inside.sum()))


def grade(im, gt, emission, boxes, raw, cut, legacy=False):
    targets = gt["ink"]
    a = np.array(im.convert("L"))
    # Keep the earlier English convention (returned coordinates) for its original F1.
    rects = boxes if legacy else [tight(a, item) or [0] * 4 for item in boxes]
    assert targets == [tight(a, b) for b in gt["boxes"]]
    integral = np.pad((a < 180).astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    matrix = matches(targets, rects)
    clean = clean_ink(integral, targets, rects)
    if not legacy:
        clean &= matrix
    assigned = membership(matrix)
    pure = membership(clean)
    assert len(assigned) <= len(boxes) and len(pure) <= len(boxes)
    pool = np.array(emission["pooled"]).reshape(-1, 5)
    proposals = np.array(emission["proposed"]).reshape(-1, 5)
    causes = [
        classify(g, j in pure, raw, pool[:, :4], proposals[:, :4], proposals[:, 4], cut, j in assigned)
        for j, g in enumerate(targets)
    ]
    exact = bool(len(boxes) == len(targets) and matrix.diagonal().all())
    inorder = bool(len(boxes) == len(targets) and clean.diagonal().all())
    return dict(
        proposed=len(boxes),
        hit=sorted(assigned),
        clean=sorted(pure),
        exact=exact,
        inorder=inorder,
        where=causes,
        dynamic=emission["images"],
        elapsed=emission["elapsed"],
    )


def grade_all(freeze):
    _, joint = run.language()
    responses = load_rows(run.FOLDER / run.RECORDS, freeze["files"][run.RECORDS])
    sites = np.memmap(run.FOLDER / run.SITES, "<f4", "r").reshape(-1, 7)
    cut = freeze["bindings"]["threshold"]
    seen = set()
    past = 0
    with ZipFile(run.FOLDER / run.BLOBS) as z:
        for (name, g), (key, i, k, im), r in zip(sources(), run.pictures(), responses, strict=True):
            assert (
                g["key"] == k == r["key"]
                and g["id"] == i == r["id"]
                and r["collection"] == key
                and list(im.size) == r["size"]
            )
            assert (
                name == key
                or (name == "ordinary" and key == "previous")
                or (key == "english" and name in run.english.VIEWS)
            )
            assert set(r["arms"]) == set(run.CONDITIONS)
            scores = {}
            for arm, out in r["arms"].items():
                offset, n = out["votes"]
                assert past * 28 == offset and past + n <= len(sites)
                marks = verify_crops(joint, z, im, out, cut)
                if marks:
                    seen.add(out["tape"])
                scores[arm] = grade(im, g, out, marks, sites[past : past + n], cut, key == "english")
                past += n
            yield dict(
                kind=name,
                id=i,
                group=g["group"],
                key=k,
                arms=scores,
                close=[adjacent(g["ink"], j) for j in range(len(g["ink"]))],
                bitmap=[item["bitmap"] for item in g["art"]],
            )
        assert past == len(sites) and seen == set(z.namelist())


def collect(rows):
    counts = {arm: defaultdict(Counter) for arm in run.CONDITIONS}
    diagnoses = {arm: defaultdict(Counter) for arm in run.CONDITIONS}
    distinct = set()
    changes = defaultdict(Counter)
    for r in rows:
        unit = r["group"]
        reference = r["close"]
        target = len(reference)
        first = []
        for i, c in enumerate(reference):
            # Main close sensitivity is global first encounter in the fresh files.
            if c and r["bitmap"][i] not in distinct:
                distinct.add(r["bitmap"][i])
                first.append(i)
        for k, arm in r["arms"].items():
            d = counts[k][unit]
            d.update(
                dict(
                    pages=1,
                    positive=int(target > 0),
                    negative=int(target == 0),
                    alarm=int(not target and arm["proposed"] > 0),
                    proposed=arm["proposed"],
                    dynamic=arm["dynamic"],
                    target=target,
                    hit=len(arm["hit"]),
                    clean=len(arm["clean"]),
                    exact=int(target > 0 and arm["exact"]),
                    inorder=int(target > 0 and arm["inorder"]),
                    unique=len(first),
                    unique_clean=len(set(first).intersection(arm["clean"])),
                )
            )
            for i, c in enumerate(reference):
                group = "close" if c else "apart"
                d[group] += 1
                ok = i in arm["clean"]
                d[group + "_hit"] += int(i in arm["hit"])
                d[group + "_clean"] += int(ok)
                diagnoses[k][group][arm["where"][i]["stage"]] += 1
                if k != "adjacent":
                    other = i in r["arms"]["adjacent"]["clean"]
                    outcome = (
                        "both"
                        if ok and other
                        else "neither"
                        if not (ok or other)
                        else "gain"
                        if other
                        else "loss"
                    )
                    changes[k + "_" + group][outcome] += 1
    return counts, diagnoses, changes


def divide(a, b):
    return None if not b else a / b


def ratios(v):
    return dict(
        f1=divide(2 * v["hit"], v["target"] + v["proposed"]),
        clean_f1=divide(2 * v["clean"], v["target"] + v["proposed"]),
        recall=divide(v["clean"], v["target"]),
        alarm_rate=divide(v["alarm"], v["negative"]),
        close_recall=divide(v["close_clean"], v["close"]),
        apart_recall=divide(v["apart_clean"], v["apart"]),
        unique_recall=divide(v["unique_clean"], v["unique"]),
    )


def interval(matrix):
    x = matrix[np.isfinite(matrix)]
    if len(x) == 0:
        return None
    return dict(bounds=np.quantile(x, [0.025, 0.975]).tolist(), draws=len(x))


def bootstrap(counts):
    units = sorted(counts["parent"])
    rng = np.random.Generator(np.random.PCG64(SEED))
    draw = rng.integers(len(units), size=(DRAWS, len(units)), dtype=np.int64)
    values = {}
    paired = {}
    metrics = {
        "close": ("close_clean", "close"),
        "apart": ("apart_clean", "apart"),
        "unique": ("unique_clean", "unique"),
        "f1": ("hit", "total"),
        "clean_f1": ("clean", "total"),
    }
    for arm, book in counts.items():
        assert set(book) == set(units)
        values[arm] = {}
        for key, (top, bottom) in metrics.items():
            X = np.asarray(
                [
                    [
                        book[u][top],
                        book[u]["target"] + book[u]["proposed"]
                        if bottom == "total"
                        else book[u][bottom],
                    ]
                    for u in units
                ],
                np.int64,
            )
            a, b = X[draw].sum(1).T
            values[arm][key] = np.divide(
                (2 if bottom == "total" else 1) * a, b, out=np.full(len(b), np.nan), where=b > 0
            )
    for name in ("parent", "spaced"):
        out = paired[name] = {}
        for key in metrics:
            out[key] = interval(values["adjacent"][key] - values[name][key])
    summaries = {name: {k: interval(x) for k, x in d.items()} for name, d in values.items()}
    return summaries, paired


def summarize(records, primary=False):
    counts, causes, changed = collect(records)
    arms = {}
    dropped = {}
    for k in run.CONDITIONS:
        c = Counter()
        for b in counts[k].values():
            c.update(b)
        elapsed = [r["arms"][k]["elapsed"] for r in records]
        arms[k] = dict(
            counts=c,
            **ratios(c),
            instrumented_ms=np.quantile(np.multiply(1000.0, elapsed), [0.5, 0.95]).tolist(),
        )
        if primary:
            dropped[k] = {
                group: ratios(Counter({a: c[a] - v[a] for a in c})) for group, v in counts[k].items()
            }
    out = dict(
        arms=arms, pages=len(records), files=len(counts["parent"]), causes=causes, changes=changed
    )
    if primary:
        ci, paired = bootstrap(counts)
        out.update(interval=ci, adjacent_minus=paired, files_excluded=dropped, per_file=counts)
    return out


def decide(groups):
    summary = groups["fresh"]
    model = summary["arms"]["adjacent"]
    original = summary["arms"]["parent"]
    english = groups["serif"]["arms"]
    return dict(
        population=bool(read(run.panel.OUT)["qualified"]),
        better_than_parent=summary["adjacent_minus"]["parent"]["close"]["bounds"][0] > 0,
        better_than_spaced=summary["adjacent_minus"]["spaced"]["close"]["bounds"][0] > 0,
        overall=model["f1"] >= original["f1"] - 0.01,
        clean_overall=model["clean_f1"] >= original["clean_f1"] - 0.01,
        apart=model["apart_recall"] >= original["apart_recall"] - 0.02,
        alarms=model["alarm_rate"] <= 0.05,
        books=english["adjacent"]["f1"] >= english["parent"]["f1"] - 0.02,
    )


def main(pin):
    cg = cpu()
    start = perf_counter()
    assert __debug__ and not OUT.exists() and not LEDGER.exists()
    f = run.validate(pin)
    groups = defaultdict(list)
    ordered = list(grade_all(f))
    assert sum(f["counts"].values()) == len(ordered)
    for row in ordered:
        groups[row["kind"]].append(row)
    reports = {name: summarize(rows, name == "fresh") for name, rows in groups.items()}
    gates = decide(reports)
    payload = save_rows(LEDGER, ordered)
    write(
        OUT,
        dict(
            freeze=pin,
            rows=payload,
            code={
                p: sha(p)
                for p in [HERE, "research/grade_stream_inline.py", "research/grade_stream_open_print.py"]
            },
            seed=SEED,
            draws=DRAWS,
            groups=reports,
            checks=gates,
            release=all(gates.values()),
            cost=receipt(cg, start),
        ),
    )
    print(sha(OUT), gates, reports["fresh"]["adjacent_minus"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
