"""Physical replay and family comparisons. Source text and mark IDs stay local."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median
from time import perf_counter
from zipfile import ZipFile
import sys
from radial import stream_mark_pitch as pitch
from radial.stream_one_sign import original
from research import (
    reserve_stream_pitch as src,
    emit_stream_pitch as emit,
    grade_stream_axis as previous,
)
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write, read
from research.emit_stream_inline import cpu, receipt

RESULT = src.PUBLIC / "result.json"
DATA = src.PRIVATE / "grade.jsonl.gz"
CODE = ("research/grade_stream_pitch.py", "tests/test_grade_stream_pitch.py", *previous.CODE)
prior = previous.first
SETS = src.SETS


def flags(item):
    a = item["checks"]
    assert set(a) == set(pitch.METHODS) and not (item["whole"] and any(a.values()))
    assert item["proposal"] == len(item["levels"])
    assert not a["checked"] or a["resolution"]
    assert not a["margin"] or a["pitch"]
    if not item["matched"]:
        assert a["margin"] == a["pitch"] and a["checked"] == a["resolution"]
    return a


def controls(release):
    meta = src.old.restore(src.prev.old.SOURCES)
    frozen = load_rows(src.old.DATA / "controls.jsonl.gz", meta["files"]["controls.jsonl.gz"])
    current = load_rows(emit.DIR / "stability.jsonl.gz", release["files"]["stability.jsonl.gz"])
    groups = defaultdict(Counter)
    for r, a in zip(frozen, current, strict=True):
        assert all(a[k] == v for k, v in r.items()) and not a["whole"]
        groups[a["origin"]].update(flags(a))
        groups[a["origin"]].update(n=1)
    assert {k: g["n"] for k, g in groups.items()} == dict(book=956, page=312, paragraph=490)
    return dict(groups)


def gold(tag, pin):
    if tag == "repeat":
        d, m = src.old.DATA, src.old.restore(src.prev.old.SOURCES)
    elif tag == "additional":
        d, m = src.prev.DATA, src.prev.verify(src.BASE)
    elif tag == "unassigned":
        d, m = src.DATA, src.verify(pin)
    else:
        raise ValueError(tag)
    return load_rows(d / "bounds.jsonl.gz", m["files"]["bounds.jsonl.gz"])


def evaluate(tag, release, z, used):
    pin = release["bindings"]["inputs"]
    threshold = release["bindings"]["fit"]["calibrated"]
    file = tag + ".jsonl.gz"
    output = load_rows(emit.DIR / file, release["files"][file])
    for j, ((row, data), q, o) in enumerate(
        zip(src.inputs(tag, pin), gold(tag, pin), output, strict=True)
    ):
        assert j == q["id"] == row["id"] == o["id"] and o["source"] == row["source"]
        image = original(data)
        choices = flags(o)
        assert list(image.size) == row["size"]
        assert any(choices.values()) == (o["run"] is not None)
        for r in (o["old"], o["principal"], o["run"]):
            if r is not None:
                emit.common.verify_frames(r, z, image)
                used.update(r["frames"])
        if o["run"]:
            run = o["run"]
            w, h = image.size
            axis, boxes = run["axis"], run["boxes"]
            longitudinal, across = (h, w) if axis else (w, h)
            # Re-count the geometric decision from delivered coordinates.
            ok = longitudinal > across and int(longitudinal / across + 0.5) == len(boxes)
            for x, y, a, b in boxes:
                ok &= max((a - x) / (b - y), (b - y) / (a - x)) <= 2**0.5
            assert ok == o["matched"]
            compact = max(w / h, h / w) <= 2**0.5
            for name in pitch.METHODS:
                t = threshold
                if name in ("pitch", "margin"):
                    t = (1 + t) / 2 if compact else 0.5 if ok else t
                accept = o["confidence"] > t
                for whole, small in o["levels"]:
                    accept &= whole is not None and (
                        whole <= 19
                        or (ok and name in ("pitch", "resolution") and small is not None and small <= 19)
                    )
                assert accept == choices[name]
        results = {}
        for key, use in choices.items():
            record = o["run"] if use else o["old"]
            if key == "pitch":
                assert emit.identity(record) == emit.identity(o["principal"])
                record = o["principal"]
            equal = (
                emit.common.equal(image.size, record["length"], bool(record["axis"]))
                if use
                else record["boxes"]
            )
            challenge = dict(
                source=row["source"],
                old=o["old"],
                new=record,
                equal=equal,
                aspect=emit.common.aspect(image.size),
            )
            g = prior.grade(q, challenge, image)
            assert g["split"] == use
            results[key] = g
        yield dict(cohort=tag, results=results, earlier=results["checked"]["scores"]["new"]["complete"])


def groups(items, key):
    stats = previous.comparison(items, key)
    for group, info in stats.items():
        # Only the two actual full calls have measured timing. Only aggregates are public.
        info.pop("gain", None)
        info.pop("loss", None)
        if "against_uncorrected" in info:
            info["against_checked"] = info.pop("against_uncorrected")
        rows = [x for x in items if x["results"][key]["kind"] == group]
        flips = Counter((s["earlier"], s["results"][key]["scores"]["new"]["complete"]) for s in rows)
        info["better_than_checked"] = flips[False, True]
        info["worse_than_checked"] = flips[True, False]

    def strip(x):
        if isinstance(x, dict):
            for k in list(x):
                if k.endswith("_seconds"):
                    x.pop(k)
                else:
                    strip(x[k])

    strip(stats)
    return stats


def summarize(items):
    out = {}
    for k in ("old", "new"):
        seconds = [s["results"]["pitch"]["runtime"][k] for s in items]
        out[k] = dict(
            n=len(items),
            seconds=sum(seconds),
            median=median(seconds),
            p95=sorted(seconds)[(95 * len(seconds) + 99) // 100 - 1],
        )
    return out


def main(pin):
    start = perf_counter()
    cg = cpu()
    if RESULT.exists() or DATA.exists():
        raise FileExistsError("Retain published results")
    release = emit.check(pin)
    pages = controls(release)
    checks = {}
    table = {}
    cost = {}
    previous_result = read(src.prev.PUBLIC / "result.json")
    allrows = []
    with ZipFile(emit.DIR / "frames.zip") as z:
        used = set()
        for cohort in SETS:
            group = list(evaluate(cohort, release, z, used))
            assert len(group) == dict(repeat=3454, additional=2394, unassigned=1724)[cohort]
            t = table[cohort] = {k: groups(group, k) for k in pitch.METHODS}
            checks[cohort] = {k: previous.requirements(t[k], group, pages, k) for k in pitch.METHODS}
            if cohort != "unassigned":
                for k, v in t["checked"].items():
                    ref = previous_result["results"][cohort]["checked"][k]
                    for which in ("new", "old", "aspect", "equal"):
                        assert all(ref[which][field] == value for field, value in v[which].items())
            cost[cohort] = summarize(group)
            allrows.extend(group)
        assert len(z.namelist()) == len(used) and set(z.namelist()) == used
    assert emit.check(pin) == release
    grade = all(all(checks[c]["pitch"].values()) for c in SETS)
    assert previous_result["admission"]
    ledger = save_rows(DATA, allrows)
    runtime = receipt(cg, start)
    assert not runtime["swap_bytes"] and runtime["seconds"] < 5400
    write(
        RESULT,
        dict(
            input=release["bindings"]["inputs"],
            model=src.MODEL,
            freeze=pin,
            prior=src.CLAIM,
            ledger=ledger,
            files={p: sha(p) for p in CODE},
            eligible=grade,
            checks=checks,
            pages=pages,
            results=table,
            prediction_times=cost,
            cost=runtime,
        ),
    )
    print(sha(RESULT), grade, runtime)


if __name__ == "__main__":
    main(*sys.argv[1:])
