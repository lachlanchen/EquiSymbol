"""Measure ordered original ink retention and the repair of the counterexample."""

from __future__ import annotations
from collections import Counter, defaultdict
from statistics import median
from time import perf_counter
from zipfile import ZipFile
import sys

from radial import stream_mark_line as guard
from research import (
    reserve_stream_axis as src,
    emit_stream_axis as emit,
    grade_stream_run_camera as first,
)
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write, read
from research.emit_stream_inline import cpu, receipt

RESULT = src.PUBLIC / "result.json"
DATA = src.PRIVATE / "grade.jsonl.gz"
CODE = ("research/grade_stream_axis.py", "tests/test_grade_stream_axis.py", *first.FILES)


def flags(r):
    a = r["checks"]
    assert set(a) == set(guard.METHODS)
    assert a["corrected"] == bool(r["proposal"])
    assert a["checked"] == guard.admissible(r["levels"], 19)
    assert len(r["levels"]) == r["proposal"]
    assert not a["strict"] or a["checked"]
    assert not r["whole"] or not a["corrected"]
    return a


def stability(release, original):
    head = load_rows(src.roster.DATA / "controls.jsonl.gz", original["files"]["controls.jsonl.gz"])
    run = load_rows(emit.DIR / "stability.jsonl.gz", release["files"]["stability.jsonl.gz"])
    groups = defaultdict(Counter)
    for saved, item in zip(head, run, strict=True):
        assert all(item[k] == v for k, v in saved.items()) and not item["whole"]
        groups[saved["origin"]].update(flags(item))
        groups[saved["origin"]].update(n=1)
    assert {k: m["n"] for k, m in groups.items()} == dict(book=956, page=312, paragraph=490)
    return dict(groups)


def selected(arm, row):
    old = row["old"]
    if row["checks"][arm]:
        assert row["run"]["length"] == row["proposal"]
        return dict(row["run"], seconds=row["seconds"][arm])
    return dict(old, seconds=old["seconds"] + (0 if row["whole"] else row["seconds"][arm]))


def evaluate(cohort, release, info, old_info, z, oz, used):
    seen = cohort == "repeat"
    ref = old_info if seen else info
    location = src.roster.DATA if seen else src.DATA
    sources = src.roster.inputs(src.old.SOURCES) if seen else src.inputs(release["bindings"]["examples"])
    truth = load_rows(location / "bounds.jsonl.gz", ref["files"]["bounds.jsonl.gz"])
    path = cohort + ".jsonl.gz"
    outputs = load_rows(emit.DIR / path, release["files"][path])
    if seen:
        historical = read(src.roster.PUB / "result.json")
        paired = load_rows(first.DATA, historical["ledger"])
    else:
        paired = None
    for j, ((meta, data), q, r) in enumerate(zip(sources, truth, outputs, strict=True)):
        assert j == q["id"] == r["id"] == meta["id"] and r["source"] == meta["source"]
        assert (r["run"] is not None) == flags(r)["corrected"]
        im = emit.original(data)
        assert list(im.size) == meta["size"]
        emit.earlier.verify_frames(r["old"], oz if seen else z, im)
        if not seen:
            used.update(r["old"]["frames"])
        if r["run"] is not None:
            emit.earlier.verify_frames(r["run"], z, im)
            used.update(r["run"]["frames"])
        original = next(paired) if seen else None
        details = {}
        for arm in guard.METHODS:
            given = selected(arm, r)
            equal = (
                emit.earlier.equal(im.size, given["length"], bool(given["axis"]))
                if r["checks"][arm]
                else given["boxes"]
            )
            trial = dict(
                source=r["source"],
                old=r["old"],
                new=given,
                equal=equal,
                aspect=emit.earlier.aspect(im.size),
            )
            g = first.grade(q, trial, im)
            if original:
                assert original["id"] == q["id"] and original["pixels"] == r["source"]
                assert original["scores"]["old"] == g["scores"]["old"]
                assert original["scores"]["aspect"] == g["scores"]["aspect"]
            assert g["split"] == r["checks"][arm]
            details[arm] = g
        yield dict(
            cohort=cohort,
            results=details,
            earlier=original["scores"]["new"]["complete"] if seen else None,
        )
    assert not seen or next(paired, None) is None


def comparison(items, key):
    groups = sorted({r["results"][key]["kind"] for r in items})
    result = {}
    for name in groups:
        subset = [s for s in items if s["results"][key]["kind"] == name]
        rows = [s["results"][key] for s in subset]
        stats = first.group(rows)
        stats["sources"] = {
            k: first.group([r for r in rows if r["source"] == k])
            for k in sorted({r["source"] for r in rows})
        }
        accepts = [r for r in rows if r["split"]]
        if accepts:
            stats["when_taken"] = first.group(accepts)
            stats["when_taken"]["median_seconds"] = median(r["runtime"]["new"] for r in accepts)
        for label, a, b in [("gain", True, False), ("loss", False, True)]:
            r = next(
                (
                    s
                    for s in rows
                    if s["scores"]["new"]["complete"] == a and s["scores"]["old"]["complete"] == b
                ),
                None,
            )
            stats[label] = (
                None
                if not r
                else dict(
                    id=r["id"],
                    original=r["pixels"],
                    previous=r["frames"]["old"],
                    returned=r["frames"]["new"],
                )
            )
        if name in ("pair", "squeezed", "long"):
            stats["paired"] = first.compare(rows)
            if subset[0]["earlier"] is not None:
                corrected = [
                    dict(s, scores=dict(s["scores"], old=dict(complete=t["earlier"])))
                    for s, t in zip(rows, subset, strict=True)
                ]
                stats["against_uncorrected"] = first.compare(corrected)
        if name == "portfolio":
            stats["first"] = first.group([r for r in rows if r["index"] < 8 and not r["vertical"]])
        if name == "long":
            stats["lengths"] = {
                str(n): first.group([r for r in rows if len(r["boxes"]) == n])
                for n in sorted({len(r["boxes"]) for r in rows})
            }
        result[name] = stats
    return result


def requirements(results, items, controls, tag):
    one = results["one"]
    by_group = {k: dict(trigger=v[tag]) for k, v in controls.items()}
    if not {"pair", "squeezed", "long"} <= results.keys():
        return dict(sufficient=False)
    rules = first.checked(results, by_group, [s["results"][tag] for s in items])
    rules["singles"] = one["new"]["complete"] >= one["old"]["complete"]
    if "scan" in results:
        rules["book"] = results["scan"]["new"]["complete"] >= 54 and results["scan"]["n"] == 74
    return rules


def main(pin):
    start = perf_counter()
    root = cpu()
    if RESULT.exists() or DATA.exists():
        raise FileExistsError("Already graded")
    release = emit.check(pin)
    info = src.verify(release["bindings"]["examples"])
    old = src.roster.restore(src.old.SOURCES)
    earlier = read(first.OUT)
    assert all(sha(f) == v for f, v in earlier["assets"].items())
    pages = stability(release, old)
    checks = {}
    tables = {}
    allrows = []
    with ZipFile(emit.DIR / "frames.zip") as z, ZipFile(emit.earlier.DIR / "frames.zip") as oz:
        used = set()
        for cohort in emit.SETS:
            group = list(evaluate(cohort, release, info, old, z, oz, used))
            settings = old if cohort == "repeat" else info["extra"]
            assert len(group) == settings["cases"]
            names = Counter(
                s["results"]["checked"]["kind"] + "/" + s["results"]["checked"]["source"] for s in group
            )
            assert names == settings["categories"]
            stats = tables[cohort] = {}
            choose = checks[cohort] = {}
            for tag in guard.METHODS:
                stats[tag] = comparison(group, tag)
                choose[tag] = requirements(stats[tag], group, pages, tag)
            allrows.extend(group)
        assert len(z.namelist()) == len(used) and set(z.namelist()) == used
    ledger = save_rows(DATA, allrows)
    assert emit.check(pin) == release
    qualified = info["extra"]["qualified"]
    selected = qualified and all(all(parts["checked"].values()) for parts in checks.values())
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 7200
    write(
        RESULT,
        dict(
            freeze=pin,
            model=release["bindings"]["model"],
            input=release["bindings"]["examples"],
            reference=src.CLAIM,
            code={f: sha(f) for f in CODE},
            ledger=ledger,
            pages=pages,
            checks=checks,
            admission=qualified,
            eligible=selected,
            results=tables,
            cost=cost,
            draws=first.DRAWS,
            seed=first.SEED,
        ),
    )
    print(sha(RESULT), selected, checks, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
