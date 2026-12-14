"""Verify the shape test, prior archive and returned pixels independently."""

from collections import Counter, defaultdict
from math import isfinite
from time import perf_counter
from zipfile import ZipFile
import sys
from radial.stream_one_sign import original
from research import grade_stream_pitch as prior, emit_stream_ink_mass as emit
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write, read
from research.emit_stream_inline import cpu, receipt

src = emit.src
old = emit.old
common = old.common
grades = prior.previous.first
RESULT = src.PUBLIC / "result.json"
DATA = src.PRIVATE / "grade.jsonl.gz"
CODE = ("research/grade_stream_ink_mass.py", "tests/test_grade_stream_ink_mass.py", *prior.CODE)
METHODS = ("pitch", "square", "ink", "mass")


def count(areas, area):
    assert all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in areas)
    n = sum(areas)
    assert not n or 2 * n <= area <= 4_000_000
    # Count ordered pairs drawn on different components without forming squares.
    different = 0
    seen = 0
    for a in areas:
        different += 2 * seen * a
        seen += a
    result = n > 0 and 2 * different <= n * n
    if result:
        assert 2 * max(areas) >= n
    return result


def flags(o, t):
    a = o["checks"]
    n = o["proposal"]
    boxes = o["boxes"]
    assert set(a) == set(METHODS) and n == len(o["regions"]) == len(boxes)
    if not n:
        assert not any(a.values()) and o["axis"] in (None, -1)
        return a
    j = o["axis"]
    w, h = o["size"]
    conf = o["confidence"]
    assert not o["whole"] and j in (0, 1) and isfinite(conf) and 0.5 < conf <= 1 and n >= 2
    length, side = (h, w) if j else (w, h)
    regular = length > side and 2 * length >= (2 * n - 1) * side and 2 * length < (2 * n + 1) * side
    near = max(w, h) ** 2 <= 2 * min(w, h) ** 2
    full = True
    reduced = True
    for (left, b, r, d), (v, c, aa) in zip(boxes, o["regions"], strict=True):
        assert 0 <= left < r <= w and 0 <= b < d <= h
        dx, dy = r - left, d - b
        regular &= max(dx, dy) ** 2 <= 2 * min(dx, dy) ** 2
        if v is None:
            assert not aa
            full = reduced = False
        elif v > 19:
            valid = count(aa, dx * dy)
            full &= conf > t and valid
            reduced &= c is not None and c <= 19
        else:
            assert not aa
    if not regular:
        reduced = all(r[0] is not None and r[0] <= 19 for r in o["regions"])
    for key in METHODS:
        cutoff = 0.5 if regular else t
        if near:
            cutoff = 1 - (1 - t) ** 2 if key in ("square", "mass") else (1 + t) / 2
        expected = conf > cutoff and (reduced if key in ("pitch", "square") else full)
        assert expected == a[key], key
    assert not a["square"] or a["pitch"]
    assert not a["mass"] or a["ink"]
    return a


def controls(release, t):
    meta = src.base.old.restore(src.base.prev.old.SOURCES)
    frozen = load_rows(src.base.old.DATA / "controls.jsonl.gz", meta["files"]["controls.jsonl.gz"])
    current = load_rows(emit.DIR / "stability.jsonl.gz", release["files"]["stability.jsonl.gz"])
    groups = defaultdict(Counter)
    for r, a in zip(frozen, current, strict=True):
        assert all(a[k] == v for k, v in r.items()) and not a["whole"]
        groups[a["origin"]].update(flags(a, t))
        groups[a["origin"]].update(n=1)
    assert {k: g["n"] for k, g in groups.items()} == dict(book=956, page=312, paragraph=490)
    return dict(groups)


def gold(tag, pin):
    if tag in src.base.SETS:
        return prior.gold(tag, src.BEFORE)
    assert tag == "extension"
    return load_rows(src.DATA / "bounds.jsonl.gz", src.verify(pin)["files"]["bounds.jsonl.gz"])


def evaluate(tag, release, z, z0, used):
    pin = release["bindings"]["inputs"]
    file = tag + ".jsonl.gz"
    t = release["bindings"]["fit"]["calibrated"]
    output = load_rows(emit.DIR / file, release["files"][file])
    added = tag == "extension"
    for j, ((row, data), q, o) in enumerate(
        zip(src.inputs(tag, pin), gold(tag, pin), output, strict=True)
    ):
        assert j == q["id"] == row["id"] == o["id"] and o["source"] == row["source"]
        im = original(data)
        choices = flags(o, t)
        assert list(im.size) == row["size"] == o["size"]
        assert any(choices.values()) == (o["run"] is not None) == (o["archive"] is not None)
        assert o["archive"] in ("prior", "current", None)
        if o["run"]:
            assert all(o["run"][k] == o[k] for k in ("axis", "boxes"))
            assert o["run"]["mode"] == "run" and o["run"]["length"] == o["proposal"]
        if o["observed"]:
            assert old.identity(o["observed"]) == old.identity(o["run"] if choices["mass"] else o["old"])
        assert not added or (o["observed"] and o["archive"] != "prior")
        for record, new in [
            (o["old"], added),
            (o["observed"], True),
            (o["run"], o["archive"] == "current"),
        ]:
            if record is not None:
                common.verify_frames(record, z if new else z0, im)
                if new:
                    used.update(record["frames"])
        results = {}
        for key, use in choices.items():
            record = o["run"] if use else o["old"]
            if key == "mass" and o["observed"]:
                record = o["observed"]
            equal = (
                common.equal(im.size, record["length"], bool(record["axis"])) if use else record["boxes"]
            )
            g = grades.grade(
                q,
                dict(
                    source=row["source"],
                    old=o["old"],
                    new=record,
                    equal=equal,
                    aspect=common.aspect(im.size),
                ),
                im,
            )
            assert g["split"] == use
            results[key] = g
        yield dict(cohort=tag, results=results, earlier=results["pitch"]["scores"]["new"]["complete"])


def groups(items, key):
    table = prior.groups(items, key)
    for s in table.values():
        for name in ("better_than", "worse_than", "against"):
            if name + "_checked" in s:
                s[name + "_pitch"] = s.pop(name + "_checked")
    return table


def main(pin):
    start = perf_counter()
    cg = cpu()
    if RESULT.exists() or DATA.exists():
        raise FileExistsError("Keep existing results")
    release = emit.check(pin)
    assert sha(prior.RESULT) == src.DECISION
    previous = read(prior.RESULT)
    pages = controls(release, release["bindings"]["fit"]["calibrated"])
    checks = {}
    table = {}
    allrows = []
    timing = {}
    with ZipFile(emit.DIR / "frames.zip") as z, ZipFile(old.DIR / "frames.zip") as z0:
        used = set()
        for tag in src.SETS:
            rows = list(evaluate(tag, release, z, z0, used))
            assert len(rows) == dict(repeat=3454, additional=2394, unassigned=1724, extension=1724)[tag]
            t = table[tag] = {k: groups(rows, k) for k in METHODS}
            checks[tag] = {k: prior.previous.requirements(t[k], rows, pages, k) for k in METHODS}
            if tag in src.base.SETS:
                for k, v in t["pitch"].items():
                    ref = previous["results"][tag]["pitch"][k]
                    for which in ("new", "old", "aspect", "equal"):
                        assert v[which] == ref[which]
            else:
                timing[tag] = prior.summarize(
                    [dict(results=dict(pitch=s["results"]["mass"])) for s in rows]
                )
            allrows.extend(rows)
        assert len(z.namelist()) == len(used) and set(z.namelist()) == used
    assert emit.check(pin) == release
    eligible = all(all(checks[c]["mass"].values()) for c in src.SETS)
    ledger = save_rows(DATA, allrows)
    cost = receipt(cg, start)
    assert not cost["swap_bytes"] and cost["seconds"] <= 5400
    write(
        RESULT,
        dict(
            input=release["bindings"]["inputs"],
            model=src.base.MODEL,
            freeze=pin,
            prior=src.DECISION,
            ledger=ledger,
            files={p: sha(p) for p in CODE},
            eligible=eligible,
            checks=checks,
            pages=pages,
            results=table,
            prediction_times=timing,
            cost=cost,
        ),
    )
    print(sha(RESULT), eligible, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
