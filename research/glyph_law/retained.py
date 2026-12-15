"""Assess retention at fixed, aligned question and family addresses."""

from collections import defaultdict, Counter
from time import perf_counter
import sys

from research.glyph_law import retention as score
from research.glyph_law.retention import src, emit, exam, image
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows

RESULT = score.PUBLIC / "result.json"
TARGETS = dict(exam=6976, books=4096, transfer=2160)
LANGS = ("en", "zh")
ARMS = emit.VISUAL


def series(ledger):
    """Collect (case, resampling unit, outcomes) without discarding failures."""
    result = defaultdict(list)
    for r in ledger["exam"]:
        for a in ("writer", "separate"):
            if a in r["grades"]:
                k = r["task"] if a == "writer" else r["task"] + "_separate"
                result[k + "/" + r["tag"]].append((r["id"], r["unit"], r["grades"][a]))
    for r in ledger["books"]:
        for lang in ("all", r["language"]):
            tag = "books/" + lang + "/" + r["layout"]
            result[tag].append((r["example"], r["index"], r["writer"]))
    for r in ledger["transfer"]:
        state = "blank" if r["blank"] else "intact"
        for track in ("all", r["track"]):
            for mode in [r["mode"]] if r["mode"] == "original" else [r["mode"], "both"]:
                key = "/".join(("transfer", track, r["language"], state, mode))
                address = (r["rank"], r["side"], r["mode"], r["blank"])
                result[key].append((address, r["rank"], r["grades"]["writer"]))
    for k, rows in result.items():
        if len({r[0] for r in rows}) != len(rows):
            raise ValueError("Duplicate item", k)
    return result


def aggregate(conditions):
    table = {}
    if set(conditions) != set(ARMS) or not all(
        set(conditions[a]) == set(conditions["address"]) for a in ARMS
    ):
        raise ValueError("Different task coverage")
    for tag, example in conditions["address"].items():
        key = (
            "main"
            if tag.startswith("books/")
            else ("ended_chrf" if tag.startswith("translate/") else "exact")
        )
        vals = {}
        numbers = {}
        units = [r[1] for r in example]
        for arm in ARMS:
            rows = conditions[arm][tag]
            for base, got in zip(example, rows, strict=True):
                if got[:2] != base[:2] or set(got[2]) != set(base[2]):
                    raise ValueError("Mismatched question", arm, tag)
            values = Counter()
            for r in rows:
                values.update(r[2])
            numbers[arm] = dict(values)
            vals[arm] = [float(r[2][key]) for r in rows]
        intervals = {k: exam.interval(units, vals[k], vals["address"]) for k in ARMS[1:]}
        table[tag] = dict(
            n=len(units), clusters=len(set(units)), criterion=key, sums=numbers, vs_address=intervals
        )
    return table


def gates(table):
    names = [k + "/" + lang for k in ("numbers", "mgsm", "xquad") for lang in LANGS]
    names.extend("mlqa/" + lang + "/intact" for lang in LANGS)
    names.extend("books/all/" + k for k in image.LAYOUTS + (image.LOOKUP,))
    names.extend("transfer/all/" + lang + "/intact/both" for lang in LANGS)
    assert len(names) == 14 and all(table[k]["n"] > 0 for k in names)
    for k in image.LAYOUTS + (image.LOOKUP,):
        assert table["books/all/" + k]["n"] == 1024
    assert sum(table[f"transfer/all/{lang}/intact/both"]["n"] for lang in LANGS) == 720
    checks = {}
    for arm in ARMS[1:]:
        passed = {}
        for tag in names:
            record = table[tag]
            metric = record["criterion"]
            counts = record["sums"]
            diff = counts[arm][metric] - counts["address"][metric]
            # Integer count test avoids floating-point boundary decisions.
            passed[tag] = bool(50 * diff >= -record["n"])
        checks[arm] = dict(passed=all(passed.values()), conditions=passed)
    return checks


def load(arm, pin, freeze):
    report = score.PUBLIC / (arm + "-reading.json")
    if sha(report) != pin:
        raise ValueError("Wrong sequence of independent receipts")
    a = read(report)
    assert a["freeze"] == freeze and a["arm"] == arm and a["code"] == {k: sha(k) for k in score.CODE}
    assert set(a["readings"]) == set(emit.suites(score.TASK))
    for k, v in a["readings"].items():
        assert sha(score.path(arm, k)) == v
    entries = {k: list(load_rows(score.path(arm, k + "-grades"), v)) for k, v in a["ledgers"].items()}
    assert {k: len(v) for k, v in entries.items()} == TARGETS
    return series(entries)


def main(freeze, *pins):
    start = perf_counter()
    cg = src.bounds(8, False)
    if RESULT.exists():
        raise FileExistsError(RESULT)
    emit.check(score.TASK, freeze)
    check = dict(zip(ARMS, pins, strict=True))
    stats = aggregate({a: load(a, k, freeze) for a, k in check.items()})
    passfail = gates(stats)
    usage = src.receipt(cg, start)
    assert not usage["swap_bytes"] and usage["seconds"] < 5400
    write(
        RESULT,
        dict(
            freeze=freeze,
            readbacks=check,
            code=sha(__file__),
            trials=exam.TRIALS,
            seed=exam.SEED,
            statistics=stats,
            decisions=passfail,
            cost=usage,
        ),
    )
    print("terminal", sha(RESULT), passfail["shared"]["passed"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
