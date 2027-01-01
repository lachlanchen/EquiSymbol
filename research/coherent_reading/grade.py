"""Compare the common reader with each original component, with fixed output."""

from collections import defaultdict
from statistics import median
import sys

from research.open_reading import grade, check as spelling
from . import emit, study as s
from .study import c

DETAIL = "grades.jsonl.gz"
LANG = ("en", "zh", "tc")
PRINT = {"en": 204, "zh": 162, "tc": 134}
PREVIOUS = {"en": 202, "zh": 164, "tc": 60}


def goal():
    # No punctuation or dictionary adaptation in the joint experiment.
    words = {}
    for name in ("open-reading", "script-twins"):
        doc = s.original(name + "/reservation")
        file = "answers.jsonl.gz"
        for case, row in zip(
            doc["cases"],
            c.consume(c.HOME / name / file, doc["files"][file]),
            strict=True,
        ):
            assert all(case[k] == row[k] for k in ("pid", "lang", "donor", "group"))
            for i, (q, a) in enumerate(
                zip(case["questions"], row["values"], strict=True)
            ):
                assert q["id"] == a["id"] and a["locs"]
                key = (row["pid"], i)
                assert key not in words
                words[key] = a["gold"]
    doc = s.original("evidence-pass/reservation")
    file = "references.jsonl.gz"
    targets = {
        r["uid"]: r
        for r in c.consume(c.HOME / "evidence-pass" / file, doc["files"][file])
    }
    assert len(targets) == len(doc["cases"])
    museum = s.original("museum-screens/reservation")
    gold = c.read(c.HOME / "museum-screens" / "references.json", museum["references"])
    posted = {(r["id"], r["side"]): r for r in gold}
    assert len(posted) == len(gold) == 48
    for row in museum["sources"]:
        for side, q in enumerate(row["queries"]):
            assert posted[row["id"], side]["question"] == q
    return words, targets, posted


def grade_of(doc, gold, lang):
    text = doc.get("result", {}).get("text", "")
    stats = grade.judge(text, gold, lang)
    alt = spelling.score(text, gold, lang)
    assert int(alt[0]) == stats["exact"] and abs(stats["f1"] - alt[1]) < 1e-12
    return stats


def scored(ledger):
    words, targets, posted = goal()
    tilted = {
        (x["case"]["pid"], x["case"]["side"]): x
        for x in ledger
        if x["case"]["part"] == "tilted"
    }
    assert len(tilted) == 192
    for row in ledger:
        case = row["case"]
        key = case["part"]
        language = case["lang"]
        tag = "tc" if key == "traditional" else language
        opts = dict(companion=None)
        if key == "support":
            ref = targets[case["uid"]]
            assert all(ref[k] == v for k, v in case.items() if k != "part")
            tag = case["source"]
            positive = bool(ref["yes"])
            gold = ref["gold"]
        elif key == "museum":
            positive = True
            gold = posted[case["id"], case["side"]]["answers"]
        else:
            positive = True
            gold = words[case["pid"], case["side"]]
            if key == "tilted":
                other = tilted[case["pid"], 1 - case["side"]]
                assert other["case"]["p"] == case["p"]
                opts["companion"] = grade_of(other, gold, language)["exact"]
        ans = row.get("result")
        stats = (
            grade_of(row, gold, "en" if language == "en" else "zh")
            if positive
            else dict(exact=0, f1=0)
        )
        yield dict(
            case=case,
            index=row["index"],
            tag=tag,
            yes=positive,
            seconds=row["seconds"],
            response=row.get("layer"),
            available=ans is not None,
            show=bool(ans and ans["accepted"]),
            support=ans["support"] if ans else None,
            original=ans["original"]["sha256"] if ans else None,
            reading=ans["proposed"]["sha256"] if ans else None,
            **opts,
            **stats,
        )


def rates(data):
    n = len(data)
    assert n

    def avg(values):
        return sum(values) / n

    shown = sum(x["show"] for x in data)
    direct = sum(x["exact"] for x in data)
    accept = sum(x["show"] and x["exact"] for x in data)
    both = None
    if data[0]["case"]["part"] in ("traditional", "upright", "tilted", "museum"):
        pair = defaultdict(list)
        for x in data:
            pair[x["case"]["pid"]].append(x["exact"])
        assert all(len(z) == 2 for z in pair.values())
        both = sum(all(values) for values in pair.values())
    return dict(
        n=n,
        available=sum(x["available"] for x in data),
        exact=direct,
        f1=avg(r["f1"] for r in data),
        both=both,
        shown=shown,
        kept=accept,
        lost=direct - accept,
        retained=accept / direct if direct else None,
        precision=accept / shown if shown else None,
        seconds=sum(r["seconds"] for r in data),
        p50_ms=1000 * median(r["seconds"] for r in data),
    )


def mixed(data):
    rows = rates(data)
    pos = sum(x["yes"] for x in data)
    neg = len(data) - pos
    assert pos == neg == 128

    def ok(x):
        return (
            bool(x["show"] and x["exact"])
            if x["yes"]
            else x["available"] and not x["show"]
        )

    pairs = None
    if data[0]["tag"] != "external":
        groups = defaultdict(list)
        for x in data:
            groups[x["case"]["pair"]].append(x)
        assert len(groups) == 128 and all(
            len(g) == 2 and sum(x["yes"] for x in g) == 1 for g in groups.values()
        )
        pairs = sum(all(ok(x) for x in g) for g in groups.values())
    decline = sum(ok(x) for x in data if not x["yes"])
    return dict(
        **rows,
        yes=pos,
        no=neg,
        declines=decline,
        pairs=pairs,
        balanced=(rows["kept"] / pos + decline / neg) / 2,
        decline_all=0.5,
        always_quote=rows["exact"] / pos / 2,
    )


def report(data, angle, valid):
    def pick(k, tag):
        return [r for r in data if r["case"]["part"] == k and r["tag"] == tag]

    fixed = {k: rates(pick("traditional" if k == "tc" else "upright", k)) for k in LANG}
    assert [fixed[k]["n"] for k in LANG] == [256, 256, 246]
    rotated = {}
    for k in LANG[:2]:
        rows = pick("tilted", k)
        old = angle["panels"][k]["tilted"]
        assert len(rows) == old["n"] == 96
        rotated[k] = dict(
            **rates(rows),
            other=sum(x["companion"] for x in rows),
            untreated=old["arms"]["plain"]["exact"],
            previous=old["arms"]["auto"]["exact"],
        )
    natural = {}
    for k in ("en", "sc", "tc"):
        rows = pick("museum", k)
        natural[k] = {
            a: rates([x for x in rows if x["case"]["donor"] == v])
            for a, v in (("correct", False), ("other", True))
        }
        assert len(rows) == 32
    n = sum(v["correct"]["exact"] for v in natural.values())
    other = sum(v["other"]["exact"] for v in natural.values())
    support = {k: mixed(pick("support", k)) for k in ("en", "zh", "external")}
    checks = dict(
        pixel_and_repeat=valid,
        keep_reading=all(
            20 * (PRINT[k] - x["exact"]) <= x["n"] for k, x in fixed.items()
        ),
        traditional=fixed["tc"]["exact"] >= PREVIOUS["tc"] + 50,
        tilt=(not angle["decision"]["optional"])
        or all(
            x["exact"] * 10 >= x["n"] * 3
            and x["exact"] > max(x["untreated"], x["other"])
            for x in rotated.values()
        ),
        museum=n >= 30
        and n - other >= 20
        and all(v["correct"]["exact"] >= 6 for v in natural.values()),
    )
    direct = all(checks.values())
    extra = dict(
        english=support["en"]["pairs"] >= 64,
        keep=all((fixed[k]["retained"] or 0) >= 0.85 for k in LANG[:2]),
    )
    return dict(
        fixed=fixed,
        rotated=rotated,
        natural=natural,
        museum=dict(n=48, actual=n, other=other),
        support=support,
        decision=dict(
            direct=direct,
            checks=checks,
            extra=extra,
            optional=direct and all(extra.values()),
        ),
    )


def main(pin):
    t, b = s.begin(
        "score",
        s.R / "grade.py",
        s.R / "emit.py",
        s.R / "verify.py",
        c.check(s.path("verification"), pin),
        "research/open_reading/grade.py",
        "research/open_reading/check.py",
        "research/open_reading/corpus.py",
    )
    proof = s.read("verification", pin)
    out = s.read("outputs", proof["outputs"])
    ex = s.read("export", proof["export"])
    assert out["export"] == proof["export"]
    s.file(out, emit.PICTURES)
    ledger = list(s.rows(out, emit.LOG))
    assert len(ledger) == emit.TOTAL
    rows = list(scored(ledger))
    geom = c.read(c.BASE / "slanted-print" / "audit.json", ex["angle"])
    angle = c.read(c.BASE / "slanted-print" / "score.json", geom["score"])
    assert ex["tilt"] is geom["decision"]["optional"] is angle["decision"]["optional"]
    outcome = report(rows, angle, proof["all_checks"])
    print(outcome["decision"], outcome["museum"], flush=True)
    s.finish(
        "score",
        t,
        b,
        **outcome,
        verification=pin,
        rows=len(rows),
        source=proof["outputs"],
        export=proof["export"],
        cut=ex["cut"],
        files={DETAIL: c.rows(s.W / DETAIL, rows)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
