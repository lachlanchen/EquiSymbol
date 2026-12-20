"""Count mixed replies only after all of the free physical paths have closed."""

from __future__ import annotations
from collections import Counter
import sys
import numpy as np

from equisymbol.visual_dialogue import inline as m, volume as v
from research.visual_dialogue import common as c

from . import capture, traces as log, choose as d, learn, fit

RESULT = d.E / "result.json"
DETAIL = d.W / "grades.jsonl.gz"
METRICS = (
    "opened",
    "read_page",
    "ended",
    "valid",
    "typed",
    "pictured",
    "channels",
    "ordered",
    "reordered",
    "whole",
)
DRAW = 10000


def target(pieces):
    return tuple(
        ("picture", p["mark"]) if p["picture"] else ("type", p["text"]) for p in pieces
    )


def grade(pieces, claim, on_page):
    want = target(pieces)
    record = claim["answer"]["record"] if claim is not None else None
    got = (
        ()
        if record is None
        else tuple(
            ("picture", p["mark"]) if "mark" in p else ("type", p["text"])
            for p in record["parts"]
        )
    )
    end = bool(record and record["stop"] in c.STOP)
    valid = end and all(p[1] is not None for p in got)
    assert valid == bool(record and record["valid"])

    def channels(s):
        return tuple(k for k, _ in s)

    def same(kind):
        def take(s):
            return tuple(t for k, t in s if k == kind)

        return valid and take(got) == take(want)

    return dict(
        opened=record is not None,
        read_page=bool(record and on_page),
        ended=end,
        valid=valid,
        typed=same("type"),
        pictured=same("picture"),
        channels=valid and channels(got) == channels(want),
        ordered=valid and got == want,
        reordered=valid and got != want and Counter(got) == Counter(want),
        whole=valid and on_page and got == want,
        failure=(
            "no_page"
            if not record
            else "wrong_page"
            if not on_page
            else "capped"
            if not end
            else "invalid_bytes"
            if not valid
            else "wrong_channels"
            if channels(got) != channels(want)
            else "wrong_order"
            if Counter(want) == Counter(got) and got != want
            else "different"
            if got != want
            else "success"
        ),
    )


def verify_reference(r, book):
    t = log.supplied(book, r)
    signatures = []
    for q in r["questions"]:
        signatures.append((q["variant"], q["zh"]))
        for p in q["pieces"]:
            row = t.rows[p["address"] - 1]
            if not (
                p["field"] == row.field
                and p["mark"] == row.ink.digest
                and t.receive(row.ink) == p["address"]
                and p["text"] == (None if p["picture"] else row.reading)
            ):
                raise ValueError("Reference does not match the original piece")
    if (
        signatures[:4] != [(0, 0), (0, 1), (1, 0), (1, 1)]
        or [s[0] for s in signatures[4:]] != [2, 3]
        or {s[1] for s in signatures[4:]} != {0, 1}
    ):
        raise ValueError("Missing language or control")


def join(source, refs, records):
    cases = []
    with v.library() as book:
        for i, (r, secret) in enumerate(zip(source, refs, strict=True)):
            if d.project(secret) != r:
                raise ValueError("Wrong family")
            verify_reference(secret, book)
            grades = []
            for j, q in enumerate(secret["questions"]):
                methods = {}
                for arm in m.ARMS:
                    turn = records[arm][i]["turns"][j]
                    assert turn["question"] == q["question"]
                    methods[arm] = {}
                    for view in log.VIEWS:
                        claim = turn["views"][view]
                        correct = claim is not None and claim["input"] == dict(
                            rgb=r["image"], slots=r["rows"]
                        )
                        if view == "supplied" and not correct:
                            raise ValueError("Wrong supplied page")
                        methods[arm][view] = grade(q["pieces"], claim, correct)
                assert (
                    methods["split"]["actual"]["read_page"]
                    == methods["flat"]["actual"]["read_page"]
                )
                grades.append(
                    dict(
                        variant=q["variant"],
                        zh=q["zh"],
                        question=q["question"],
                        methods=methods,
                    )
                )
            cases.append(dict(**log.identity(r), kind=secret["kind"], turns=grades))
    return cases


def tabulate(rows):
    return dict(
        n=len(rows),
        **{k: sum(r[k] for r in rows) for k in METRICS},
        outcomes=dict(Counter(r["failure"] for r in rows)),
    )


def summarize(families, arm, view):
    def get(q):
        return q["methods"][arm][view]

    def subset(rule):
        return tabulate([get(q) for fam in families for q in fam["turns"] if rule(q)])

    by_language = {}
    truth = []
    for fam in families:
        row = []
        for language in (0, 1):
            pair = [
                get(q)["whole"]
                for q in fam["turns"]
                if q["variant"] < 2 and q["zh"] == language
            ]
            assert len(pair) == 2
            row.append(all(pair))
        truth.append(row)
    for lang, tag in enumerate(("en", "zh")):
        by_language[tag] = dict(
            paired=sum(row[lang] for row in truth),
            mixed=subset(lambda q: q["variant"] < 2 and q["zh"] == lang),
        )
    total = sum(sum(row) for row in truth)
    return dict(
        paired=total,
        pairs=2 * len(truth),
        four=sum(all(row) for row in truth),
        rate=total / (2 * len(truth)),
        language=by_language,
        mixed=subset(lambda q: q["variant"] < 2),
        type_only=subset(lambda q: q["variant"] == 2),
        picture_only=subset(lambda q: q["variant"] == 3),
    ), np.array(truth, dtype=np.float64)


def contrast(families, view):
    summary = {}
    arrays = {}
    for arm in m.ARMS:
        summary[arm], arrays[arm] = summarize(families, arm, view)
    rng = np.random.Generator(np.random.PCG64(learn.SEED))
    idx = rng.integers(len(families), size=(DRAW, len(families)))

    def ci(x):
        f = x.mean(axis=1)
        return np.quantile(f[idx].mean(axis=1), [0.025, 0.975]).tolist()

    for arm in m.ARMS:
        summary[arm]["interval"] = ci(arrays[arm])
    x = arrays["split"] - arrays["flat"]
    return dict(
        **summary,
        split_minus_flat=dict(
            mean=float(x.mean()),
            interval=ci(x),
            gains=int((x > 0).sum()),
            losses=int((x < 0).sum()),
        ),
    )


def outcomes(cases):
    result = {}
    for pool in d.DOMAINS:
        cohort = [r for r in cases if r["pool"] == pool]
        if len(cohort) < 48 or len(set(r["family"] for r in cohort)) != len(cohort):
            raise ValueError("Insufficient unique families")
        result[pool] = dict(
            n=len(cohort),
            kinds=dict(Counter(r["kind"] for r in cohort)),
            **{k: contrast(cohort, k) for k in log.VIEWS},
        )
    superiority = all(
        r["actual"]["split_minus_flat"]["interval"][0] > 0 for r in result.values()
    )
    acceptable = {}
    for arm, other in (("split", "flat"), ("flat", "split")):
        main = all(r["actual"][arm]["rate"] >= 0.5 for r in result.values())

        def passes(row, key):
            a, b = row["actual"][arm][key], row["actual"][other][key]
            assert a["n"] == b["n"] == row["n"]
            return (
                2 * a["whole"] >= row["n"]
                and 20 * (a["whole"] - b["whole"]) >= -row["n"]
            )

        controls = all(
            passes(r, k) for r in result.values() for k in ("type_only", "picture_only")
        )
        acceptable[arm] = dict(
            practical=main, controls=controls, eligible=main and controls
        )
    return dict(by_domain=result, criteria=acceptable, superiority=superiority)


def cost(rec):
    resources = {}
    for arm, pin in [(log.HEAD, rec["head"]), *rec["releases"].items()]:
        r = c.read(log.locations(arm)[0], pin)
        resources[arm] = {
            k: r[k] for k in ("gpu", "packets", "seconds", "counts", "cost")
        }
    for arm in m.ARMS:
        result = c.read(fit.files(arm)[0], rec[arm])
        parent = c.read(fit.original.FIT, result["parent"])
        resources[arm]["training"] = {
            k: result[k]
            for k in (
                "gpu",
                "parameters",
                "weights",
                "weight_bytes",
                "cost",
                "training_s",
            )
        }
    resources["title_training"] = {
        k: parent[k] for k in ("gpu", "weights", "weight_bytes", "cost")
    }
    return resources


def run(pin):
    clock = c.start()
    if RESULT.exists() or DETAIL.exists():
        raise FileExistsError(RESULT)
    rec, source, records = capture.reopen(pin)
    # No reference iterator exists before the joint closure.
    spec = c.read(d.SOURCE, rec["requests"])
    refs = c.consume(d.DATA / "answers.jsonl.gz", spec["files"]["answers"])
    cases = join(source, refs, records)
    scores = outcomes(cases)
    resources = cost(rec)
    out = dict(
        freeze=pin,
        requests=rec["requests"],
        seed=learn.SEED,
        draws=DRAW,
        grades=c.rows(DETAIL, cases),
        resources=resources,
        **scores,
        cost=c.cost(clock),
    )
    print(
        "result",
        c.save(RESULT, out),
        scores["criteria"],
        scores["superiority"],
        out["cost"],
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
