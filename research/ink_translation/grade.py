"""Grade sealed glyph streams by whole original documents."""

from collections import Counter, defaultdict
from statistics import mean
import sys
import re
import math
import unicodedata

import numpy as np
import orjson

from . import study as s, read, verify, ballot, emit
from .study import c

FILES = "quality.jsonl.gz"
METRICS = ("order", "pooled")
DRAWS = 10000


def clear(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def runs(text):
    return re.findall(r"[0-9]+", unicodedata.normalize("NFKC", text))


def measures(response, target):
    h, g = clear(response), clear(target)
    per = []
    p = []
    r = []
    for n in range(1, 1 + min(6, len(h), len(g))):

        def grams(z):
            return Counter(z[j : j + n] for j in range(len(z) - n + 1))

        hits = sum((grams(h) & grams(g)).values())
        guess, real = len(h) - n + 1, len(g) - n + 1
        per.append(5 * hits / (guess + 4 * real))
        p.append(hits / guess)
        r.append(hits / real)
    if not per or not sum(per):
        return dict(order=0.0, pooled=0.0)
    return dict(order=mean(per), pooled=5 * mean(p) * mean(r) / (4 * mean(p) + mean(r)))


def verify_chain(pin):
    assessed = s.read("ballot", pin)
    inspected = s.read("verification", assessed["verification"])
    release = s.read("outputs", assessed["outputs"])
    assert (
        inspected["outputs"] == assessed["outputs"]
        and inspected["inputs"] == release["inputs"]
    )
    assert inspected["cards"] == assessed["cards"]
    docs = [assessed, inspected, release]
    early = s.read("inputs", release["inputs"])
    screens = s.read("photos", early["photos"])
    roster = s.read("reservation", early["reservation"])
    assert (
        screens["reservation"] == early["reservation"]
        and early["book"] == release["book"]
    )
    for k in s.ARMS:
        p = s.read(k, release[k])
        assert p["inputs"] == release["inputs"] and p["parity"] == release["parity"]
        docs.append(p)
    for d in docs + [early, screens, roster]:
        for name in d["files"]:
            s.file(d, name)
    proposals = list(s.rows(release, emit.OUTPUT))
    assert len(proposals) == release["unique_ready"]
    assert all(
        x["index"] == i and set(x["answers"]) == set(s.SYSTEMS)
        for i, x in enumerate(proposals)
    )
    view = {
        (x["panel"], x["order"], x["view"]): x["writer"]
        for x in s.rows(release, "routes.jsonl.gz")
    }
    case = {(x["panel"], x["order"]): x for x in s.rows(early, read.PACKETS)}
    assert len(view) == len(case) * 2 == release["inputs_with_repeats"]
    references = {
        (name, x["order"]): x
        for name, src, _, file in read.offered(screens, roster)
        for x in s.rows(src, file)
    }
    assert case.keys() == references.keys()
    blind = {r["id"]: r["grade"] for r in s.rows(assessed, ballot.VOTES)}
    mapping = {
        (x["panel"], x["order"], x["arm"]): blind[x["id"]]
        for x in s.rows(inspected, verify.JOIN)
    }
    assert len(mapping) == inspected["conditions"]
    for (panel, h, label), i in view.items():
        q = case[panel, h][label]
        if i is None:
            assert q["status"] != "ready" and not q["runs"]
        else:
            assert q["status"] == "ready" and proposals[i]["runs"] == q["runs"]
    return assessed, screens, roster, references, proposals, view, mapping, case


def describe(ref, src, arm, decision, mark=None):
    text, stop, cost = (
        ("", "unavailable", 0)
        if decision is None
        else (decision["text"], decision["stop"], len(decision["actions"]))
    )
    val = measures(text, ref)
    val.update(
        stop=stop,
        emitted=cost,
        empty=not bool(clear(text)),
        complete=bool(clear(text)) and stop == "eos",
        exact=bool(clear(text)) and clear(ref) == clear(text),
        digit_runs=(runs(text) == runs(src)),
        visible=len(clear(text)),
        grade=mark,
        meaning=bool(mark == "whole" and stop == "eos" and clear(text)),
    )
    return val


def rows(cases, translations, index, mapping, images, labels):
    switch = {(p, x["key"]): k for (p, k), x in cases.items()}
    for (panel, k), x in cases.items():
        label = labels[x["ordinal"]]
        assert (
            c.digest(label["document_id"]) == x["group"]
            and label["segment_id"] == x["key"]
        )
        assert x["source"] == c.digest(label["source"]) and x["target"] == c.digest(
            label["target"]
        )
        ref = label["target"]
        src = label["source"]
        digits = bool(runs(src)) and runs(src) == runs(ref)
        result = {}
        alt = None if x["donor"] is None else switch[panel, x["donor"]]
        if alt is not None:
            assert x["group"] != cases[panel, alt]["group"]
        for arm in s.SYSTEMS:
            answers = {}
            for view in read.VIEWS:
                choices = [(view, k)]
                if alt is not None:
                    choices.append(("swap_" + view, alt))
                for name, q in choices:
                    response = index[panel, q, view]
                    item = (
                        None
                        if response is None
                        else translations[response]["answers"][arm]
                    )
                    vote = mapping.get((panel, q, arm)) if name == "picture" else None
                    answers[name] = describe(ref, src, arm, item, vote)
            result[arm] = answers
        yield dict(
            panel=panel,
            order=k,
            document=x["group"],
            domain=x["domain"],
            switch=alt,
            digits=digits,
            edits=images[panel, k]["picture"]["edits"],
            length=images[panel, k]["picture"]["letters"],
            reference_length=len(clear(ref)),
            methods=result,
        )


def summary(items):
    def measure(arm, view):
        def good(q):
            return [v["methods"][arm][view] for v in items if q(v)]

        many = good(lambda x: True)
        reviewed = [v for v in many if v["grade"] is not None]
        digits = good(lambda v: v["digits"])
        return dict(
            **{name: mean(v[name] for v in many) for name in METRICS},
            **{
                name: sum(v[name] for v in many)
                for name in ("empty", "complete", "exact", "emitted", "visible")
            },
            stops=dict(Counter(v["stop"] for v in many)),
            digits=len(digits),
            numbers=sum(v["digit_runs"] for v in digits),
            read=len(reviewed),
            whole=sum(v["meaning"] for v in reviewed),
            grades=dict(Counter(v["grade"] for v in reviewed)),
        )

    return dict(
        segments=len(items),
        documents=len({x["document"] for x in items}),
        edits=sum(x["edits"] for x in items),
        characters=sum(x["length"] for x in items),
        score={
            arm: {name: measure(arm, name) for name in items[0]["methods"][arm]}
            for arm in s.SYSTEMS
        },
    )


def draws(groups):
    docs = sorted(set(groups))
    n = len(docs)
    lookup = {k: i for i, k in enumerate(docs)}
    z = np.array([lookup[x] for x in groups])
    sizes = np.bincount(z)
    idx = np.random.Generator(np.random.PCG64(s.SEED)).integers(n, size=(DRAWS, n))
    lengths = sizes[idx].sum(1)
    return z, idx, lengths


def estimate(delta, blocks):
    z, idx, lengths = blocks
    d = np.bincount(z, weights=delta)[idx].sum(1) / lengths
    return dict(mean=float(np.mean(delta)), ci=np.quantile(d, [0.025, 0.975]).tolist())


def compare(examples):
    blocks = draws([r["document"] for r in examples])
    output = {}
    for name in METRICS:
        contrasts = {}
        for view in read.VIEWS:

            def values(a, f):
                return np.asarray([x["methods"][a][f][name] for x in examples])

            for a in s.SYSTEMS:
                truth = values(a, view)
                if "swap_" + view in examples[0]["methods"][a]:
                    contrasts[a + "_" + view + "_aligned"] = estimate(
                        truth - values(a, "swap_" + view), blocks
                    )
                if a != "original":
                    contrasts[a + "_" + view + "_baseline"] = estimate(
                        truth - values("original", view), blocks
                    )
                if a == "predict":
                    contrasts["predict_" + view + "_write"] = estimate(
                        truth - values("write", view), blocks
                    )
                if view == "picture":
                    contrasts[a + "_camera"] = estimate(
                        truth - values(a, "typed"), blocks
                    )
        output[name] = contrasts
    return output


def totals(entries):
    domains = defaultdict(list)
    for z in entries:
        domains[z["domain"]].append(z)
    if not entries:
        return dict(segments=0, documents=0, by_domain={}, contrasts={}, score={})
    return dict(
        **summary(entries),
        contrasts=compare(entries),
        by_domain={k: summary(v) for k, v in sorted(domains.items())},
    )


def verdict(main, screen, average):
    def above(t, k, lo):
        return (
            t["contrasts"].get(average, {}).get(k, dict(ci=[-math.inf]))["ci"][0] > lo
        )

    gate = {}
    for arm in s.ARMS:
        assert main["segments"]
        q = main["score"][arm]["picture"]
        tests = dict(
            coverage=bool(main["segments"] >= 256 and main["documents"] >= 50),
            quality=q[average] >= 0.25,
            stop=q["complete"] >= 0.95 * main["segments"],
            exchange=above(main, arm + "_picture_aligned", 0.12),
            baseline=above(main, arm + "_picture_baseline", -0.05),
        )
        gate[arm] = dict(
            checks=tests,
            qualified=all(tests.values()),
            real_coverage=screen["documents"] >= 24,
            real_dependence=above(screen, arm + "_picture_aligned", 0.0),
        )
    prefer = above(main, "predict_picture_write", 0.0)
    chosen = None
    if gate["write"]["qualified"]:
        chosen = "write"
    if gate["predict"]["qualified"] and (prefer or chosen is None):
        chosen = "predict"
    return dict(
        eligibility=gate,
        predictive_gain=prefer,
        preferred=chosen,
        passes_main=chosen is not None,
    )


def main(pin):
    t, b = s.begin(
        "score",
        *(
            s.R / (name + ".py")
            for name in (
                "grade",
                "ballot",
                "verify",
                "reserve",
                "read",
                "emit",
                "course",
                "locate",
            )
        ),
        c.check(s.A / "evaluation.md", verify.RULES),
        c.check(s.path("ballot"), pin),
    )
    assessed, screens, roster, cases, answers, view, labels, images = verify_chain(pin)
    edition = [
        orjson.loads(line)
        for line in c.check(s.WIN, s.LABELS).read_bytes().splitlines()
    ]
    records = list(rows(cases, answers, view, labels, images, edition))
    panels = {k: totals([x for x in records if x["panel"] == k]) for k in read.PANELS}
    assert panels["screen"]["segments"] == screens["selected"]["segments"]
    assert panels["typeset"]["segments"] == roster["typeset"]["segments"]
    gates = {m: verdict(panels["typeset"], panels["screen"], m) for m in METRICS}
    for k, val in panels.items():
        if val["segments"]:
            print(
                k,
                val["segments"],
                {m: round(val["score"][m]["picture"]["order"], 5) for m in s.SYSTEMS},
                flush=True,
            )
    print(gates["order"], flush=True)
    s.finish(
        "score",
        t,
        b,
        outputs=assessed["outputs"],
        verification=assessed["verification"],
        ballot=pin,
        files={FILES: c.rows(s.W / FILES, records)},
        panels=panels,
        gates=gates,
        primary="order",
        seed=s.SEED,
        draws=DRAWS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
