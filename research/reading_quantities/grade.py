"""Only the complete output closure can open the three answer collections."""

from collections import Counter
import sys
import numpy as np
from equisymbol import number_places as g
from research.answer_address import grade as prior
from research.retained_answers import worked
from . import study as s, emit
from .study import c


def open_labels(pin):
    frozen = s.read("freeze", pin)
    d = s.read("read", frozen["read"])
    assert frozen["verified"] and frozen["course"] == d["course"]
    assert frozen["files"] == d["files"] and frozen["weights"] == d["weights"]
    for k in frozen["files"]:
        s.file(frozen, k)
    course = s.read("course", frozen["course"])
    refs = list(s.rows(course, "reference.gz"))
    n = course["coverage"]["validation"]["retained"]
    assert frozen["outputs"] == len(s.ALL) * (3 * n + 887 + 42) and len(refs) == n
    return frozen, course, refs


def content(x, k):
    if x.get("error"):
        return None, None, "failed"
    out = x["parts"][k]["response"]
    if out is None:
        return None, None, "decline"
    return out, out["output"]["text"], out["operation"]


def one(x, k, label):
    out, text, status = content(x, k)
    kind, a, b, y = label
    exact = text == g.decimal(y)
    supported = (
        exact
        and status == g.NAMES[kind]
        and sorted(z["units"] for z in out["operands"]) == [a, b]
    )
    return dict(exact=int(exact), supported=int(supported), status=status)


def simple(x, majority, y):
    points = x.get("points", [])
    if len(points) < 2:
        return 0
    a, b = [r[-1] for r in points[:2]]
    return int(y == (a + b if majority == "sum" else abs(a - b)))


def old_labels():
    a, _ = emit.prev.panels()
    measure, decoder = prior.drop.score_api()
    tests, _ = prior.drop.reference_rows(a, decoder)
    books = prior.paired.keys()
    earlier = emit.past.read("result", s.EARLIER)
    base = {
        (z["corpus"], z["i"]): z
        for z in emit.past.rows(earlier, "outcomes.gz")
        if z["view"] == "pictured"
    }
    assert len(base) == 887

    def grade(row):
        k = row["corpus"]
        i = row["i"]
        prev = base[k, i]
        assert (row["id"], row["group"]) == (prev["id"], prev["group"])
        gold = tests[i]["valid"] if k == "drop" else books[i][0]
        scores = {arm: prior.outcome(row, arm, gold, measure) for arm in s.ALL}
        # The historical picture table used CUDA for the final reader. The
        # current series uses one CPU for every arm, including the control.
        scores["historical_gpu"] = prev["paired"]
        return scores

    return grade


def trials(frozen, course, refs):
    assign = old_labels()
    for row in s.rows(frozen, emit.LOG):
        i, k = row["i"], row["corpus"]
        shell = {f: row[f] for f in ("i", "corpus", "group", "view", "id")}
        if k == "ape":
            ref = refs[i]
            assert ref["id"] == row["id"] and ref["key"] == row["group"]
            kind, a, b, y = ref["label"]
            digits = [x[-1] for x in row.get("points", [])]
            if row["view"] == "typed" and not row.get("error"):
                assert digits == ref["values"]
            right, n = ref["routes"]
            yield dict(
                shell,
                operator=g.NAMES[kind],
                extra=len(ref["values"]) > 2,
                aliases=right > 1,
                ambiguous=right > n,
                ocr=digits == ref["values"],
                majority=simple(row, course["majority"], y),
                fields={arm: one(row, arm, ref["label"]) for arm in s.ALL},
            )
        elif k == "report":
            responses = {}
            for arm in s.ALL:
                out, text, status = content(row, arm)
                exact = (
                    status == "decline"
                    if worked.EXPECTED[i] is None
                    else text == worked.EXPECTED[i]
                )
                responses[arm] = dict(
                    text=text,
                    status=status,
                    exact=int(exact),
                    packet=out["output"]["packet"] if out else None,
                )
            yield dict(shell, fields=responses)
        else:
            yield dict(shell, fields=assign(row))


def stats(group):
    out = dict(
        n=len(group),
        ocr=sum(r["ocr"] for r in group),
        majority=sum(r["majority"] for r in group),
    )
    for name in s.ALL:
        a = [r["fields"][name] for r in group]
        exact = sum(z["exact"] for z in a)
        supported = sum(z["supported"] for z in a)
        out[name] = dict(
            exact=exact,
            supported=supported,
            unjustified=exact - supported,
            actions=dict(Counter(z["status"] for z in a)),
        )
    return out


def comparison(a, b, ix):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return dict(
        n=len(d),
        delta=float(d.mean()),
        ci=np.quantile(d[ix].mean(1), [0.025, 0.975]).tolist(),
        gains=int((d > 0).sum()),
        losses=int((d < 0).sum()),
    )


def decision(score, effects, retention, qualified):
    intact = score["pictured"]
    gates = {}
    for k in s.ARMS:
        guards = dict(
            gain=effects[k + "-retained"]["exact"]["ci"][0] > 0,
            exchange=effects[k + "-moved"]["exact"]["ci"][0] > 0,
            reading=all(
                score[v][k]["exact"] >= 0.60 * score[v]["n"]
                for v in ("pictured", "typed")
            ),
            operators=all(
                score[v]["n"] and score[v][k]["exact"] >= 0.50 * score[v]["n"]
                for v in ("difference", "sum")
            ),
            retention=all(
                (a["retained"] - a[k]) * 20 <= a["n"] for a in retention.values()
            ),
        )
        gates[k] = dict(criteria=guards, passes_descriptive=all(guards.values()))
    better = (
        effects["calculation-result_only"]["supported"]["ci"][0] > 0
        and 50 * (intact["result_only"]["exact"] - intact["calculation"]["exact"])
        <= intact["n"]
    )
    a, b = [gates[k]["passes_descriptive"] for k in s.ARMS]
    pick = "calculation" if b and (not a or better) else "result_only" if a else None
    return dict(
        qualification=qualified,
        engineering=gates,
        better_supported=better,
        descriptive=pick,
        qualified_reader=pick if qualified else None,
        default="retained",
    )


def compute(rows, qualified):
    sets = {
        k: [r for r in rows if r["corpus"] == "ape" and r["view"] == k]
        for k in ("pictured", "typed", "moved")
    }
    assert len({tuple(r["group"] for r in v) for v in sets.values()}) == 1
    paper = sets["pictured"]
    assert len({r["group"] for r in paper}) == len(paper)
    groups = {k: stats(v) for k, v in sets.items()}
    for k in ("sum", "difference"):
        groups[k] = stats([r for r in paper if r["operator"] == k])
    for k in ("extra", "aliases", "ambiguous", "ocr"):
        for status in (True, False):
            groups[k if status else "no_" + k] = stats(
                [r for r in paper if r[k] == status]
            )
    n = len(paper)
    ix = np.random.Generator(np.random.PCG64(s.SEED)).integers(0, n, size=(10000, n))
    effects = {}
    for a, b in [
        (s.ARMS[1], s.ARMS[0]),
        *((k, "retained") for k in s.ARMS),
        *((k, "moved") for k in s.ALL),
    ]:
        effects[a + "-" + b] = {}
        for metric in ("exact", "supported"):
            av = [r["fields"][a][metric] for r in paper]
            bv = (
                [r["fields"][a][metric] for r in sets["moved"]]
                if b == "moved"
                else [r["fields"][b][metric] for r in paper]
            )
            effects[a + "-" + b][metric] = comparison(av, bv, ix)
    retained = {}
    hardware = {}
    for k in ("drop", "en", "zh"):
        earlier = [r for r in rows if r["corpus"] == k]
        a = [r["fields"]["retained"] for r in earlier]
        z = [r["fields"]["historical_gpu"] for r in earlier]
        hardware[k] = dict(
            n=len(earlier),
            exact_gpu=sum(int(t["em"]) for t in z),
            exact_cpu=sum(int(t["em"]) for t in a),
            changed_packet=sum(
                x.get("packet") != y.get("packet") for x, y in zip(a, z, strict=True)
            ),
            changed_status=sum(
                x["status"] != y["status"] for x, y in zip(a, z, strict=True)
            ),
            changed_credit=sum(x["em"] != y["em"] for x, y in zip(a, z, strict=True)),
        )
        retained[k] = dict(
            n=len(earlier),
            **{a: sum(int(r["fields"][a]["em"]) for r in earlier) for a in s.ALL},
        )
    report = [r for r in rows if r["corpus"] == "report"]
    assert len(report) == 42
    transfer = {}
    for lang in ("en", "zh"):
        for mode in ("typed", "pictured", "eqg"):
            earlier = [z for z in report if z["group"] == lang and z["view"] == mode]
            assert [z["i"] for z in earlier] == list(range(7))
            transfer[lang + "-" + mode] = {
                k: dict(
                    exact=sum(x["fields"][k]["exact"] for x in earlier),
                    answer=earlier[5]["fields"][k]["text"],
                    action=earlier[5]["fields"][k]["status"],
                )
                for k in s.ALL
            }
    return dict(
        scores=groups,
        contrasts=effects,
        retention=retained,
        previous_device=hardware,
        example=transfer,
        decision=decision(groups, effects, retained, qualified),
    )


def main(pin):
    tick, b = s.begin(
        "result",
        s.path("read"),
        s.path("course"),
        s.path("freeze"),
        prior.s.R / "grade.py",
        prior.calc.R / "grade.py",
        prior.bp.R / "grade.py",
        emit.past.path("result"),
        emit.past.R / "worked.py",
    )
    f, course, refs = open_labels(pin)
    ledger = list(trials(f, course, refs))
    assert len(ledger) * len(s.ALL) == f["outputs"]
    report = compute(ledger, course["qualified"])
    print(
        report["scores"]["pictured"],
        report["retention"],
        report["decision"],
        flush=True,
    )
    k = "outcomes.gz"
    s.finish(
        "result",
        tick,
        b,
        freeze=pin,
        files={k: c.rows(s.W / k, ledger)},
        seed=s.SEED,
        draws=10000,
        verified=True,
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
