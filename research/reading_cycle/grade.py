"""Joint decision on the original Chinese logic test and three repeated tasks."""

from itertools import product
from collections import Counter, defaultdict
import sys
import numpy as np

from research.ink_span import sheets, panels
from research.ink_span.grade import column_ids, targets, bounds, exact, locate
from research.united_reading import seal as old
from research.whole_intervals import grade as prior
from . import study as a, release as rel, seal
from .study import u, b, w, c, s

SEED = 20270113
N = 10000
OLD = ["novels", "exams", "option"]


def paired(groups, vector, comparisons):
    """Resample each entire document with all its attached observations."""
    where = {x: i for i, x in enumerate(dict.fromkeys(groups))}
    n = len(where)
    rng = np.random.Generator(np.random.PCG64(SEED))
    deltas = np.asarray(
        [
            np.asarray(vector[a], int) - np.asarray(vector[b], int)
            for a, b in comparisons
        ]
    ).T
    assert deltas.shape == (len(groups), len(comparisons))
    sums = np.zeros((n, 1 + len(comparisons)), dtype=np.int32)
    np.add.at(
        sums,
        [where[k] for k in groups],
        np.column_stack((np.ones(len(groups), int), deltas)),
    )
    results = []
    for _ in range(N // 100):
        y = sums[rng.integers(n, size=(100, n))].sum(1)
        results.append(y[:, 1:] / y[:, :1])
    limits = np.quantile(np.concatenate(results), [0.025, 0.975], axis=0)
    return {
        a + "-" + b: dict(
            n=len(groups),
            groups=n,
            delta=float(v.mean()),
            gains=int((v > 0).sum()),
            losses=int((v < 0).sum()),
            ci=limits[:, j].tolist(),
        )
        for j, ((a, b), v) in enumerate(zip(comparisons, deltas.T, strict=True))
    }


def keys(config):
    d = a.read("roster", config["logic"])
    dev = rel.dev.read("roster", config["dev"])
    dev_ids = {
        r["id"]
        for r in c.consume(rel.dev.W / "questions.gz", dev["files"]["questions.gz"])
        if r["genre"] == "logic"
    }
    assert len(dev_ids) == 1569
    prev = b.read("roster", config["option"])
    for name, file, spec, base in (
        ("option", "private.gz", prev, b.W),
        ("train", "train.gz", d, a.W),
        ("dev", "private.gz", dev, rel.dev.W),
        ("test", "private.gz", d, a.W),
    ):
        for i, r in enumerate(c.consume(base / file, spec["files"][file])):
            if name == "train" and i >= 256:
                break
            if name != "dev" or r["id"] in dev_ids:
                yield name, r


def equal(p, q):
    if "span" in p:
        assert p.keys() == q.keys() and all(p[k] == q[k] for k in p if k != "score")
        return abs((p["score"] or 0) - (q["score"] or 0))
    assert p.keys() == q.keys() and all(p[k] == q[k] for k in p if k != "scores")
    return max(
        [0.0] + [abs(a - b) for a, b in zip(p["scores"], q["scores"], strict=True)]
    )


def quotation_rows(raw, previous, stats):
    pages, answers, *_ = prior.join(w.read("result", u.ORIGINALS[0])["closed"])
    earlier = (v for v in old.ingest(previous, "interval.gz") if v["view"] == "normal")
    current = iter(seal.unpack(raw, "interval"))
    for page in pages:
        corpus, i = page["corpus"], page["i"]
        views = []
        for q, face in product((0, 1), s.STYLES):
            ref = next(earlier)
            test = next(current)
            assert (test["corpus"], test["i"], test["j"], test["face"]) == (
                corpus,
                i,
                q,
                face,
            )
            assert ref["source"] == test["source"] == page["hashes"][q][face]["normal"]
            stats["quote"].append(
                equal(test["arms"]["transfer"], ref["arms"]["transfer"])
            )
            photo, layout = sheets.form(page["passage"], page["queries"][q], face)
            actual = column_ids(photo)
            marks = [m for m in layout if m.role == 1]
            legal = [
                (
                    bounds(actual, *marks[left].box)[0],
                    bounds(actual, *marks[right - 1].box)[1],
                )
                for left, right in targets(marks, answers[corpus, i, q])
            ]
            assert legal and all(x < y for x, y in legal)
            result = {}
            for arm, item in test["arms"].items():
                hit, _ = exact(legal, locate(actual, item["passage"]), item["span"])
                assert not hit or item["status"] == "complete"
                result[arm] = dict(exact=bool(hit), stop=item["status"])
            views.append(result)
        yield dict(
            section=corpus,
            id=str(i),
            doc=str(i),
            views=views,
            hits={k: all(v[k]["exact"] for v in views) for k in a.ARMS},
        )
    assert next(earlier, None) is next(current, None) is None


def answers(raw, proof, previous, stats):
    original = iter(old.ingest(previous, "panel.gz"))
    current = iter(seal.unpack(raw, "panel"))
    valid = iter(c.consume(a.W / "valid.gz", proof["valid"]))
    inputs = iter(rel.panels(raw["sources"]))
    for section, r in keys(raw["sources"]):
        y = r["index"]
        views = []
        for face in range(2):
            group, question, j = next(inputs)
            z, v = next(current), next(valid)
            assert (
                z["face"] == v["face"] == j == face
                and z["section"] == v["section"] == group == section
            )
            assert z["doc"] == r["doc"] == question["doc"]
            assert z["id"] == r["id"] == question["id"] == v["id"]
            if section == "option":
                q = next(original)
                assert (
                    q["id"] == z["id"]
                    and z["pages"]["normal"] == q["page"]
                    and q["face"] == face
                )
                stats["option"].append(
                    equal(z["arms"]["transfer_normal"], q["arms"]["transfer_normal"])
                )
            row = {}
            for key, reply in z["arms"].items():
                name, mode = key.split("_", 1)
                choice = reply["choice"]
                assert (reply["stop"] == "complete") == (choice is not None)
                if mode == "reverse" and choice is not None:
                    assert len(reply["scores"]) == 4
                    choice = 3 - choice
                ok = choice == y
                full = v["valid"][key]
                label = name if mode == "normal" else key
                row[label] = dict(
                    choice=choice,
                    exact=ok and full,
                    correct=ok,
                    ink=full,
                    stop=reply["stop"],
                    tie=reply["tie"],
                )
            views.append(row)
        p, _, *candidates = question["fields"]
        absent = "".join(candidates[y].split()) not in "".join(p.split())
        yield dict(
            section=section,
            id=r["id"],
            doc=r["doc"],
            index=y,
            absent=absent,
            views=views,
            hits={k: all(v[k]["exact"] for v in views) for k in views[0]},
        )
    assert all(next(x, None) is None for x in (current, original, inputs, valid))


def report(rows, kind):
    n = len(rows)
    assert n
    vector = {k: [r["hits"][k] for r in rows] for k in rows[0]["hits"]}
    flat = [v for r in rows for v in r["views"]]
    book = kind in panels.SIZES
    summary = {}
    for k, values in vector.items():
        films = [row[k] for row in flat]
        entry = dict(
            solved=sum(values),
            singles=sum(e["exact"] for e in films),
            status=Counter(e["stop"] for e in films),
        )
        if not book:
            entry.update(
                selected=sum(e["correct"] for e in films),
                lost=sum(e["correct"] and not e["ink"] for e in films),
                ties=sum(e["tie"] for e in films),
                absent=sum(
                    hit and r["absent"] for hit, r in zip(values, rows, strict=True)
                ),
                chosen=[sum(e["choice"] == j for e in films) for j in range(4)]
                if kind != "option"
                else None,
            )
        if kind == "test" and k in a.ARMS:
            flags = [
                v[k]["choice"] != v[k + "_reverse"]["choice"]
                for v in flat
                if v[k]["choice"] is not None
                and v[k + "_reverse"]["choice"] is not None
            ]
            entry["order"] = dict(
                changed=sum(flags),
                comparable=len(flags),
                failed_pair=len(flat) - len(flags),
            )
        summary[k] = entry
    comparisons = [(k, "transfer") for k in a.STUDENTS] + [
        ("cycle", "labels"),
        ("cycle", "mean"),
        ("mean", "labels"),
    ]
    if kind == "test":
        comparisons.extend(
            (k, k + "_" + v)
            for k in a.ARMS
            for v in ("no_passage", "no_question", "reverse")
        )
    report = paired([r["doc"] for r in rows], vector, comparisons)
    examples = {}
    for u0, u1 in comparisons:
        tag = u0 + "-" + u1
        examples[tag] = {}
        for sign in ("gain", "loss"):
            candidate = next(
                (
                    r
                    for r in rows
                    if r["hits"][u0] != r["hits"][u1]
                    and r["hits"][u0] == (sign == "gain")
                ),
                None,
            )
            examples[tag][sign] = (
                None if candidate is None else {k: candidate[k] for k in ("id", "doc")}
            )
    return dict(
        n=n,
        groups=len({r["doc"] for r in rows}),
        prints=len(flat),
        absent=None if book else sum(r["absent"] for r in rows),
        labels=[sum(r["index"] == j for r in rows) for j in range(4)]
        if kind in ("test", "train", "dev")
        else None,
        models=summary,
        paired=report,
        transitions=examples,
    )


def gates(sections):
    test = sections["test"]
    pair = test["paired"]
    z = test["models"]["cycle"]
    order = z["order"]
    result = dict(
        size=test["n"] >= 500,
        accuracy=100 * z["solved"] >= 35 * test["n"],
        reversal=order["comparable"] > 0
        and 100 * order["changed"] <= order["comparable"],
    )
    for other in ("transfer", "labels", "cycle_no_question", "cycle_no_passage"):
        result[other] = pair["cycle-" + other]["ci"][0] > 0
    for collection in OLD:
        result["keep_" + collection] = (
            sections[collection]["paired"]["cycle-transfer"]["ci"][0] > -0.03
        )
    gain = pair["cycle-mean"]["ci"][0] > 0
    return dict(
        criteria=result,
        mean=gain,
        qualified=all(result.values()),
        position=all(result.values()) and gain,
    )


def main(pin, older):
    t, bound = a.begin(
        "result",
        *rel.code(),
        a.R / "seal.py",
        a.path("seal"),
        a.R / "grade.py",
        u.path("recount"),
        u.R / "seal.py",
        w.path("result"),
        w.R / "grade.py",
        s.R / "grade.py",
        s.R / "sheets.py",
    )
    proof, raw = seal.closure(pin)
    external = u.read("recount", older)
    oldscore = u.read("result", external["result"])
    _, previous = old.closure(oldscore["seal"])
    assert previous["transfer"] == a.read("labels", raw["pins"][0])["prior"]
    drift = defaultdict(list)
    groups = defaultdict(list)
    for r in quotation_rows(raw, previous, drift):
        groups[r["section"]].append(r)
    for r in answers(raw, proof, previous, drift):
        groups[r["section"]].append(r)
    assert {k: len(v) for k, v in groups.items()} == dict(
        **panels.SIZES,
        option=1819,
        dev=1569,
        train=256,
        test=a.read("roster", raw["sources"]["logic"])["testing"],
    )
    totals = {}
    for k, rows in groups.items():
        totals[k] = report(rows, k)
        print(
            k, len(rows), [totals[k]["models"][j]["solved"] for j in a.ARMS], flush=True
        )
        if k in OLD:
            target = (
                oldscore["passages"][k]["arms"]["transfer_normal"]["documents"]
                if k != "option"
                else oldscore["options"]["all"]["arms"]["transfer_normal"]["solved"]
            )
            assert totals[k]["models"]["transfer"]["solved"] == target
    parity = {k: dict(n=len(v), max_score_drift=max(v)) for k, v in drift.items()}
    decision = gates(totals)
    print(decision, flush=True)
    a.emit(
        "result",
        t,
        bound,
        seal=pin,
        recount=older,
        parity=parity,
        sections=totals,
        decision=decision,
        rows=c.rows(a.W / "outcomes.gz", (r for rows in groups.values() for r in rows)),
        seed=SEED,
        draws=N,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
