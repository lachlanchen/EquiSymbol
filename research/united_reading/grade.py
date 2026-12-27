"""Physical location and both-typeface decisions, with article-paired intervals."""

from collections import Counter
from itertools import product
import sys
import numpy as np

from equisymbol.visual_dialogue.ink import visual_hash
from research.ink_span import panels, sheets
from research.ink_span.grade import column_ids, targets, bounds, locate, exact
from research.whole_intervals import grade as prior
from . import study as u, release, seal
from .study import b, w, c, s


SEED = 20270111
N = 10000
METHODS = tuple(k + "_" + v for k in u.ARMS for v in release.CONTROLS)


def quotes(raw):
    book = w.read("result", u.ORIGINALS[0])
    baseline = c.consume(prior.FLAGS, book["observations"])
    pages, answers, _, _, _ = prior.join(book["closed"])
    entries = iter(seal.ingest(raw, "interval.gz"))
    for page in pages:
        corpus, i = page["corpus"], page["i"]
        for j, face in product((0, 1), s.STYLES):
            old = next(baseline)
            key = corpus, i, j, face
            assert key == (old["corpus"], old["i"], old["j"], old["face"])
            image, layout = sheets.form(page["passage"], page["queries"][j], face)
            src = visual_hash(image)
            assert src == old["source"] == page["hashes"][j][face]["normal"]
            actual = column_ids(image)
            marks = [q for q in layout if q.role == 1]
            legal = [
                (bounds(actual, *marks[a].box)[0], bounds(actual, *marks[b - 1].box)[1])
                for a, b in targets(marks, answers[corpus, i, j])
            ]
            assert legal and all(a < b for a, b in legal)
            record = {
                "plane": old["plane"],
                "whole": old["outputs"]["whole_normal"]["exact"],
            }
            possible = {}
            delivery = {}
            for v in panels.VIEWS:
                row = next(entries)
                assert key == (row["corpus"], row["i"], row["j"], row["face"])
                assert row["view"] == v and row["source"] == page["hashes"][j][face][v]
                for arm, out in row["arms"].items():
                    hit, allowed = exact(
                        [] if v == "no_passage" else legal,
                        locate(actual, out["passage"]),
                        out["span"],
                    )
                    assert not hit or out["status"] == "complete"
                    tag = arm + "_" + v
                    record[tag] = hit
                    possible[tag] = allowed
                    delivery[tag] = out["status"]
            yield dict(
                corpus=corpus,
                i=i,
                j=j,
                face=face,
                source=src,
                exact=record,
                possible=possible,
                status=delivery,
            )
    assert next(entries, None) is next(baseline, None) is None


def choices(raw, closed):
    first = b.read("result", u.ORIGINALS[1])
    assert first["sections"]["all"]["n"] == 1819
    fixed = b.read("seal", first["seal"])
    write = b.read("write", fixed["write"])
    assert write["full"] == u.FULL and write["roster"] == raw["option_source"]
    before = iter(c.consume(b.W / "predictions.gz", write["files"]["predictions.gz"]))
    grades = iter(c.consume(b.W / "grades.gz", first["rows"]))
    plan = b.read("roster", raw["option_source"])
    questions = release.release.questions(raw["option_source"])
    codes = c.consume(b.W / "private.gz", plan["files"]["private.gz"])
    entries = iter(seal.ingest(raw, "panel.gz"))
    proof = iter(c.consume(u.W / "ink.gz", closed["ink"]))
    for picture, gold in zip(questions, codes, strict=True):
        old = next(grades)
        q = picture["id"]
        assert q == old["id"] == gold["id"]
        fields = picture["fields"]
        y = gold["index"]
        absent = "".join(fields[2 + y].split()) not in "".join(fields[0].split())
        assert old["absent"] == absent and old["doc"] == picture["doc"]
        items = []
        for face in range(2):
            archived, nextrow, check = next(before), next(entries), next(proof)
            assert q == archived["id"] == nextrow["id"] == check["id"]
            assert face == archived["face"] == nextrow["face"] == check["face"]
            assert nextrow["page"] == archived["page"]
            previous = archived["arms"]["full"]
            stored = nextrow["arms"]["sequential_normal"]
            # Retain any numeric drift, even when the physical decisions agree.
            same = all(stored[k] == previous[k] for k in previous if k != "scores")
            drift = max(
                (
                    abs(v - t)
                    for v, t in zip(stored["scores"], previous["scores"], strict=True)
                ),
                default=0.0,
            )
            correct, ok, stops, ties = {}, {}, {}, {}
            for key, r in nextrow["arms"].items():
                assert (r["stop"] == "complete") == (r["choice"] is not None)
                ok[key] = r["choice"] == y
                correct[key] = ok[key] and check["ink"][key]
                stops[key] = r["stop"]
                ties[key] = r["tie"]
            items.append(
                dict(
                    correct=correct,
                    selected=ok,
                    status=stops,
                    ties=ties,
                    parity=same,
                    delta=drift,
                )
            )
        solved = {k: all(v["correct"][k] for v in items) for k in METHODS}
        solved["full"] = old["solved"]["full"]
        yield dict(
            id=q,
            doc=picture["doc"],
            genre=picture["genre"],
            absent=absent,
            hits=solved,
            views=items,
        )
    assert all(next(xs, None) is None for xs in (before, grades, entries, proof))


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


def compare(primary):
    return [(a + "_normal", b) for a in u.ARMS for b in primary] + [
        ("transfer_normal", "mix_normal"),
        ("transfer_normal", "sequential_normal"),
        ("mix_normal", "sequential_normal"),
    ]


def extract(rows, n):
    assert [(r["i"], r["j"], r["face"]) for r in rows] == list(
        product(range(n), (0, 1), s.STYLES)
    )
    totals, vec = {}, {}
    for k in ("whole", "plane", *METHODS):
        hit = np.asarray([r["exact"][k] for r in rows], bool).reshape(n, 2, 2)
        vec[k] = hit.all((1, 2))
        item = dict(
            photos=int(hit.sum()),
            faces=hit.sum((0, 1)).tolist(),
            questions=int(hit.all(-1).sum()),
            documents=int(vec[k].sum()),
        )
        if k in METHODS:
            item.update(
                attainable=sum(r["possible"][k] for r in rows),
                stops=Counter(r["status"][k] for r in rows),
            )
        totals[k] = item
    contrasts = paired(range(n), vec, compare(["whole", "plane"]))
    criteria = {}
    for k in u.ARMS:
        label = k + "_normal"
        bounds0 = {
            a: contrasts[label + "-" + a]["ci"][0] > -0.05 for a in ("whole", "plane")
        }
        tests = {
            v: totals[k + "_" + v]["photos"] * 20 <= 4 * n
            for v in ("no_question", "no_passage")
        }
        criteria[k] = (
            bounds0 | tests | dict(quarter=4 * totals[label]["documents"] >= n)
        )
    return dict(n=n, arms=totals, paired=contrasts, criteria=criteria)


def select(rows, all_cases=False):
    doc = [r["doc"] for r in rows]
    vector = {k: [r["hits"][k] for r in rows] for k in ["full", *METHODS]}
    flat = [x for r in rows for x in r["views"]]
    out = {}
    for k in vector:
        out[k] = dict(solved=sum(vector[k]))
        if k in METHODS:
            out[k].update(
                photos=sum(v["correct"][k] for v in flat),
                identities=sum(all(v["selected"][k] for v in r["views"]) for r in rows),
                stops=Counter(v["status"][k] for v in flat),
                ties=sum(v["ties"][k] for v in flat),
            )
    comparisons = compare(["full"]) + [
        (k + "_normal", k + "_" + v)
        for k in u.ARMS
        for v in ("no_question", "no_passage")
    ]
    contrasts = paired(doc, vector, comparisons) if all_cases else {}
    criteria = {}
    if all_cases:
        for k in u.ARMS:
            label = k + "_normal"
            controls = {
                v: contrasts[label + "-" + k + "_" + v]["ci"][0] > 0
                for v in ("no_question", "no_passage")
            }
            criteria[k] = controls | dict(
                full=contrasts[label + "-full"]["ci"][0] > -0.03,
                half=out[label]["solved"] * 2 >= len(rows),
            )
    return dict(
        n=len(doc),
        groups=len(set(doc)),
        arms=out,
        criteria=criteria,
        paired=contrasts,
        sequential=dict(
            same=sum(v["parity"] for v in flat),
            total=len(flat),
            max_drift=max(v["delta"] for v in flat),
        ),
    )


def main(pin):
    t, bound = u.begin(
        "result",
        u.path("seal"),
        u.R / "grade.py",
        u.R / "seal.py",
        u.R / "release.py",
        w.path("result"),
        w.R / "grade.py",
        b.path("result"),
        b.R / "grade.py",
        s.R / "grade.py",
        s.R / "sheets.py",
        s.R / "panels.py",
        s.file("recount"),
        s.BIPAR / "recount.json",
        s.EXAMS / "recount.json",
        "equisymbol/visual_dialogue/ink.py",
    )
    sealed, raw = seal.closure(pin)
    qrows = list(quotes(raw))
    assert len(qrows) == 1100
    groups = {}
    for name, n in panels.SIZES.items():
        groups[name] = extract([x for x in qrows if x["corpus"] == name], n)
    assert [g["arms"]["whole"]["documents"] for g in groups.values()] == [56, 19]
    print(
        "quotation",
        [
            (k, [row["arms"][a + "_normal"]["documents"] for a in u.ARMS])
            for k, row in groups.items()
        ],
        flush=True,
    )
    outcomes = list(choices(raw, sealed))
    assert len(outcomes) == 1819
    summary = dict(
        all=select(outcomes, True), absent=select([r for r in outcomes if r["absent"]])
    )
    for k in ("d", "m"):
        summary[k] = select([r for r in outcomes if r["genre"] == k])
    top = summary["all"]
    assert top["arms"]["full"]["solved"] == 1205
    parts = [*groups.values(), top]
    complete = top["sequential"]["same"] == top["sequential"]["total"]
    params = u.read("transfer", raw["transfer"])["total"]
    gates = {
        k: all(all(r["criteria"][k].values()) for r in parts)
        and params <= 87671236
        and complete
        for k in u.ARMS
    }
    improvement = all(
        r["paired"]["transfer_normal-mix_normal"]["ci"][0] > 0 for r in parts
    )
    print(
        "choices",
        [(arm, top["arms"][arm + "_normal"]["solved"]) for arm in u.ARMS],
        gates,
        flush=True,
    )
    u.emit(
        "result",
        t,
        bound,
        seal=pin,
        previous=u.ORIGINALS,
        evaluations=dict(
            interval=c.rows(u.W / "quote-results.gz", qrows),
            panel=c.rows(u.W / "choice-results.gz", outcomes),
        ),
        passages=groups,
        options=summary,
        gates=gates,
        passed=gates["transfer"],
        improved=improvement,
        seed=SEED,
        draws=N,
        total=params,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
