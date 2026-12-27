"""The identity of an answer is the set of original marked columns, at source coordinates.

The answer boxes retain their full lines. Once delivery and sheet identity have
been proved, the column set determines every original colour and position. No
OCR or language comparison is needed to grade a photographed return.
"""

from collections import Counter, defaultdict
from itertools import product
import sys
import numpy as np
from equisymbol.visual_dialogue import ink
from research.whole_passage import study as books
from research.unseen_exams import study as exams
from . import study as s, alphabet, panels, read, seal, sheets
from .study import c


DRAWS = 10_000
SEED = 20261231
LARGE = 8_767_123_696
LIMIT = LARGE // 100
FLAGS = s.A / "observations.jsonl.gz"


def strip(t):
    return "".join((t or "").split())


def source_pin(root, proof):
    done = c.read(root / "recount.json", proof)
    stamp = done["bindings"][str(root / "sealed.json")]
    return c.read(root / "sealed.json", stamp)


def alternatives(d, proof):
    if not d["closed"] or d["joined"]:
        raise RuntimeError("Cannot read references")
    data, vision, text = seal.closure(proof)
    pages = panels.sources(data)
    b = c.read(panels.DATA, s.COURSE)
    a = c.read(panels.EXAM, s.C3)
    bkeys = list(c.consume(books.KEYS, b["files"][books.KEYS.name]))
    akeys = list(c.consume(exams.KEYS, a["files"][exams.KEYS.name]))
    assert len(bkeys) == 182 and len(akeys) == 93
    answers = {}
    for page in pages:
        corpus, i = page["corpus"], page["i"]
        ref = (bkeys if corpus == "novels" else akeys)[i]
        assert page["id"] == ref["id"]
        for j in range(2):
            options = (
                ref["addresses"][j]["gold"]
                if corpus == "novels"
                else ref["gold"][j][:1]
            )
            choices = set(strip(r["text"]) for r in options)
            assert choices and all(t and t in strip(page["passage"]) for t in choices)
            answers[corpus, i, j] = choices
    return pages, answers, vision, text


def earlier(answers):
    ledger = {}
    for key, holder, file in (
        ("novels", source_pin(s.BIPAR, s.BOOKS), books.LEDGER),
        ("exams", source_pin(s.EXAMS, s.TEST), exams.LEDGER),
    ):
        for obj in c.consume(file, holder["ledger"]):
            if obj["arm"] != "plane" or obj.get("mode", obj.get("view")) != "normal":
                continue
            i = obj.get("i", obj.get("index"))
            j = obj["question"] if key == "novels" else obj["q"]
            face = obj.get("face", obj.get("layout"))
            answer = strip(obj["answer"])
            accepted = (
                bool(obj["clear"])
                and obj["stop"] in c.STOP
                and (key != "novels" or obj["size"] <= 128)
                and answer in answers[key, i, j]
            )
            assert (key, i, j, face) not in ledger
            ledger[key, i, j, face] = accepted
    assert len(ledger) == 1100
    return ledger


def targets(chars, accepted):
    body = "".join(x.ch for x in chars)
    found = []
    for item in sorted(accepted):
        j = 0
        while (p := body.find(item, j)) >= 0:
            found.append((p, p + len(item)))
            j = p + 1
    assert found
    return found


def column_ids(page):
    # All channels are equal. Address by row index, then column.
    a = np.asarray(page.convert("L"))
    return np.flatnonzero(a.reshape(-1, 32, a.shape[1]).min(1).ravel() < 255)


def bounds(visible, x, y, z, h):
    assert y % 32 == 0 and h - y == 32 and x < z
    base = y // 32 * 1024
    return tuple(int(k) for k in np.searchsorted(visible, (base + x, base + z)))


def locate(visible, cells):
    if not cells:
        return np.empty((0, 2), dtype=np.int64)
    rectangles = np.asarray(cells)
    assert (rectangles[:, 1] % 32 == 0).all() and (
        rectangles[:, 3] - rectangles[:, 1] == 32
    ).all()
    add = rectangles[:, 1:2] // 32 * 1024
    return np.searchsorted(visible, add + rectangles[:, [0, 2]])


def exact(candidates, intervals, span):
    if not len(intervals):
        return False, False
    left, right = intervals.T
    a, b = span or (0, 0)
    assert np.all(left[1:] >= right[:-1])
    # Prefix of retained ink widths distinguishes a missing stroke or column.
    lengths = np.concatenate(([0], np.cumsum(right - left)))
    result = False
    feasible = False
    for lo, hi in candidates:
        if (
            a < b
            and left[a] == lo
            and right[b - 1] == hi
            and lengths[b] - lengths[a] == hi - lo
        ):
            result = True
        i = int(np.searchsorted(right, lo, side="right"))
        j = int(np.searchsorted(left, hi, side="left"))
        if (
            i < j
            and j - i <= 128
            and left[i] == lo
            and right[j - 1] == hi
            and lengths[j] - lengths[i] == hi - lo
        ):
            feasible = True
    assert not result or feasible
    return result, feasible


def evaluate(pages, answers, vision, text, known):
    control = earlier(answers)
    raw = defaultdict(dict)
    plain = {}
    for r in c.consume(read.TEXT, text["ledger"]):
        k = (r["corpus"], r["i"], r["j"])
        a = r["answer"]
        plain[k] = a["status"] == "complete" and strip(a["answer"]) in answers[k]
    assert len(plain) == 550
    for r in c.consume(read.LEDGER, vision["ledger"]):
        k = r["corpus"], r["i"], r["j"], r["face"]
        slot = r["arm"], r["view"]
        assert slot not in raw[k]
        raw[k][slot] = r
    assert len(raw) == 1100
    for page in pages:
        corpus, i = page["corpus"], page["i"]
        for j, face in product((0, 1), s.STYLES):
            key = (corpus, i, j)
            fields = raw[key + (face,)]
            assert len(fields) == 8
            src, marks = sheets.form(page["passage"], page["queries"][j], face)
            assert ink.visual_hash(src) == page["hashes"][j][face]["normal"]
            active = column_ids(src)
            physical = [m for m in marks if m.role == 1]
            accepted = targets(physical, answers[key])
            # In the original passage a compact sequence of character boxes
            # includes every dark column between the two outside edges.
            allowed = [
                (
                    bounds(active, *physical[a].box)[0],
                    bounds(active, *physical[b - 1].box)[1],
                )
                for a, b in accepted
            ]
            assert all(i0 < i1 for i0, i1 in allowed)
            missing = min(
                sum(ch not in known for ch in value) for value in answers[key]
            )
            outcomes = {}
            for (arm, view), line in fields.items():
                assert line["source"] == page["hashes"][j][face][view]
                ans = line["reply"]
                boxes = ans["passage"]
                hit, possible = exact(
                    [] if view == "no_passage" else allowed,
                    locate(active, boxes),
                    ans["span"],
                )
                if hit:
                    assert ans["status"] == "complete"
                outcomes[arm + "_" + view] = dict(
                    exact=hit,
                    attainable=possible,
                    stop=ans["status"],
                    seconds=line["time"],
                    n_passage=len(boxes),
                    n_question=len(ans["question"]),
                    sequence=ans["eqg"],
                    png=ans["png"],
                    width=ans["span"][1] - ans["span"][0] if ans["span"] else 0,
                )
            yield dict(
                corpus=corpus,
                i=i,
                j=j,
                face=face,
                source=page["hashes"][j][face]["normal"],
                gold_occurrences=len(allowed),
                outside=missing,
                plane=control[key + (face,)],
                typed=plain[key],
                outputs=outcomes,
            )


def contrast(a, b, samples):
    x = a.astype(np.int32) - b.astype(np.int32)
    lower, upper = np.quantile(x[samples].mean(1), [0.025, 0.975])
    return dict(
        delta=float(x.mean()),
        interval=[float(lower), float(upper)],
        wins=int((x > 0).sum()),
        losses=int((x < 0).sum()),
        n=len(x),
    )


def summary(rows, n):
    assert len(rows) == n * 4
    vector = {}
    table = {}
    for arm in ["plane", "typed", *rows[0]["outputs"]]:
        native = arm not in ("plane", "typed")
        detail = [r["outputs"][arm] for r in rows] if native else []
        hits = [r["exact"] for r in detail] if native else [r[arm] for r in rows]
        grid = np.asarray(hits, dtype=bool).reshape(n, 2, 2)
        both = grid.all(1)
        vector[arm] = both.all(1)
        d = dict(
            pages=int(vector[arm].sum()),
            both=both.sum(0).tolist(),
            each=grid.sum((0, 1)).tolist(),
            total=sum(hits),
            question_both=int(grid.all(2).sum()),
        )
        if native:

            def first(flag):
                return next(
                    (
                        {k: r[k] for k in ("i", "j", "face", "source")}
                        | {
                            k: r["outputs"][arm][k]
                            for k in ("png", "sequence", "attainable", "stop")
                        }
                        for r in rows
                        if r["outputs"][arm]["exact"] == flag
                    ),
                    None,
                )

            d.update(
                attainable=sum(r["attainable"] for r in detail),
                stops=Counter(r["stop"] for r in detail),
                photos=len(detail),
                first_miss=first(False),
                first_success=first(True),
            )
        else:
            if arm == "typed":
                assert np.array_equal(grid[:, :, 0], grid[:, :, 1])
                d = dict(pages=d["pages"], total=d["each"][0], requests=2 * n)
        table[arm] = d
    rng = np.random.Generator(np.random.PCG64(SEED))
    samples = rng.integers(n, size=(DRAWS, n))
    comparisons = {}
    for x, y in (
        ("predict_normal", "plane"),
        ("direct_normal", "plane"),
        ("predict_normal", "direct_normal"),
        ("predict_normal", "hard_normal"),
        ("predict_normal", "ancestor_normal"),
        ("predict_normal", "typed"),
        ("direct_normal", "ancestor_normal"),
    ):
        comparisons[x + "_vs_" + y] = contrast(vector[x], vector[y], samples)
    unknown = [r for r in rows if r["outside"] > 0]
    cold = dict(
        photos=len(unknown),
        questions=len(unknown) // 2,
        correctly_quoted={
            mode: sum(r["outputs"][mode + "_normal"]["exact"] for r in unknown)
            for mode in read.ARMS
        },
    )
    small = table["predict_normal"]["pages"] >= n / 4
    erasure = {
        v: table["predict_" + v]["total"] <= 0.05 * 4 * n
        for v in ("no_question", "no_passage")
    }
    gate = dict(
        quarter=small,
        parity=comparisons["predict_normal_vs_plane"]["interval"][0] > -0.05,
        **erasure,
    )
    return dict(
        documents=n,
        all=table,
        paired=comparisons,
        out_of_inventory=cold,
        tests=gate,
        qualified=all(gate.values()),
    )


def account(rows, total):
    comparisons = {}
    for key, n in panels.SIZES.items():
        group = [x for x in rows if x["corpus"] == key]
        assert [(x["i"], x["j"], x["face"]) for x in group] == list(
            product(range(n), (0, 1), s.STYLES)
        )
        comparisons[key] = summary(group, n)
    assert [v["all"]["plane"]["pages"] for v in comparisons.values()] == [44, 18]

    def ahead(other):
        return all(
            a["paired"]["predict_normal_vs_" + other]["interval"][0] > 0
            for a in comparisons.values()
        )

    tests = dict(
        meets_document_gate=all(q["qualified"] for q in comparisons.values()),
        size=total <= LIMIT,
        ahead_of_plane=ahead("plane"),
        predictive_objective=ahead("direct_normal"),
        soft_evidence=ahead("hard_normal"),
    )
    return dict(
        corpora=comparisons,
        tests=tests,
        qualified=tests["meets_document_gate"] and tests["size"],
        parameters=total,
        nominal_ratio=LARGE / total,
        baseline=LARGE,
        threshold=LIMIT,
    )


def main(closed):
    paths = [
        s.file("closed"),
        s.R / "grade.py",
        s.R / "sheets.py",
        s.R / "seal.py",
        s.R / "read.py",
        s.R / "panels.py",
        s.BIPAR / "recount.json",
        s.EXAMS / "recount.json",
        s.BIPAR / "sealed.json",
        s.EXAMS / "sealed.json",
    ]
    t, b = s.begin("result", *paths)
    d = s.load("closed", closed)
    pages, answers, vision, text = alternatives(d, d["plain"])
    fit = s.load("predict", vision["predict"])
    scan = s.load("scan", s.load("course", fit["course"])["scan"])
    meta = s.load("alphabet", scan["alphabet"])
    words = alphabet.vocab()
    known = {words[i] for col in alphabet.columns(meta) for i in col}
    rows = list(evaluate(pages, answers, vision, text, known))
    flags = c.rows(FLAGS, rows)
    w = account(rows, fit["total"])
    print("tests", w["tests"], "ratio", w["nominal_ratio"], flush=True)
    for name, k in w["corpora"].items():
        print(
            name, {j: q["pages"] for j, q in k["all"].items()}, k["tests"], flush=True
        )
    s.publish(
        "result",
        t,
        b,
        closed=closed,
        observations=flags,
        prints=list(s.STYLES),
        bootstrap=dict(seed=SEED, draws=DRAWS),
        **w,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
