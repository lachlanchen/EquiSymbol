"""Separate finding both pages, returning a keyed answer and doing both."""

from ast import literal_eval
from collections import defaultdict
from statistics import fmean
import sys
import numpy as np

from research.reading_library import book_result
from research.long_documents.score import grade
from . import study as u, write, seal
from .study import c, d

STAGE = "result"
ROWS = "grades.gz"
NAMES = ("any", "both", "answer", "joint", "book_answer", "book_joint", "complete")
CHECKS = (
    ("picture_pair", "picture_two"),
    ("picture_pair", "picture_one"),
    ("picture_two", "picture_one"),
    ("picture_pair", "typed_pair"),
    ("picture_two", "typed_two"),
    ("picture_one", "typed_one"),
    *(("both", op) for op in (*u.CONTROLS[1:], *u.SELECTION)),
)


def measure(reply, locations, key):
    actual = set(reply["numbers"]) if reply else set()
    either = bool(actual & locations)
    both = bool(locations and locations <= actual)
    a = reply and reply["reply"]
    complete = bool(a and a["valid"] and a["stop"] in c.STOP)
    # The declared two-source question cannot be verified if an address does not exist.
    exact = bool(locations and a and grade(a["text"], key, a["stop"], a["valid"]))
    broad = bool(locations and a and book_result.correct(a, [key]))
    return dict(
        any=either,
        both=both,
        answer=exact,
        joint=both and exact,
        book_answer=broad,
        book_joint=both and broad,
        complete=complete,
    )


def join(closed):
    release = u.read("write", closed["write"])
    assert closed["rank"] == release["rank"]
    _, plan, jobs, _, _, locations = write.inputs(closed["rank"])
    answers = u.rows(closed, seal.ROWS)
    original = c.read(d.V2_FILE, d.V2)
    index = {q["row"]: (q, job) for job in jobs for q in job["questions"]}
    assert list(index) == [a["row"] for a in answers]
    results = []
    for a in answers:
        i = a["row"]
        q, job = index[i]
        item = original[i]
        assert a["ink"] == q["ink"] and q["text"] == item["question"].strip()
        assert a["group"] == job["group"] and job["name"] == c.digest(item["doc_id"])
        place = locations[i]
        assert place["pages"] == sorted(set(literal_eval(item["evidence_pages"])))
        valid = place["valid"]
        assert set(a["arms"]) == set(u.ALL if valid else u.SELECTION)
        ref = set(place["pages"]) if valid else set()
        arms = {k: measure(a["arms"].get(k), ref, item["answer"]) for k in u.ALL}
        results.append(dict(group=a["group"], row=i, valid=valid, arms=arms))
    assert (
        len(results) == plan["questions"]
        and sum(not r["valid"] for r in results) == plan["invalid"]
    )
    use = defaultdict(list)
    for a in answers:
        for k, item in a["arms"].items():
            use[k].append(item)
    grid = {
        k: {
            dim: dict(
                count=len(v),
                minimum=min(t[dim] for t in v),
                mean=fmean(t[dim] for t in v),
                maximum=max(t[dim] for t in v),
            )
            for dim in ("sheet_positions", "question_positions")
        }
        for k, v in use.items()
    }
    return results, grid


def totals(rows):
    return {
        arm: {k: sum(a["arms"][arm][k] for a in rows) for k in NAMES} for arm in u.ALL
    }


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["group"]].append(r)

    def vector(records):
        tab = totals(records)
        return [[tab[a][m] / len(records) for m in NAMES] for a in u.ALL]

    matrix = np.array([vector(by[g]) for g in sorted(by)])
    means = matrix.mean(axis=0)
    n = len(matrix)
    valid = [r for r in rows if r["valid"]]
    valid_docs = len({a["group"] for a in valid})
    draws = np.random.Generator(np.random.PCG64(u.SEED)).integers(0, n, (10000, n))
    result = {}
    for a, b in CHECKS:
        delta = matrix[:, u.ALL.index(a)] - matrix[:, u.ALL.index(b)]
        pct = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5], axis=0)
        out = {}
        for j, k in enumerate(NAMES):
            out[k] = dict(
                change=float(delta[:, j].mean()),
                ci=pct[:, j].tolist(),
                wins=sum(r["arms"][a][k] and not r["arms"][b][k] for r in rows),
                losses=sum(r["arms"][b][k] and not r["arms"][a][k] for r in rows),
            )
        result[a + "-" + b] = out
    overall = totals(rows)
    mean = {
        a: dict(zip(NAMES, means[i].tolist(), strict=True)) for i, a in enumerate(u.ALL)
    }

    def test(a, b, m):
        return valid_docs >= 48 and result[a + "-" + b][m]["ci"][0] > 0

    main = "picture_pair"
    baseline = "picture_two"
    choose = (
        test(main, baseline, "both")
        and overall[main]["joint"] >= overall[baseline]["joint"]
    )
    advantage = test(main, "picture_one", "answer")
    help_both = all(test("both", k, "answer") for k in u.CONTROLS[1:])
    automatic = bool(
        choose
        and advantage
        and test(main, baseline, "joint")
        and overall[main]["joint"] * 2 > len(rows)
        and mean[main]["joint"] > 0.5
    )
    special = {}
    for m in ("answer", "book_answer"):
        wins = [r["arms"] for r in valid if r["arms"]["both"][m]]
        special[m] = {
            k: sum(all(not v[j][m] for j in arms) for v in wins)
            for k, arms in (
                ("neither_single", u.CONTROLS[1:3]),
                ("neither_replacement", u.CONTROLS[3:]),
                ("none_of_four", u.CONTROLS[1:]),
            )
        }
    return dict(
        requests=len(rows),
        documents=n,
        valid=len(valid),
        valid_documents=valid_docs,
        totals=overall,
        valid_only=totals(valid),
        mean=mean,
        contrasts=result,
        diagnosis=special,
        decision=dict(
            order=choose,
            advantage_over_one=advantage,
            both_help=help_both,
            automatic=automatic,
        ),
    )


def main(pin):
    tick, bind = u.begin(
        STAGE,
        u.R / "score.py",
        u.R / "seal.py",
        u.path("write"),
        u.path("seal"),
        d.R / "score.py",
        "research/reading_library/book_result.py",
        *write.FILES,
    )
    closed = u.read("seal", pin)
    grades, use = join(closed)
    files = {ROWS: c.rows(u.W / ROWS, grades)}
    assert u.rows(dict(files=files), ROWS) == grades
    u.publish(
        STAGE, tick, bind, seal=pin, files=files, positions=use, **summarize(grades)
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
