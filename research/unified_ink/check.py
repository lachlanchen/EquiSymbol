"""A separate recount from the earlier and current raw replies.

Recover the cited location from the physical centres. Resample by multiplying
one vector of document means by the matrix of draw multiplicities.
"""

from collections import Counter
from math import fsum, isclose
import sys
import numpy as np
from research.ink_pressure import reserve, study as before, check as control
from research.two_sided_ink.check import text_credits
from . import study as s, capture, write, grade
from .study import c

PLACED = {"previous", "strokes", "rows"}
TYPED = {"previous_text", "typed"}
NAMES = PLACED | TYPED | {"other"}


def recount(release):
    cap = s.read("capture", release["capture"])
    ans = s.read("answers", release["answers"])
    assert ans["capture"] == release["capture"]
    pop = before.read("population", cap["population"])
    labels = {q["id"]: q["targets"] for q in before.rows(pop, reserve.GOLD)}
    passages = reserve.inputs(pop)
    results = {}
    paper = {}

    def add(mode, i, face, ask, status, out, boxes):
        key = mode, i, face, ask
        assert (
            key not in results and mode in NAMES and ask in (0, 1) and i in range(128)
        )
        assert (face == "") == (mode in TYPED)
        doc = passages[i]
        body = doc["passage"]
        truth = labels[doc["id"]][ask]
        hit, f1 = text_credits(out, [body[left:right] for left, right in truth], "zh")
        place = False
        if hit and mode in PLACED and boxes is not None:
            if (i, face) not in paper:
                paper[i, face] = reserve.paper.centres(body, face)["boxes"]
            event = dict(stop="complete", word=None, boxes=boxes, answer=dict(text=out))
            place = control.location(event, body, truth, paper[i, face])[0]
        results[key] = dict(
            status=status,
            delivered=int(status == "answer"),
            exact=int(hit),
            placed=int(place),
            f1=f1,
        )

    previous = before.read("check", cap["old"])
    old = before.read("result", previous["result"])
    freeze = before.read("freeze", old["freeze"])
    assert freeze["population"] == cap["population"]
    for tag, stage, group in (
        ("pressure", "varied", "intact"),
        ("hands", "control", "typed"),
    ):
        source = before.read(stage, freeze["readings"][tag])
        for row in before.rows(source, source["log"]):
            if row["group"] != group:
                continue
            i = row["position"]
            assert (
                row["id"] == passages[i]["id"]
                and row["read"] == i
                and not row["displaced"]
            )
            face = "" if group == "typed" else row["view"].split("_")[0]
            mode = "previous" if face else "previous_text"
            for q, actual in enumerate(row["events"]):
                done = actual["stop"] == "complete"
                out = actual["answer"]["text"] if done else None
                boxes = (
                    actual["boxes"]
                    if done and face and actual["word"] is None
                    else None
                )
                add(mode, i, face, q, "answer" if done else "failed", out, boxes)
    raw = {
        (a["mode"], a["i"], a["face"]): a["fields"]
        for a in s.rows(cap, capture.SOURCES)
    }
    for row in s.rows(ans, write.ANSWERS):
        i, face, q, mode = row["i"], row["face"], row["ask"], row["mode"]
        name = "strokes" if mode == "other" else mode
        src = (i + 1) % 128 if mode == "other" else i
        page = raw[name, src, face]["p"]
        assert page["packet"] == row["p"] and src == row["src"]
        assert raw[name, i, face]["q" + str(q)]["packet"] == row["q"]
        reply = row["answer"]
        state = row["missing"] if reply is None else reply["status"]
        assert state and not (reply and row["missing"])
        text = boxes = None
        if state == "answer":
            lo, hi = reply["interval"]
            assert 0 <= lo < hi <= page["size"]
            boxes = page["cuts"][lo:hi] if page["cuts"] else None
            text = reply["text"]
        add(mode, i, face, q, state, text, boxes)
    assert len(results) == 2560
    return results


def verify_counts(rows):
    n = len(rows)
    assert n and n % 2 == 0
    listed = {(i, f, q) for _, i, f, q in rows}
    assert len(listed) == n and {(i, f, 1 - q) for i, f, q in listed} == listed
    keys = list(rows)

    def total(k):
        return sum(t[k] for t in rows.values())

    def joint(k):
        return sum(
            rows[m, i, f, 0][k] * rows[m, i, f, 1][k] for m, i, f, q in keys if q == 0
        )

    side = Counter(q for key in keys if rows[key]["exact"] for q in (key[3],))
    spots = keys[0][0] in PLACED
    return dict(
        n=n,
        views=n // 2,
        first=side[0],
        second=side[1],
        both=joint("exact"),
        answered=total("delivered"),
        exact=total("exact"),
        declined=sum(t["status"] == "declined" for t in rows.values()),
        both_located=joint("placed") if spots else None,
        located=total("placed") if spots else None,
        f1=fsum(t["f1"] for t in rows.values()) / n,
    )


def multiplicities(n):
    gen = np.random.Generator(np.random.PCG64(30270510))
    return np.array(
        [np.bincount(x, minlength=n) for x in gen.integers(n, size=(10000, n))]
    )


def compare(shifts, weights):
    m = shifts.mean(axis=1)
    ordered = np.sort((weights @ m) / len(m))
    lo, hi = [
        ordered[k] + p * (ordered[k + 1] - ordered[k])
        for k, p in ((249, 0.975), (9749, 0.025))
    ]
    return dict(
        gain=int((shifts > 0).sum()),
        loss=int((shifts < 0).sum()),
        point=float(m.mean()),
        low=float(lo),
        high=float(hi),
    )


def review(data, score):
    assert set(score["method"]) == NAMES
    for method in sorted(NAMES):
        sub = {k: v for k, v in data.items() if k[0] == method}
        signatures = sorted({k[2] for k in sub})
        assert (
            signatures == [""]
            if method in TYPED
            else len(signatures) == 2 and "" not in signatures
        )
        records = score["method"][method]
        assert set(records["views"]) == set(signatures) - {""}
        for face in [""] + [f for f in signatures if f]:
            x = verify_counts(
                {k: r for k, r in sub.items() if not face or k[2] == face}
            )
            given = records["views"][face] if face else records["all"]
            assert x.keys() == given.keys()
            for k, v in x.items():
                assert (
                    isclose(v, given[k], abs_tol=1e-13) if k == "f1" else v == given[k]
                )
    weights = multiplicities(128)
    drift = 0.0
    differences = {}
    for a, b in (
        ("typed", "previous_text"),
        ("rows", "typed"),
        *(("strokes", m) for m in ("typed", "previous", "other", "rows")),
    ):
        name = a + "_vs_" + b
        keys = sorted(k for k in data if k[0] == a)
        for field in ("exact", "placed", "delivered", "f1"):
            if field == "placed" and b not in PLACED:
                continue
            difference = np.array(
                [
                    data[k][field] - data[b, i, "" if b in TYPED else f, q][field]
                    for k in keys
                    for _, i, f, q in (k,)
                ],
                dtype=np.float64,
            ).reshape(128, -1)
            row = compare(difference, weights)
            differences[name, field] = row
            saved = score["paired"][name][field]
            assert row.keys() == saved.keys()
            drift = max(drift, *(abs(saved[k] - v) for k, v in row.items()))
    assert (
        drift < 1e-12
        and len(differences) == sum(map(len, score["paired"].values())) == 20
    )
    win = {
        m: all(
            differences["strokes_vs_" + m, k]["low"] > 0 for k in ("exact", "placed")
        )
        for m in ("previous", "rows")
    }
    source = differences["strokes_vs_other", "exact"]["low"] > 0
    assert score["decision"] == dict(
        answers=win["previous"],
        images=win["rows"],
        source=source,
        qualified=source and win["previous"],
    )
    return len(differences), float(drift)


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "check.py",
        s.R / "grade.py",
        before.R / "check.py",
        "research/two_sided_ink/check.py",
        "tests/test_unified_recount.py",
        c.check(s.path("result"), pin),
    )
    doc = s.read("result", pin)
    release = s.read("reopen", doc["reopen"])
    assert (
        release["answers_checked"]["sealed"] + release["sections"].get("missing", 0)
        == 1792
    )
    data = recount(release)
    remaining = data.copy()
    for row in s.rows(doc, grade.SUMMARY):
        key = row["mode"], row["i"], row["face"], row["ask"]
        actual = remaining.pop(key)
        for k, u in actual.items():
            assert isclose(row[k], u, abs_tol=1e-13) if k == "f1" else row[k] == u
    assert not remaining
    assert doc["seed"] == 30270510 and doc["draws"] == 10000
    number, drift = review(data, doc)
    s.finish(
        "check",
        t,
        b,
        result=pin,
        questions=len(data),
        intervals=number,
        max_error=drift,
        eligible=doc["decision"]["qualified"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
