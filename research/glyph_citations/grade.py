"""Read the privately sealed targets after the reviews. Counts always include unopened books."""

from collections import Counter
import sys
import numpy as np
from radial.stream_shelf import normalized
from research.visual_dialogue import common as c
from . import study as s, seal, mask, review

SEED = 1200491
DRAWS = 10000
POOLS = ("sign", "word")


def receipt(reference, expected, cell):
    if cell is None:
        return dict(
            available=False,
            page=False,
            exact=False,
            indices=False,
            wording=False,
            whole=False,
            stop="absent",
            valid=False,
            two=False,
            unordered=False,
            malformed=False,
            letters=0,
        )
    a = cell["answer"]["record"]
    parts = a["parts"]
    marks = [x["mark"] for x in parts if "mark" in x]
    sites = [j for _, j in cell["sites"]]
    assert [cell["input"]["slots"][j - 1] for j in sites] == marks
    text = [p["text"] for p in parts if "text" in p]
    letters = sum(ch.isalpha() for w in text if w for ch in w)
    valid = all(w is not None for w in text)
    wording = valid and letters >= 8
    natural = a["stop"] in c.STOP
    assert a["valid"] == (natural and valid)
    page = cell["input"] == reference
    indices = sites == [reference["slots"].index(h) + 1 for h in expected]
    exact = marks == expected
    if page:
        assert indices == exact
    return dict(
        available=True,
        page=page,
        exact=exact,
        indices=indices,
        wording=wording,
        whole=page and exact and natural and wording,
        stop=a["stop"],
        valid=valid,
        two=len(marks) == 2,
        unordered=sorted(marks) == sorted(expected),
        malformed=not valid,
        letters=letters,
    )


def compare(a, b):
    delta = np.array(a, dtype=np.int64) - np.array(b, dtype=np.int64)
    assert delta.ndim == 1 and 0 < len(delta) <= 32
    gen = np.random.Generator(np.random.PCG64(SEED))
    sims = delta[gen.integers(len(a), size=(DRAWS, len(a)))].mean(1)
    lo, hi = np.quantile(sims, [0.025, 0.975])
    return dict(
        n=len(a),
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        mean=float(delta.mean()),
        lower=float(lo),
        upper=float(hi),
    )


def headings(sources, answers, targets, keys, votes):
    for row, out, truth in zip(sources, answers, targets, strict=True):
        assert row["rank"] == out["rank"] == truth["rank"]
        turns = []
        for i, t in enumerate(out["turns"]):
            expected = truth["marks"][:: 1 if i == 0 else -1]
            head = t["title"]["record"]
            entry = dict(
                title_valid=head["valid"],
                title_stop=head["stop"],
                spelling=head["valid"] and head["text"] == row["title"],
                lookup_spelling=head["valid"]
                and normalized(head["text"]) == normalized(row["title"]),
                opened=t["status"] == "opened",
                page=t["shared"],
                status=t["status"],
                methods={},
            )
            for m in s.MODES:
                views = t["methods"][m]
                grades = {
                    v: receipt(
                        row["moved" if v == "moved" else "supplied"], expected, views[v]
                    )
                    for v in s.VIEWS
                }
                a = grades["actual"]
                assert a["page"] == t["shared"] and a["available"] == entry["opened"]
                if row["index"] < 8:
                    a["card"] = keys[row["rank"], i, m]
                    a["meaning"] = votes[a["card"]]["grade"]
                    a["joint"] = a["meaning"] == "whole" and a["whole"]
                entry["methods"][m] = grades
            turns.append(entry)
        yield dict(rank=row["rank"], index=row["index"], pool=row["pool"], turns=turns)


def aggregate(rows):
    stats = {}
    for pool in POOLS:
        a = [r for r in rows if r["pool"] == pool]
        assert (
            sorted(q["index"] for q in a) == list(range(len(a))) and 16 <= len(a) <= 32
        )
        t = [turn for r in a for turn in r["turns"]]
        head = {
            x: sum(r[x] for r in t)
            for x in ("title_valid", "spelling", "lookup_spelling", "opened", "page")
        }
        head.update(
            stops=Counter(q["title_stop"] for q in t),
            statuses=Counter(q["status"] for q in t),
            both=sum(all(g["page"] for g in row["turns"]) for row in a),
        )
        methods = {}
        vectors = {}
        for m in s.MODES:
            info = {}
            for view in s.VIEWS:
                cases = [turn["methods"][m][view] for turn in t]
                whole = [
                    all(q["methods"][m][view]["whole"] for q in r["turns"]) for r in a
                ]
                vectors[m, view] = whole
                metrics = {
                    k: sum(q[k] for q in cases)
                    for k in (
                        "available",
                        "page",
                        "indices",
                        "exact",
                        "wording",
                        "whole",
                        "valid",
                        "malformed",
                        "two",
                        "unordered",
                    )
                }
                info[view] = metrics | dict(
                    n=len(t),
                    stops=Counter(q["stop"] for q in cases),
                    both=sum(whole),
                    en=sum(q["whole"] for q in cases[::2]),
                    zh=sum(q["whole"] for q in cases[1::2]),
                )
            primary = vectors[m, "actual"]
            kept = sum(
                p and q for p, q in zip(primary, vectors[m, "moved"], strict=True)
            )
            n = sum(primary)
            info["retention"] = dict(
                n=n,
                retained=kept,
                half=2 * n >= len(a),
                majority=2 * kept > n,
                passes=2 * n >= len(a) and 2 * kept > n,
            )
            marked = [
                [q["methods"][m]["actual"] for q in row["turns"]]
                for row in a
                if row["index"] < 8
            ]
            assert len(marked) == 8
            info["review"] = dict(
                n=16,
                counts=Counter(q["meaning"] for p in marked for q in p),
                both=sum(all(q["meaning"] == "whole" for q in p) for p in marked),
                joint=sum(q["joint"] for p in marked for q in p),
                both_joint=sum(all(q["joint"] for q in p) for p in marked),
            )
            methods[m] = info
        paired = {
            v: compare(vectors["ink", v], vectors["original", v]) for v in s.VIEWS
        }
        stats[pool] = dict(entries=len(a), titles=head, paired=paired, methods=methods)
    decisions = dict(
        improvement=all(stats[p]["paired"]["actual"]["lower"] > 0 for p in POOLS),
        useful={
            m: all(stats[p]["methods"][m]["retention"]["passes"] for p in POOLS)
            for m in s.MODES
        },
    )
    return stats, decisions


def main(pin):
    start = s.begin("result")
    b = s.read("review", pin)
    reservation = s.read("mask", b["mask"])
    votes = review.load(reservation, b["ballot"])
    fixed = s.read("sealed", reservation["sealed"])
    run = s.read("write", fixed["write"])
    sources, answers, parity = seal.check(run)
    keys, cards = mask.stack_cards(sources, answers, run)
    assert set(cards) == set(votes) and dict(parity) == fixed["parity"]
    data = s.read("data", run["data"])
    results = list(
        headings(
            sources,
            answers,
            c.consume(s.W / "targets.jsonl.gz", data["references"]),
            keys,
            votes,
        )
    )
    stats, decisions = aggregate(results)
    s.publish(
        "result",
        start,
        b["bindings"] | s.bind(s.path("review"), s.R / "grade.py"),
        review=pin,
        rows=c.rows(s.W / "joined.jsonl.gz", results),
        pools=stats,
        decision=decisions,
        seed=SEED,
        draws=DRAWS,
        control=parity,
    )
    print(decisions)


if __name__ == "__main__":
    main(*sys.argv[1:])
