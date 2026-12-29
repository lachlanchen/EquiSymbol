"""Score page choice, actual returns and whole short replies separately."""

from statistics import median
import sys
import unicodedata as ud

import numpy as np
from research.book_history.score import intersection

from . import study as t, questions, write, seal
from .study import c

STAGE = "result"
SCORES = "grades.gz"
EVENTS = ("page", "series", "stages", "natural", "fact", "page_fact", "joint", "strict")
TALLIED = ("joint", "fact", "page", "series", "page_fact", "strict")


def clean(text):
    return "".join(
        x
        for x in ud.normalize("NFKC", text or "").casefold()
        if not x.isspace() and not ud.category(x).startswith("P")
    )


def success(x, choices):
    return bool(
        x["valid"]
        and x["stop"] in {"stop", "close"}
        and clean(x["text"])
        and clean(x["text"]) in choices
    )


def drawings(record, truth):
    cells = record["source"]["items"] if record else []
    boxes = truth["boxes"]
    hits = [intersection(u["box"], v) for u, v in zip(cells, boxes)]
    ok = len(cells) == len(boxes) > 0 and all(u >= 0.5 for u in hits)
    labels = ok and [u["label"] for u in cells] == truth["labels"]
    return ok, labels, hits


def mark(obs, ref, src):
    answer = {clean(a) for a in ref["answers"]}
    assert "" not in answer
    out = {}
    for k, n in obs["addresses"].items():
        p = obs["actual"].get(str(n))
        has = p is not None
        assert has == (n is not None)
        right = n == src["page"]
        series, stages, ious = (
            drawings(p["plate"], ref) if right else (False, False, [])
        )
        reply = p["written"]["answer"] if has and k != "named" else None
        fact = bool(reply and success(reply, answer))
        natural = bool(reply and reply["valid"] and reply["stop"] in ("stop", "close"))
        out[k] = dict(
            returned=has,
            sheet=n,
            page=right,
            series=series,
            stages=stages,
            matches=ious,
            natural=natural,
            fact=fact,
            page_fact=right and fact,
            joint=series and fact,
            strict=stages and fact,
        )
    changed = {
        method: obs["queries"]["changed"][method] == src["page"] for method in t.RANK
    }
    return dict(
        ordinal=obs["i"],
        book=obs["edition"],
        language=src["language"],
        routes=out,
        changed=changed,
    )


def count(rows):
    counts = {}
    for k in t.PRETTY:
        counts[k] = {
            m: sum(int(row["routes"][k][m]) for row in rows)
            for m in ("returned", *EVENTS)
            if k != "named" or m in ("returned", "page", "series", "stages")
        }
        if k in t.RANK:
            counts[k]["changed_page"] = sum(row["changed"][k] for row in rows)
    return dict(n=len(rows), routes=counts)


def groups(rows):
    answer = {"all": count(rows)}
    for key in ("language", "book"):
        for k in sorted(set(x[key] for x in rows)):
            answer[k] = count([x for x in rows if x[key] == k])
    return answer


def sample(rows):
    assert len(rows) == 48 and [r["book"] for r in rows] == [
        k for k in t.BOOKS for _ in range(24)
    ]
    rng = np.random.Generator(np.random.PCG64(t.SEED))
    draw = np.hstack(
        [rng.integers(0, 24, (10000, 24)), rng.integers(24, 48, (10000, 24))]
    )
    return draw


def paired(rows, draw, first, other, event):
    delta = np.array(
        [int(x["routes"][first][event]) - int(x["routes"][other][event]) for x in rows]
    )
    low, high = np.percentile(delta[draw].mean(axis=1), [2.5, 97.5])
    return dict(
        event=event,
        first=first,
        other=other,
        n=len(rows),
        gain=int((delta == 1).sum()),
        loss=int((delta == -1).sum()),
        effect=float(delta.mean()),
        ci=[float(low), float(high)],
    )


def numbers(rows):
    draw = sample(rows)
    contrasts = {}
    for ref in t.ARMS:
        if ref != "joint":
            contrasts[ref] = {m: paired(rows, draw, "joint", ref, m) for m in TALLIED}
    contrasts["reading"] = {"fact": paired(rows, draw, "given", "exchanged", "fact")}
    cohorts = groups(rows)
    n = len(rows)
    a = cohorts["all"]["routes"]
    promotes = a["joint"]["joint"] > n // 2 and all(
        contrasts[h]["joint"]["ci"][0] > 0 for h in ("heading", "context")
    )
    decision = dict(
        enable_joint=promotes,
        above_picture=contrasts["pictured"]["joint"]["ci"][0] > 0,
        given_uses_page=contrasts["reading"]["fact"]["ci"][0] > 0,
        majority=[k for k in t.ARMS if 2 * a[k]["joint"] > n],
    )
    return dict(cohorts=cohorts, contrasts=contrasts, decision=decision)


def times(ledger):
    times = {}
    for k in t.PRETTY:
        values = []
        for r in ledger:
            clk = r["queries"]["standard"]["clock"]
            timer = dict(
                joint=clk["heading"] + clk["context"] + clk["merge"],
                pictured=clk["picture_extra"],
                context=clk["context"],
                heading=clk["heading"],
                named=r["named"]["seconds"],
            )
            p = r["actual"].get(str(r["addresses"][k]))
            values.append(
                timer.get(k, 0)
                + (p["camera_s"] + (0 if k == "named" else p["wide_s"]) if p else 0)
            )
        times[k] = dict(
            total=sum(values),
            median=median(values),
            p95=float(np.percentile(values, 95)),
        )
    return times


def main(pin):
    tick, binding = t.begin(
        STAGE, t.R / "grade.py", t.path(seal.STAGE), "research/book_history/score.py"
    )
    closed = t.read(seal.STAGE, pin)
    assert closed["verified"] and closed["totals"]["queries"] == 48
    w = t.read(write.STAGE, closed["write"])
    ledger, q, roster = seal.archive(w)
    refs = c.read(t.file(q, "review.json"), questions.KEY)
    scores = []
    for x, r, s in zip(ledger, refs, roster, strict=True):
        assert x["i"] == r["ordinal"] == s["ordinal"] and s["png"] == r["png"]
        scores.append(mark(x, r, s))
    t.publish(
        STAGE,
        tick,
        binding,
        seal=pin,
        files={SCORES: c.rows(t.W / SCORES, scores)},
        times=times(ledger),
        **numbers(scores),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
