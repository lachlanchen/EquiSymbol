"""Joint comparison. Only this step opens benchmark answer fields."""

import sys
from . import analysis as a, retention as t, closure
from .free import p, c, E, C, W, loss


def decision(summary, retained):
    main = [summary["collections"][k]["all"] for k in ("book", "math")]
    passes = {
        k: all(m["paired"][k]["ci95"][0] > 0 for m in main)
        for k in ("regular-predict", "fork-predict", "fork-regular")
    }
    eligible = [
        arm
        for arm in loss.MODES
        if passes[arm + "-predict"] and retained[arm]["passed"]
    ]
    levels = {
        arm: min(x["joint"][arm]["exact"] / x["n"] for x in main) for arm in loss.MODES
    }
    choice = max(eligible, key=lambda arm: levels[arm]) if eligible else "predict"
    return dict(
        primary=passes,
        added_effect=passes["fork-predict"] and passes["fork-regular"],
        eligible=eligible,
        worst_rate=levels,
        choice=choice,
    )


def score(pin, ordinary, pages):
    tick = c.start()
    meta = closure.closed(pin)
    result = E / "result.json"
    if result.exists():
        raise FileExistsError(result)
    bindings = {
        **c.pins([C / n for n in ("analysis.py", "retention.py", "score.py")]),
        str(E / "freeze.json"): pin,
        str(p.v.E / "result.json"): ordinary,
        str(c.E / "result.json"): pages,
    }
    c.verify(bindings)
    rows = list(a.join(meta))
    assert len(rows) == 1520 and len({x["id"] for x in rows}) == 1520
    summary = a.summarize_all(rows)
    retention, general, reading = t.compare(meta, ordinary, pages)
    verdict = decision(summary, retention["checks"])
    c.verify(bindings)
    assert closure.closed(pin) == meta
    ledgers = {}
    for name, values in [
        ("questions", rows),
        ("everyday", general),
        ("pages", reading),
    ]:
        path = W / "scores" / (name + ".jsonl.gz")
        h = c.rows(path, values)
        assert values == list(c.consume(path, h))
        ledgers[name] = h
    data = dict(
        freeze=pin,
        bindings=bindings,
        primary=summary,
        retention=retention,
        decision=verdict,
        seed=p.s.SEED,
        repeats=a.REPEATS,
        ledgers=ledgers,
        cost=c.cost(tick),
    )
    print("decision", c.save(result, data), verdict, flush=True)


if __name__ == "__main__":
    score(*sys.argv[1:])
