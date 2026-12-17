"""Exercise the pass rule independently of measured outcomes."""

from . import grade as g


def test_repetitions_and_positions():
    rows = [dict(key="a", format="sans", clock=True) for j in range(g.q.TAKE)]
    rows.append(dict(key="b", format="sans", clock=True))
    timed = [
        dict(
            index=i,
            sweep=r,
            verified=True,
            ns=dict(first=1_000_000, second=t * 1_000_000, total=(t + 1) * 1_000_000),
        )
        for r, t in enumerate([1, 2, 90])
        for i in range(len(rows))
    ]
    x = g.times(rows, timed, ["a"], "sans")
    assert x["verified"] == 48 and x["sessions"] == 16
    assert x["first"]["ms"] == 1 and x["second"]["ms"] == 2
    assert x["total"]["median_pass_seconds"] == 0.048 and x["total"]["p95_ms"] == 91


def trial():
    u = dict(
        bindings=dict(arm="bound"),
        comparisons=dict(equivalent=1428, calls=1428),
        timed=384,
        repeat=384,
        inventory=dict(total=20_519_132),
        energy=[dict(boards=[dict(uuid="x")])],
    )
    receipts = {name: u.copy() for name in g.ACTORS}
    receipts["qwen"]["parameters"] = dict(learned=2127532032)

    def limits(x):
        return dict(interval=[x, x])

    r = g.q.r
    rates = {f"vs-qwen-bound-{v}:spelling": limits(-0.029) for v in r.VIEWS}
    macro = {f"sensitivity-{a}-{v}:exact": limits(0.01) for a in ("bound", "qwen") for v in r.VIEWS}
    stats = dict(
        macro=dict(bilingual=macro), collections={k: dict(n=128, rates=rates) for k in r.BILINGUAL}
    )

    def number(y):
        return dict(ms=y, p95_ms=y, median_pass_seconds=y)

    clock = {
        a: dict(bilingual={v: dict(first=number(t), second=number(t), total=number(t)) for v in r.VIEWS})
        for a, t in zip(g.ACTORS, [2.0, 1.3, 1.0, 110.0], strict=True)
    }
    return stats, clock, receipts


def test_size_alone_does_not_suffice():
    stats, clock, reports = trial()
    assert g.decide(stats, clock, reports)["matched_hundredfold"]
    reports["open"]["repeat"] -= 1
    assert not g.decide(stats, clock, reports)["matched_hundredfold"]
    reports["open"]["repeat"] += 1
    reports["open"]["comparisons"] = dict(equivalent=1427, calls=1428)
    assert not g.decide(stats, clock, reports)["matched_hundredfold"]


def test_required_each_style():
    stats, clock, reports = trial()
    clock["qwen"]["bilingual"]["serif"]["total"]["median_pass_seconds"] = 99.9
    result = g.decide(stats, clock, reports)
    assert result["quality"] and not result["matched_hundredfold"]
    stats, clock, reports = trial()
    stats["collections"]["zh-writing"]["rates"]["vs-qwen-bound-serif:spelling"]["interval"][0] = -0.031
    result = g.decide(stats, clock, reports)
    assert result["time_threshold"] and not result["quality"] and not result["matched_hundredfold"]
