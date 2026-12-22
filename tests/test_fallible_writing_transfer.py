from collections import Counter
from random import Random
import numpy as np
from research.fallible_writing import emit, seal, score, recount, decision


def observation(r, n, text, end):
    from research.bilingual_evidence import match

    loc = [r.random() * 6 - 8 for _ in range(n)]
    conf = [r.random() for _ in range(n)]
    m = 1.5 * np.log(np.maximum(conf, 1e-8)) + 1.35 * np.array(loc)
    opt = [r.uniform(-1, 1) for _ in range(n)]
    other = [r.uniform(-1, 1) for _ in range(n)]
    greedy = [
        dict(
            end=bool(r.getrandbits(1)),
            text=r.choice(["", "test", "TEST", "N", "new", "14"]),
        )
        for _ in opt
    ]
    bank = dict(
        arms=dict(
            combined=dict(choice=int(np.argmax(m + 16 * np.array(opt)))),
            map=dict(choice=int(m.argmax())),
        ),
        rank=dict(optical=opt, optical_exchanged=other),
        confidence=conf,
        location=loc,
        greedy=greedy,
        support=match.alphabet(text),
    )
    return bank, dict(text=text, valid=end)


def test_emission():
    rng = Random(23)
    for _ in range(90):
        b, record = observation(
            rng,
            rng.choice([1, 2, 35, 96]),
            rng.choice(["", "test", "N", "Ａ", "读书"]),
            bool(rng.getrandbits(1)),
        )
        for k in (0, 1 << 27, 1 << 60, rng.randrange(1 << 60)):
            params = {"return": k, "constant": (1 << 60) - k}
            left = emit.decide(b, record, params)
            right = seal.direct(b, record, params)
            assert left == right
            assert set(left[0]) == set(decision.ARMS)


def test_all_credits_and_bootstrap():
    rows = []
    t = Counter()
    for i in range(1, 29):
        actual = dict(answer="TEST", evidence=[0, 0, 6, 0, 6, 2, 0, 2])
        arms = {}
        for j, key in enumerate(decision.ARMS):
            w = 6 if (i + j) % 4 else 3
            revision = key == "compose" and i % 2 == 0
            arms[key] = dict(
                text="TEST" if i % 3 or revision else "rest",
                box=[0, 0, w, 2],
                glyph=str(w),
                revision=revision,
                stop="end" if revision else "stop",
                complete=True,
            )
        row = dict(rgb=str(i // 3), coverage=True, trust=0.6, arms=arms)
        row["grade"] = score.metrics.grade(row, actual)
        recount.old.original(actual, row, row, t)
        rows.append(row)
    summary = score.details(rows, score.SEED)
    checks = recount.check(rows, summary, score.SEED)
    assert checks["queries"] == 28
    assert checks["contrasts"] == len(score.PAIRS) * len(score.stats.METRICS)
    assert t["entries"] == 28 * len(decision.ARMS)
    tabs = {k: summary for k in ["all", "en", "zh"]}
    assert set(score.gates(tabs)) == {"revision", "adaptive", "visual"}
