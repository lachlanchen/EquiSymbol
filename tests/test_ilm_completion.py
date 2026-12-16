from itertools import product

from research.glyph_law.completion.bound import ceiling, normalize, profile
from research.glyph_law.completion.independent import verify
from research.recount_ilm_external import similarity


def vocabulary(n):
    for i in range(n + 1):
        yield from map("".join, product("xy", repeat=i))


def test_all_suffixes():
    count = 0
    for prefix in vocabulary(4):
        for target in vocabulary(3):
            cap = ceiling(prefix, target)
            verify(prefix, target, cap)
            assert abs(cap.immediate - similarity(prefix, target)) < 1e-14
            orders = [profile(prefix, target, k) for k in range(1, len(target) + 1)]
            for suffix in vocabulary(4):
                score = similarity(prefix + suffix, target)
                attack = sum(o.ceiling(len(suffix)) for o in orders) / max(len(orders), 1)
                assert score <= attack + 1e-14 and attack <= cap.upper + 1e-14
                count += 1
    assert count == 14415


def test_repeated_and_incompatible():
    # No "x*" reference bigram remains at the join.
    x = ceiling("xx", "yx")
    assert x.crossing and x.upper < x.loose
    for a, b in [("x", "x"), ("xx", "xxxxx"), ("y", "yx"), ("", "abc"), (" a ", "A b"), ("Ж", "Жш")]:
        c = ceiling(a, b)
        assert c.upper == c.loose == 1
        verify(a, b, c)
    assert ceiling("xxxx", "x").upper == 5 / 8
    assert ceiling("", "").upper == 0


def test_boundary_effects_and_case():
    for p, r in [
        ("水 白", "水白"),
        ("aaaab", "bbbbaaa"),
        ("faiR \n", "fair"),
        ("aBcD", "acbdefg"),
        ("Straße\t", " Strasse in ﻻnd"),
        ("长城被称为", "万里长城"),
        (" \\u0301", "ß \n ß"),
        ("Σ", "ς"),
    ]:
        p = p.replace("\\u0301", "\u0301")
        result = ceiling(p, r)
        verify(p, r, result)
        for tail in ("   ", "\nΑ", r, r.swapcase(), "口", "s", "\u0301", "ß"):
            assert normalize(p + tail).startswith(normalize(p))
            assert similarity(p + tail, r) <= result.upper + 1e-14


def test_tail():
    for k in range(1, 7):
        o = profile("a aaaaaXZZX", "abbbbaa b", k)
        assert len(o.losses) == k
        assert o.losses == tuple(sorted(o.losses))
        for n in range(o.horizon, o.horizon + 101):
            assert o.ceiling(n + 1) < o.ceiling(n)


def test_endpoints_and_margins():
    from research.glyph_law.completion import study as a
    import numpy as np
    import pytest

    roster = []
    gold = []
    for corpus in ("opus", "flores"):
        for j, t in enumerate(["book", "leaf", "tree", "ink"]):
            for language in ("en", "zh"):
                uid = corpus + language + str(j)
                label = dict(id=uid, direction=language, corpus=corpus, key=corpus + str(j))
                gold.append(dict(**label, answer=t))
                rival = ["leaf", "tree", "ink", "book"][j]
                outputs = {}
                for k in ("address", "repeat", "dense", "shared", "assistant", "shared_before"):
                    group = 3 - j if k == "assistant" else j
                    mode = ("eos", "eos", "cap", "control")[group]
                    text = t if mode == "eos" else t[:2]
                    answer = dict(id=uid, stop=mode, valid=mode != "control", text=text, lost=0)
                    outputs[k] = dict(answer=answer, grades=a.check.check_truth(answer, t, rival))
                roster.append(dict(**label, donor=corpus + language + str((j + 1) % 4), outputs=outputs))
    assert a.grade_audit(roster, gold, 4)["shared"] == 16
    summary = a.estimate(roster, gold, "base", ["shared"], 4, draws=600)["shared"]
    for name in a.GROUPS + ("macro",):
        s = summary[name]
        v = s["estimates"]
        assert v["strict"]["mean"] == 0.5 and v["upper"]["mean"] == 0.75
        assert v["assistant/upper"]["mean"] == 0.25
        assert v["assistant/only_new"]["mean"] == 0.5 and v["assistant/only_old"]["mean"] == -0.5
        assert v["assistant/neither"]["mean"] == v["assistant/both"]["mean"] == 0
    rng = np.random.Generator(np.random.PCG64(a.SEED))
    x = np.array([1, 1, 0, -1])
    draws = sum(x[rng.integers(4, size=(600, 4))].mean(axis=1) for _ in range(2)) / 2
    assert np.allclose(
        np.quantile(draws, [0.025, 0.975]), [v["assistant/upper"][k] for k in ("lo", "hi")]
    )
    r = a.estimate(roster, gold, "long", ["shared"], 4, draws=25)["shared"]["macro"]
    assert r["all_applicable"] and r["counts"]["length/preserved"] == 16
    with pytest.raises(AssertionError):
        roster[2]["donor"] = "oops"
        a.grade_audit(roster, gold, 4)


def test_extended_readback_and_routes():
    from research.glyph_law.completion import study as a

    def record(text, stop):
        ans = dict(id="r", text=text, valid=True, lost=0, stop=stop)
        return dict(answer=ans, grades=a.check.check_truth(ans, "leaf", "ink"))

    old = record("le", "cap")
    good = a.extended(old, record("leaf", "eos"), "leaf")
    assert good["after"] == good["upper"] == 1
    assert good["applicable"] and good["preserved"]
    assert not a.extended(old, record("seal", "eos"), "leaf")["applicable"]
    for k in a.SIZES:
        p, ledger, module, reader, names = a.paths(k)
        assert p.name == "result.json" and ledger.name.endswith(".gz") and names
        assert a.comparisons(k, names[-1])
        if k != "long":
            assert callable(reader)
