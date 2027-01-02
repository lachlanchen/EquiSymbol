"""Score synthetic releases with two independent parsers and paired recounts."""

from fractions import Fraction
import numpy as np
import pytest

from research.written_numbers import grade as g, arithmetic as a, check


@pytest.mark.parametrize(
    "text,want",
    [
        ("0.1+0.2", Fraction(3, 10)),
        ("-3-2*4/(-2)", 1),
        ("2 * -(1,020-20)", -2000),
        ("1/0", None),
        ("1+1/(2-2)*3", None),
        ("12-3-2", 7),
        ("+.3 + 0.700", 1),
    ],
)
def test_ops(text, want):
    assert a.Expression(text).result() == check.evaluate(text) == want


@pytest.mark.parametrize(
    "msg",
    [
        "1=1|42.",
        "20-8=12|12 lb",
        "0=0 | -0,03",
        "1=3; | 3",
        "3|3",
        "f(i)=1|1",
        "3**2=9 | 9",
        "2(3)=6 | 6",
        "3=3=3| 3",
        "1+2=3|3|3",
        "0'0=0 | 0",
        "(2+3=5|5",
        "1.2.3=1|1",
        "1/2=1/2|.5",
        "0=0|+",
        "=2 | 2",
    ],
)
def test_invalid(msg):
    for parser in (a.audit, check.parse):
        with pytest.raises(ValueError):
            parser(msg, "work")


def test_local_truth_and_final_score_differ():
    for mode, msg, code, ended, exact, joint in [
        ("work", "2+2=3 | 3", "3", 1, 1, 0),
        ("work", "2+2=4 | 3", "3", 1, 1, 0),
        ("work", "2+2=4 ; 4-7=-3 | -3", "-3", 1, 1, 1),
        ("work", "2+2=4 | 4", "4", 0, 0, 0),
        ("work", "2/0=3 | 3", "3", 1, 1, 0),
        ("number", "1,024.00", "1024", 1, 1, 0),
        ("number", "1,02.00", "102", 1, 0, 0),
        ("number", "88 apples and 4", "4", 1, 0, 0),
    ]:
        ans = dict(text=msg, stop="eos" if ended else "limit")
        result = a.grade(ans, mode, code)
        assert result == check.audit(dict(answers={mode: ans}), mode, Fraction(code))
        assert (result["exact"], result["joint"]) == (exact, joint)
    for missing in (None, dict(text="", stop="eos")):
        v = a.grade(missing, "number", "0")
        assert not v["exact"] and v["empty"] + v["absent"] == 1
        assert a.visible("3,400 4 5", "3400 5 4", "40") == dict(
            quantities=3, visible=1, same=0, unseen=1
        )
    assert (
        list(a.printed("₺２ 3-12, 4.32, -.8"))
        == check.numerals("₺２ 3-12, 4.32, -.8")
        == [2, 3, 12, Fraction(108, 25), Fraction(-4, 5)]
    )


def test_full_paired_synthetic_census():
    rng = np.random.default_rng(2)
    mem = {}
    labels = {}
    doc = {"report": {}}
    for code, (n, m) in g.sources.SIZES.items():
        rows = []
        labels[code] = {(i, j): j if i % 5 else 0 for i in range(n) for j in range(m)}
        for arm in g.ARMS:
            for view in g.VIEWS:
                draws = rng.integers(5, size=(n, m))
                records = mem[code, arm, view] = {}
                for i in range(n):
                    for j in range(m):
                        ok = int(draws[i, j] < (4 if arm == "trained_work" else 1))
                        records[i, j] = ok
                        rows.append(
                            dict(
                                arm=arm,
                                view=view,
                                group=i,
                                instance=j,
                                target=str(labels[code][i, j]),
                                source=dict(unseen=0, visible=0, same=1),
                                trial=dict(exact=ok, requests=1),
                                fallback=0,
                            )
                        )
        doc["report"][code] = g.collective(rows, n, m)
        with pytest.raises(AssertionError):
            g.collective(rows[:-1], n, m)
    doc["decision"] = g.decide(doc["report"], True)
    assert doc["decision"]["application"]
    assert check.repeat(doc, mem, labels, True)[0] == 102
    assert not g.decide(doc["report"], False)["application"]
    doc["report"]["symbolic"]["pairs"]["trained_work_vs_frozen_work"]["typed"][
        "low"
    ] += 0.01
    with pytest.raises(AssertionError):
        check.repeat(doc, mem, labels, True)
