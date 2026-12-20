import numpy as np
from research.visual_dialogue import controls as a, grade as g


def test_resampling():
    for n in [1, 3, 19, 256]:
        z = np.random.default_rng(n).normal(size=n)
        a.match(a.ci(z), g.interval(z))


def test_spellings():
    for left in ("甲乙丙丁", "the workshop", "", "abcabcacb"):
        for right in ("甲乙 \n 丁", "workshop", " ", "abaca"):
            x, y = [a.normalized("wmt22", r) for r in (left, right)]
            assert a.translation(x, y) == g.chrf(left, right)


def test_both_pictures():
    def probe(slot, word, hit=True, other=False):
        raw = dict(stop="stop", valid=True, visible=word, text=word)
        return dict(
            case=dict(slot=slot),
            gold={str(slot)},
            out={
                ("x", a.PHOTO): dict(text=word, hit=hit, raw=raw),
                ("x", a.OTHER): dict(hit=other),
            },
        )

    cases = [probe(0, "0"), probe(1, "1")]
    assert a.assay(cases, "x")["two_inputs"] == 1
    cases[0]["gold"].add("1")
    assert not a.assay(cases, "x")["distinct_credit"]
    cases[0] = probe(0, "0", other=True)
    assert not a.assay(cases, "x")["two_inputs"]
    cases[0] = probe(0, "1", hit=False)
    q = a.assay(cases, "x")
    assert q["other_question"] == q["errors_with_same_picture"] == q["errors"] == 1
