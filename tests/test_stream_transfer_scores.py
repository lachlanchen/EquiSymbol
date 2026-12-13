from research import grade_stream_reading_transfer as grade
import numpy as np


def test_missing_and_incomplete_answer_count_as_a_miss():
    table = [dict(id="a", unit="one", lang="en", origin="mlqa", source="Sage and thyme")]
    refs = {("a", 0): ["The sage "], ("a", 1): ["thyme"]}
    records = [
        dict(id="a", number=0, task="read", arm="both", lost=0, answer=v) for v in (None, "b", "c", "d")
    ]
    value = dict(task="read", stop="eos", wire="wire", valid_utf8=True, text="The sage")
    emissions = [
        dict(value, key="b", stop="cap"),
        dict(value, key="c"),
        dict(value, key="d", text="thyme"),
    ]
    rows = list(grade.scores(records, table, emissions, refs))
    assert [r["exact"] for r in rows] == [0, 0, 1, 0]
    assert [r["f1"] for r in rows] == [0, 0, 1, 0]
    assert [r["companion"] for r in rows] == [0, 0, 0, 1]
    assert rows[0]["missing"] and rows[2]["literal"]


def test_article_is_one_trial_with_two_independent_questions():
    template = dict(
        task="read",
        lang="zh",
        eos=1,
        missing=0,
        truncated=0,
        valid=1,
        nonempty=1,
        literal=0,
        verbatim=0,
        companion=0,
        f1=0.0,
    )
    rows = [
        dict(template, unit=unit, number=num, arm=arm, exact=int(not num or arm == "field"))
        for unit in ("A", "B")
        for num in range(2)
        for arm in grade.output.READ
    ]
    report = grade.tabulate(rows, "field")["read/zh"]
    assert report["arm"]["dense"]["exact"] == 2
    assert report["arm"]["dense"]["both"] == 0
    assert report["contrast"]["field_dense"] == dict(
        n=2, lower=1.0, upper=1.0, difference=1.0, gains=2, losses=0
    )


def test_translation_uses_paired_lines_even_when_one_answer_skips_eos():
    template = dict(lang="en", origin="fixed", task="translate")
    articles = [dict(template, id="a", unit="a", donor="b"), dict(template, id="b", unit="b", donor="a")]
    rows = [
        dict(id=r["id"], number=0, task="translate", arm=arm, lost=0, answer=r["id"])
        for r in articles
        for arm in grade.output.MATS
    ]
    replies = [
        dict(key=r["id"], task="translate", valid_utf8=True, wire="x", stop="cap", text=r["id"])
        for r in articles
    ]
    reference = {(r["id"], 0): [r["id"]] for r in articles}
    got = grade.tabulate(grade.scores(rows, articles, replies, reference), "mentor")
    assert got["translate/en"] == got["translate/en/fixed"]
    assert got["translate/en"]["arm"]["dense"]["chrf"] == 1
    assert got["translate/en"]["arm"]["field"]["exact"] == 0
    assert got["translate/en"]["arm"]["mentor"]["donor"] == 0


def test_a_missing_drawing_cannot_earn_exact_credit():
    article = dict(task="translate", id="a", source="魚A", lang="en", missing=[0], print="key")
    rows = list(
        grade.text_errors(
            [article], [dict(model=k, address="key", text="魚A") for k in grade.output.NAMES], "field"
        )
    )
    assert all(not r["exact"] and r["literal"] == 1 and r["missing"] == 1 for r in rows)
    assert np.isclose(grade.contrast([1, 0, -1])["difference"], 0)


def test_bit_vector_edits_and_raw_gram_counts():
    from itertools import chain, product
    from research import audit_stream_reading_transfer as verify

    forms = ["".join(s) for s in chain.from_iterable(product("人A", repeat=i) for i in range(5))]
    for x, y in product(forms, repeat=2):
        assert verify.edit(x, y) == grade.Levenshtein.distance(x, y)
        assert abs(verify.character_score(x, y) - grade.chrf(x, y)) < 1e-14
    for x, y in [("壹 b.十 1?", "壹b十 1"), ("  the  Sun.", "SUN"), ("Aa  猫 ...\ufb02", "The cat fl")]:
        assert abs(verify.character_score(x, y) - grade.chrf(x, y)) < 1e-14
        for lang in ("zh", "en"):
            exact, f = grade.read_score(x, [y], lang)
            a, b = (verify.tokens(s, lang == "en") for s in (x, y))
            assert exact == int(a == b and bool(a)) and verify.overlap(a, b) == f
    errors = []
    for n in (2, 32, 76, 96, 128):
        values = np.random.default_rng(n).uniform(-1, 1, size=n).tolist()
        verify.compare(verify.effects(values), grade.contrast(values), errors)
    assert max(errors) < 1e-14
