"""Check the joint decision on contrived ties, clipping, control failure and credit."""

from research.return_original import score, recount


def sample(i, lang, free=True):
    arms = {
        k: dict(
            box=[0, 0, 20 if k == "original" else 2, 10],
            glyph=k,
            text="NEW",
            stop="stop" if free else "limit",
            complete=free,
        )
        for k in score.ARM
    }
    case = dict(rgb=str(i), ordinal=i, language=lang, arms=arms)
    truth = dict(evidence=[0, 0, 20, 0, 20, 10, 0, 10], answer="new")
    case["grade"] = score.metrics.grade(case, truth)
    return case


def test_grading():
    data = [sample(i, lang) for i in range(6) for lang in ("en", "zh")]
    tables = {k: score.table(data, k, seed) for k, seed in score.SEEDS.items()}
    assert all(
        a["totals"]["original"]["counts"]["joint"] == a["n"] for a in tables.values()
    )
    check = score.gates(tables)
    assert check["recommend"] and check["learned"] and check["resolution"]
    assert check == recount.decisions(tables)
    table = tables["zh"]
    result = recount.census.effects(
        [q for q in data if q["language"] == "zh"], table, None, table["seed"]
    )
    assert result["contrasts"] == 32
    table["contrasts"]["original/exchanged"]["joint"]["low"] = 0.0
    assert score.gates(tables) == recount.decisions(tables)
    assert not score.gates(tables)["recommend"]
    table["contrasts"]["original/exchanged"]["joint"]["low"] = 1.0
    tables["all"]["totals"]["original"]["mean"]["clc"] = 0.0
    tables["all"]["totals"]["initial"]["mean"]["clc"] = 0.5
    assert not score.gates(tables)["recommend"]
    assert not sample(0, "zh", False)["grade"]["original"]["joint"]
