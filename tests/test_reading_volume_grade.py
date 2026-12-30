"""No task text, weights or real answers enter these fixtures."""

from research.reading_volume import grade as g, verify as v


def test_references():
    for text, aliases in (
        ("Fee paid", ["paid fee", "fee"]),
        ("yes", ["", "YES"]),
        ("紫色。", ["紫", "色。"]),
        ("ｍＭ", ["MM", "Ｍ"]),
        ("?", ["?"]),
        (None, [""]),
        ("Please write twice twice", ["Twice", "twice twice"]),
    ):
        for lang in ("en", "zh"):
            accept = [g.units(a, lang) for a in aliases if g.units(a, lang)]
            assert g.values(accept, text, lang) == v.marks(text, aliases, lang)
    assert not g.locate(g.sequence(["y", None, "s"], "en"), [("y", "s")])
    assert g.locate(g.sequence(["y", "-", "s"], "en"), [("y", "s")])
    for t, lang, key in (("violet", "en", ("violet",)), ("深藍", "zh", ("深", "藍"))):
        cut = [dict(first=0, last=1), dict(first=1, last=len(t))]
        found = g.original(dict(body=t, language=lang), cut, [key])
        assert found == dict(whole=True, crosses=True, on_original=[])


def example(a):
    return dict(
        exact=a == 1,
        f1=a,
        delivered=True,
        quoted=True,
        bank=False,
        unknown=False,
        probability=0.5,
        found=True,
        on_selected=True,
        on_winner=True,
        rank=1,
        at=0,
        windows=45,
        category="exact" if a == 1 else "different_interval",
    )


def group(i, n):
    rows = []
    for j in range(n):
        record = {k: example((i * j + p + i) % 3 / 2) for p, k in enumerate(g.ACTIONS)}
        rows.append(
            dict(
                answers=record,
                available=True,
                whole=True,
                crosses=False,
                on_original=[0],
                evidence=[0],
            )
        )
    return dict(rows=rows, clean=True)


def test_document_weights():
    roster = {
        "en": [group(3, 1), group(4, 9)],
        "zh": [group(7, 1), group(2, 3), group(1, 1)],
    }
    report = dict(
        summary={lang: g.descriptor(v) for lang, v in roster.items()},
        paired=g.contrasts(roster),
    )
    assert (
        report["summary"]["en"]["modes"]["sweep"]["raw"]["f1"]
        != report["summary"]["en"]["modes"]["sweep"]["articles"]["f1"]
    )
    assert set(v.test_tables(roster, report)) == {"en", "zh"}
    assert v.delta < 1.0e-10


def test_no_answer_keeps_every_denominator():
    response = {"stop": "unavailable"}
    out = {"answers": {"sweep": response}, "report": {"reason": "unavailable"}}
    flag = g.score(out, [1], dict(terms=[("yes",)], pages=[1]), "exchange", "en")
    assert flag["found"] and not flag["f1"] and not flag["delivered"]
    assert flag["windows"] == 0 and not flag["on_selected"] and flag["rank"] is None
