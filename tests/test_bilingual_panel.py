import pytest
from research.bilingual_desk import panel, grade, check, study as s


def test_exchange():
    groups = ("a", "b", "b", "a", "c", "d", "e")
    cases = [dict(group=k, language=int(k > "c"), images={"clean": k}) for k in groups]
    assert panel.exchange(cases) == [1, 4, 4, 1, 0, 6, 5]
    with pytest.raises(ValueError):
        panel.exchange(cases[:1])
    with pytest.raises(ValueError):
        panel.exchange([cases[0], {**cases[1], "images": {"clean": "a"}}])


def test_recount():
    rows = []
    for lang, n in s.LANG.items():
        for group in range(n):
            for k in s.VIEWS:
                for yes in [True, False]:
                    ok = group != 0
                    rows.append(
                        dict(
                            language=lang,
                            group=group,
                            mode=k,
                            positive=yes,
                            usable=ok,
                            success=ok
                            and (
                                not yes
                                or (
                                    k != "moved" and (k == "pictured" or group % 7 != 0)
                                )
                            ),
                            action="quote" if yes else "decline",
                            seconds=1.0,
                            earlier={"action": 1, "visible": 1},
                        )
                    )
    result = grade.score(rows)
    for lang, n in s.LANG.items():
        table = {k: {} for k in range(n)}
        for r in rows:
            if r["language"] == lang:
                table[r["group"]][r["mode"], r["positive"]] = (
                    r["usable"],
                    bool(r["success"]),
                )
        assert result[lang]["eligible"]
        check.independent(table, result[lang], lang)
        result[lang]["table"]["pictured"]["both"] -= 1
        with pytest.raises(AssertionError):
            check.independent(table, result[lang], lang)
