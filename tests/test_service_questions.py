from research.service_rows.panel import requests, transcribe, next_name


def test_same_questions_with_missing_name():
    pages = [
        dict(
            index=i,
            lang=lang,
            sha=str(i),
            rows=[
                dict(
                    name={"text": name},
                    address={"text": "5 St"},
                    phone={"text": "0234 5678"},
                )
            ],
        )
        for i, (lang, name) in enumerate(
            [
                ("en", "Park"),
                ("en", "Parkway"),
                ("en", "Port"),
                ("tc", "樂"),
                ("tc", "園"),
            ]
        )
    ]
    assert next_name(pages, 0) == ("Parkway", 1)
    assert next_name(pages, 1) == ("Port", 2)
    assert next_name(pages, 3) == ("園", 4)
    rows = requests(pages)
    assert len(rows) == 50
    for k, row in enumerate(rows):
        task = row["task"]
        assert task["question"] == rows[(k // 2) * 2]["task"]["question"]
        if row["row"] is None:
            assert row["donor"] != row["panel"] and row["view"] == "screen"
            assert row["expected"] is None
        else:
            text = transcribe(pages[row["panel"]])[0]
            a, b = row["expected"]
            assert text[a:b] == pages[row["panel"]]["rows"][0][row["role"]]["text"]


def test_typed_occurrence_not_first_matching_value():
    page = {
        "rows": [
            dict(name={"text": "A"}, address={"text": "N N"}, phone={"text": "72"})
        ]
        * 2
    }
    text, r = transcribe(page)
    assert text == "A N N 72\nA N N 72"
    assert r[1, "address"] == (11, 14)
