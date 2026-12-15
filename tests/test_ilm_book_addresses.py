from research.ilm_book_addresses import rows, select


def visible(text, x, font="Times-Roman", color=0, y=31):
    return dict(
        lines=[
            dict(
                dir=[1, 0],
                spans=[
                    dict(
                        font=font,
                        color=color,
                        chars=[
                            dict(c=a, bbox=(x + i, y - 4, x + i + 1, y + 2), origin=(x + i, y))
                            for i, a in enumerate(text)
                        ],
                    )
                ],
            )
        ]
    )


def test_physical_baseline():
    left = visible("word", 20, "Helvetica-Bold")
    right = visible("exam", 140, "Helvetica-Bold")
    hidden = visible("word", 20, "Courier", 0xFFFFFF)
    cue = visible(" [14] ", 25)
    raw = list(rows([left, hidden, right, cue, visible(" [OE]", 145)], 200))
    assert [(r["head"], r["date"]) for r in raw] == [("word", "[14]"), ("exam", "[OE]")]
    assert not list(rows([left, visible("1", 24), cue], 200))
    assert not list(rows([left, visible("[22]", 25, y=39)], 200))
    assert not list(rows([visible("ab le", 20, "Helvetica-Bold"), cue], 200))
    assert not list(rows([left, hidden, visible(" [word]", 25)], 200))


def test_unique_and_donor():
    pages = [
        dict(entries=[dict(head=w, id=k * 8 + i) for i, w in enumerate(words)])
        for k, words in enumerate([("ao", "bo", "co"), ("ao", "fo")])
    ]
    select(pages)
    assert [v["next"] for p in pages for v in p["entries"]] == [2, 1, None]
