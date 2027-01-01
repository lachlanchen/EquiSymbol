from research.ink_translation.locate import Index, Word, read_words, expand, crosses


def word(i, text, x, line=1):
    return Word(i, (1, line), text, (x, line * 20, x + 10, line * 20 + 12))


def test_complete_whole_line_or_single_word():
    passage = Index(
        [word(0, "york", 12), word(1, "station", 33), word(2, "museum", 15, 2)],
        (60, 60),
    )
    kind, r = passage.locate("York Station!")
    assert kind == "enclosed" and r["whole"] and r["box"] == (7, 15, 48, 37)
    assert passage.locate("Station")[1]["box"] == (30, 17, 46, 35)
    assert passage.locate("at station") == ("absent", None)
    assert passage.locate("York Stat") == ("partial", None)
    assert passage.locate("Station Museum") == ("adjacent", None)
    assert passage.locate("YORK station — museum")[1]["lines"] == 2


def test_source_uniqueness_and_disjoint_geometry():
    page = Index([word(0, "oak", 1), word(1, "oak", 20)], (34, 60))
    assert page.locate("Oak") == ("ambiguous", None)
    assert page.locate("oak oak")[1]["box"] == (0, 15, 34, 37)
    assert not crosses((0, 1, 5, 7), (5, 0, 13, 10))
    assert expand((0, 1, 5, 7), 5, (6, 8)) == (0, 0, 6, 8)


def test_scaling_word_and_order():
    rows = b"heading\n5\t1\t2\t3\t4\t1\t15\t8\t8\t16\t87\tWORDS.\n5\t1\t2\t3\t4\t2\t29\t8\t12\t16\t87\t?\n"
    assert read_words(rows) == [Word(0, (1, 2, 3, 4), "words", (7, 4, 12, 12))]
