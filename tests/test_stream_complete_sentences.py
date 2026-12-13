from types import SimpleNamespace

from research.stream_complete_sentences import opening, facts


def test_clipped():
    assert opening("A river. A bend. The original…", True) == "A river. A bend."
    assert opening("A river. A bend…", True) == "A river."
    assert opening("Visible only as a partial…", True) is None
    assert opening("Borrowed", True) is None
    assert opening("Borrowed", False) == "Borrowed"
    assert opening("A river.…", True) is None
    assert opening("Uncertain... Maybe not.", False) is None


def test_balanced():
    a = "Two parts (phon. component A, B)."
    b = " Compare cf. the mark “earlier.” in the book."
    assert opening(a + b + " More details…", True) == a + b
    assert opening("Phonetic (e.g. X or…", True) is None
    assert opening("From e.g. an earlier form. Two…", True) == "From e.g. an earlier form."
    assert opening("大川。山泉。水…", True) == "大川。山泉。"
    assert opening("The mark. 「lost", False) == "The mark."
    assert opening("Short. “lost…", True) == "Short."
    assert opening("The sign in vol. 3…", True) is None


def test_footprint():
    assert opening("山。", False, limit=5) is None
    assert opening("山。水。", False, limit=6) == "山。"
    assert opening("A river. The name is long.", False, limit=10) == "A river."
    assert opening("A river. The original", False) == "A river. The original"
    assert opening("A river. More here. A third sentence.", False) == "A river. More here."


def test_truth():
    p = SimpleNamespace(
        head="例",
        sections=[
            dict(head="漏", source="unihan", facts={"Mandarin": "wrong"}, abridged=[]),
            dict(
                head="例",
                source="unihan",
                facts={"Mandarin": "lì", "definition": "an exam…"},
                abridged=["definition"],
            ),
            dict(
                head="例",
                source="glyph-origin",
                facts={"glyph origin": "A comparison. Some more…"},
                abridged=["glyph origin"],
            ),
        ],
    )
    tone, m, origin = facts(p)
    assert m is None and tone.cite() == "lì [2]" and not tone.shortened
    assert origin.cite() == "A comparison. [3]" and origin.shortened
