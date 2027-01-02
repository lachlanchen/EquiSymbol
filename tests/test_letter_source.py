"""Controls for camera-level withholding and answer-blind evaluation."""

from copy import deepcopy
import pytest

from equisymbol.letter_parts import alphabet as abc
from research.letter_parts import reserve as r


def test_parts_inject_and_holdout():
    assert abc.COUNT == 428 and abc.IDS[" "] == 1
    assert len(abc.BASES) == 172 and len(abc.ACCENTS) == 32
    assert len(set(zip(abc.BASE, abc.ACCENT))) == abc.COUNT - 1
    assert abc.part("É")[0] == "E" and abc.part("ế")[1] == "\u0302\u0301"
    assert abc.tidy("  e\u0302\u0301  a ") == "ế a"
    assert abc.components("aaaaáó".replace("ó", "o"))["ó"] == {"base": 1, "accent": 1}
    for symbol in abc.HELD:
        with pytest.raises(ValueError):
            abc.components(["x", symbol])


def screen(*values):
    class Guard:
        def bad_field(self, s):
            return "field" if s in values else None

    return Guard()


def test_ordered_source_breaks_at_held_and_unknown(tmp_path, monkeypatch):
    p = tmp_path / "practice"
    a, b, c = "a" * 24, "b" * 26, "c" * 25
    p.write_text("# text =" + a + "a\u0300" + b + "🦚" + c + "\n# text = " + c + "\n")
    monkeypatch.setitem(r.TEXTS, "es", 2)
    passages, counts = r.training(p, "es", screen(c))
    assert [x["text"] for x in passages] == [a, b]
    assert counts["windows"] == 4 and counts["withheld"] == counts["unsupported"] == 1
    assert counts["part_overlap"] == counts["overlap"] == 1
    with pytest.raises(ValueError):
        list(r.sentences(p, 1))


def test_title_filter_and_answer_independence():
    def article(title, p, tag):
        return dict(
            title=title,
            paragraphs=[
                dict(
                    context=p,
                    qas=[
                        dict(id=tag, question="Test", answers=[dict(text="yes")]),
                        dict(id=tag + "0", question="Test 2", answers=[]),
                    ],
                )
            ],
        )

    docs = [
        article("A", "read ó", "Q"),
        article(" a!", "again", "P"),
        article("B", "skip", "Q1"),
        article("C", "ž", "small"),
    ]

    def select(entries):
        return r.reserve(
            entries,
            "de",
            set("Testread ógianskp2"),
            (screen("skip"), screen("again", "readó")),
        )

    data, answers, meta = select(docs)
    assert meta["counts"]["titles"] == 1 and meta["counts"]["prior"] == 2
    assert meta["counts"]["continuation_in_panel"] == 1
    assert meta["counts"]["unsupported_print"] == 2
    changed = deepcopy(docs)
    for e in changed:
        for row in e["paragraphs"][0]["qas"]:
            row["answers"] = [dict(text="unseen")]
    rev, keys, totals = select(changed)
    assert rev == data and answers != keys and totals == meta


def test_font_identifiers_are_distinct():
    from research.letter_parts.study import c

    paths = [*r.TRAIN, *r.FACES.values()]
    assert len({c.sha(p) for p in paths}) == len(paths)
    assert set(abc.SYMBOLS) <= r.fonts()
